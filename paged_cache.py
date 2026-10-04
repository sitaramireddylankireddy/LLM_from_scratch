"""Block-based (paged) KV cache — vLLM-style, pure PyTorch reference.

Tutorial 6's cache called torch.cat every step, which reallocates and
copies the ENTIRE growing K/V tensor just to append one token — genuine
O(n) work per step, O(n^2) total, for something that's conceptually an
append. This module fixes that: a large pool of fixed-size blocks is
allocated ONCE, up front. Writing a new token is an in-place write into
whichever block currently has room — no reallocation, no copy of anything
already written. A sequence's logical K/V is just a list of (possibly
non-contiguous) block ids into that shared pool; reconstructing a
contiguous [seq_len, ...] tensor for the attention matmul (`gather`) still
costs O(seq_len) — that part is inherent to computing attention itself, not
something paging removes — but it's no longer stacked on top of a
redundant O(seq_len) copy just to grow the cache. See readme_tutorial_8.md.

Also: because blocks come from one shared pool instead of one pre-reserved
tensor per sequence, a finished sequence's blocks can be freed and hand
straight back to a different sequence — the substrate continuous batching
(tutorial 12) needs, even though this tutorial doesn't build the scheduler.
"""
import torch


class BlockAllocator:
    """Free-list allocator over a fixed number of block ids."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks))

    def allocate(self) -> int:
        if not self._free:
            raise RuntimeError(
                f"out of KV cache blocks (pool has {self.num_blocks}) — "
                f"increase num_blocks or reduce concurrent sequences/max_new_tokens"
            )
        return self._free.pop()

    def free(self, block_id: int) -> None:
        self._free.append(block_id)

    @property
    def num_free(self) -> int:
        return len(self._free)


class PagedKVCache:
    """Shared block pool for K/V across all sequences and layers.

    Pool shape: [n_layers, num_blocks, block_size, n_kv_heads, head_dim].
    One block table (list of physical block ids) per sequence, shared
    across all layers — layer i's data for logical block b of a sequence
    lives at k_pool[i, block_table[b]], so all layers advance through the
    same block boundaries together (every layer processes the same tokens
    at the same time, so this is a natural fit, and keeps the API to one
    block table per sequence instead of one per (sequence, layer)).
    """

    def __init__(self, n_layers, num_blocks, block_size, n_kv_heads, head_dim, device, dtype=torch.float32):
        self.n_layers = n_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device
        self.allocator = BlockAllocator(num_blocks)

        self.k_pool = torch.zeros(n_layers, num_blocks, block_size, n_kv_heads, head_dim, device=device, dtype=dtype)
        self.v_pool = torch.zeros_like(self.k_pool)

        self.block_tables: dict[str, list[int]] = {}
        self.seq_lens: dict[str, int] = {}
        # GPU-resident copy of each sequence's block table, rebuilt only
        # when the table actually grows (once every `block_size` tokens),
        # not on every gather() call. Without this, converting the Python
        # list to a device tensor on every single layer/step call turned
        # out to be the dominant cost — enough to make the whole point of
        # O(1) writes invisible in wall-clock terms. See readme_tutorial_8.md.
        self._block_table_cache: dict[str, torch.Tensor] = {}

    def allocate_sequence(self, seq_id) -> None:
        assert seq_id not in self.block_tables, f"sequence {seq_id!r} already allocated"
        self.block_tables[seq_id] = []
        self.seq_lens[seq_id] = 0

    def free_sequence(self, seq_id) -> None:
        for block_id in self.block_tables.pop(seq_id):
            self.allocator.free(block_id)
        del self.seq_lens[seq_id]
        self._block_table_cache.pop(seq_id, None)

    def begin_step(self, seq_id, num_new_tokens: int) -> None:
        """Ensure enough blocks exist for `num_new_tokens` more tokens.
        Call once per generation step (not once per layer), before writing
        any layer's K/V for this step.
        """
        table = self.block_tables[seq_id]
        needed_capacity = self.seq_lens[seq_id] + num_new_tokens
        needed_blocks = (needed_capacity + self.block_size - 1) // self.block_size
        grew = False
        while len(table) < needed_blocks:
            table.append(self.allocator.allocate())
            grew = True
        if grew or seq_id not in self._block_table_cache:
            self._block_table_cache[seq_id] = torch.tensor(table, device=self.device, dtype=torch.long)

    def append(self, seq_id, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write this layer's new-token K/V for this step.

        k, v: [num_new_tokens, n_kv_heads, head_dim]. Writes starting at
        this sequence's CURRENT length (i.e. before this step is committed —
        see `commit_step`), so it's safe to call once per layer within a
        step without the write position shifting between layers.
        """
        table = self.block_tables[seq_id]
        start = self.seq_lens[seq_id]
        num_new = k.shape[0]
        for i in range(num_new):
            pos = start + i
            block_id = table[pos // self.block_size]
            offset = pos % self.block_size
            self.k_pool[layer_idx, block_id, offset] = k[i]
            self.v_pool[layer_idx, block_id, offset] = v[i]

    def commit_step(self, seq_id, num_new_tokens: int) -> None:
        """Advance this sequence's length. Call once per step, after every
        layer's `append` for that step has run.
        """
        self.seq_lens[seq_id] += num_new_tokens

    def gather(self, seq_id, layer_idx: int, length: int):
        """Reconstruct contiguous (k, v), each [length, n_kv_heads, head_dim],
        for this sequence/layer from its (possibly non-contiguous) blocks.

        `length` is passed explicitly rather than read from `seq_lens`
        because this is typically called mid-step, after `append` has
        already written this step's new tokens but before `commit_step`
        has updated `seq_lens` — the caller knows the right length
        (old length + this step's new tokens) without needing that
        ordering dependency.
        """
        n_blocks_used = (length + self.block_size - 1) // self.block_size
        block_ids = self._block_table_cache[seq_id][:n_blocks_used]

        k = self.k_pool[layer_idx, block_ids]  # [n_blocks_used, block_size, n_kv_heads, head_dim]
        v = self.v_pool[layer_idx, block_ids]
        k = k.reshape(-1, k.shape[-2], k.shape[-1])[:length]  # flatten blocks, trim last block's unused tail
        v = v.reshape(-1, v.shape[-2], v.shape[-1])[:length]
        return k, v
