# Tutorial 8: Paged Attention (Python Reference)

Goal: replace tutorial 6's `torch.cat`-per-step cache (which reallocates
and copies the *entire* growing K/V tensor just to append one token — real,
measured `O(n²)` total cost) with a block-based memory manager: a shared
pool of fixed-size blocks, allocated once, written to in place. Scope for
this tutorial is the memory manager and paged generation itself; continuous
batching (deferred again) now has a real substrate to build on once it
lands with tutorial 12's inference server.

## The core idea

Instead of one tensor per sequence that grows via `torch.cat`, pre-allocate
a big pool of fixed-size **blocks** up front — `[n_layers, num_blocks,
block_size, n_kv_heads, head_dim]`, `block_size=16` tokens by default (vLLM's
usual choice). Each sequence gets a **block table**: a list of physical
block ids in that shared pool, not a contiguous reservation. Writing a new
token's K/V is an in-place write into whichever block currently has room —
no reallocation, no copying of anything already written. When a sequence
needs more room than its current blocks hold, it grabs one more block from
a shared free-list; when it's done, its blocks go straight back to that
free-list for another sequence to use.

**What this fixes, and what it doesn't.** The `torch.cat` cost tutorial 6
measured was pure waste — copying already-written data purely because
`torch.cat` has no concept of "append in place." Paging eliminates that: a
write is now `O(1)`. But *computing attention* still requires reading a
sequence's full K/V to do the matmul — that `O(current_length)` cost is
inherent to full attention, not something paging removes. What paging
changes is that reconstructing a contiguous view for the matmul
(`PagedKVCache.gather`) is a single vectorized index into pre-allocated
memory, not a chain of ever-larger reallocations.

## Implementation

- **`paged_cache.py`** (new) — `BlockAllocator` (a free-list over block
  ids) and `PagedKVCache` (the pool + per-sequence block tables + the
  `begin_step` / `append` / `gather` / `commit_step` API used once per
  generation step).
- **`model.py`** — `CausalSelfAttention`, `TransformerBlock`, and `TinyLLM`
  each gained a `forward_paged` method, entirely separate from `forward`
  (not a flag on it) — different enough data flow (write-then-gather vs.
  cat) that keeping them as separate methods is clearer than threading more
  conditionals through one. `forward` is completely untouched (only a
  no-behavior-change refactor: the causal mask math was factored into a
  shared `_causal_bias` helper, reused by both methods, values unchanged).
  `forward_paged` handles one sequence at a time (`B=1`) — see
  `scripts/generate_paged.py` for how a batch of sequences, each with its
  own block table in the same shared pool, gets handled.
- **`scripts/generate_paged.py`** (new) — two comparisons, both against
  already-established numbers:
  1. **Single sequence**, paged vs. tutorial 6's cat-based cache (a small
     inline reimplementation of tutorial 6's algorithm, for a same-process
     comparison). This one has no numerical caveat: it's `B=1` on both
     sides, same K/V values either way, just stored differently — greedy
     output must be **bit-exact** identical.
  2. **Batch of 8**, paged (each sequence stepped via its own
     `forward_paged` call in a Python loop, sharing one pool) vs. tutorial
     7's padded batch. Measures memory efficiency (block-rounding waste vs.
     tutorial 7's 36.3% padding waste) and throughput.

## Why the batched comparison is expected to flip in tutorial 7's favor

This is worth being upfront about before running it: tutorial 7's padded
batch does **one fused matmul across all 8 sequences** per step. This
tutorial's paged batch does **8 separate `forward_paged` calls** per step
(one per sequence, since nothing here batches non-contiguous block-table
lookups into a single matmul). That reintroduces the per-sequence
kernel-launch overhead tutorial 7 fixed. So expect:

- **Memory**: paged wins clearly — each sequence only ever reserves up to
  `block_size - 1` extra tokens (its last partially-filled block), not
  padded out to the batch's longest prompt. Bounded, small waste regardless
  of how much prompt lengths vary, vs. tutorial 7's waste scaling with
  length variance.
- **A bonus tutorial 7 couldn't get**: because each sequence is its own
  independent loop iteration, a finished sequence's turn is just *skipped*
  — no lockstep tensor forcing every sequence to keep being computed until
  the batch's longest one finishes. Tutorial 7's "decode finish waste"
  metric is structurally zero here, for free.
- **Throughput**: expect paged to be *slower* than tutorial 7 in wall-clock
  terms, for the launch-overhead reason above.

Getting memory efficiency *and* throughput simultaneously needs a fused
kernel that reads directly from every sequence's non-contiguous blocks
across the whole batch in one GPU launch — exactly what vLLM's actual
PagedAttention kernel does, and exactly what tutorial 10's custom CUDA
kernel is for. A pure-Python reference can hand you one advantage or the
other; getting both is what the custom kernel buys.

## Steps to run

1. **Regression check** — `model.py` changed again (additively):
   ```powershell
   python scripts/smoke_test_model.py
   ```
2. **Paged generation + both comparisons**:
   ```powershell
   python scripts/generate_paged.py --greedy
   ```

## What to look for

- Part 1 correctness: `PASS` (bit-exact match against the cat-based cache) —
  if this fails, something in the block write/gather logic has a real bug,
  unlike tutorial 7's expected-and-explained numerical drift.
- Part 1 speed: paged should be competitive with or faster than the
  cat-based cache — the `O(1)`-write fix actually working.
- Part 2: expect low waste% (comparable in spirit to tutorial 6's per-token
  overhead, much smaller than tutorial 7's 36.3%) but lower tokens/sec than
  tutorial 7's batched run — both expected, per the explanation above.

## Result

**First run** (before a fix, see below): correctness `PASS` (bit-exact vs.
tutorial 6), but speed was the opposite of predicted even for the *single*-
sequence case — paged 42.7 tok/s vs. cat-based 53.4 tok/s. Digging in:
`gather()` was calling `torch.tensor(table, device=..., dtype=torch.long)`
— converting a Python list to a GPU tensor — on **every single layer, every
single step** (6 layers x ~100 steps = 600 host→device transfers for a
handful of integers each call). A sequence's block table only actually
*changes* when a new block is allocated, once every 16 tokens — rebuilding
it from scratch every call was pure waste, and at this model's tiny scale
it was enough to hide the O(1)-write win entirely. Fixed in `paged_cache.py`
by caching the block table as a GPU tensor, only rebuilt when it actually
grows (`PagedKVCache._block_table_cache`).

**After the fix**: single-sequence paged 48.3 tok/s vs. cat-based 50.7
tok/s — much closer, confirming the diagnosis was right. A small residual
gap remains (likely `append`'s remaining per-layer Python-level scalar
writes, plus a few extra reshape/transpose ops per call that the simpler
cat-based path doesn't need) — not worth chasing further for a reference
implementation; the point was proving the mechanism, not winning a
microbenchmark against a model this small. Correctness stayed bit-exact.

**Batch of 8**: paged 52.0 tok/s (up from 46.2 pre-fix — the fix helped a
little here too, though this path's dominant cost is the per-*sequence*
Python loop, which the block-table fix doesn't touch) vs. tutorial 7's
836-919 tok/s — as predicted, an order of magnitude slower, because 8
separate `forward_paged` calls per step can't match one fused batched
matmul. Memory waste: 16.7% (block rounding) vs. tutorial 7's 36.3%
(padding to longest prompt) — the memory-efficiency side of the tradeoff
held up as expected.

**Overall**: the block-based memory manager is correct (bit-exact output)
and its core mechanism works (writes really are cheap once the Python-list-
to-GPU-tensor overhead is removed from the hot path) — but a pure-PyTorch
reference, at this model's tiny scale, can't simultaneously win on memory
*and* throughput the way a real fused kernel would. That gap is the
motivation carried forward to tutorial 10.

## Next

Tutorial 9: Triton primer — a gentler ramp toward writing a real fused
kernel before tutorial 10's raw CUDA (likely via WSL2, since Triton has no
official Windows wheels — see tutorial 1's notes).
