"""Decoder-only transformer, hand-written from tensor ops.

Architecture: RMSNorm, RoPE, causal self-attention with GQA (grouped-query
attention), SwiGLU MLP, tied input/output embedding. See readme_tutorial_3.md
for why each of these was chosen over the original GPT-2 recipe, and
readme_tutorial_6.md for the optional KV-cache path added below.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    hidden_dim: int = 512
    max_seq_len: int = 256
    mlp_multiplier: float = 8 / 3
    mlp_multiple_of: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    # Large finite negative number used for attention masking instead of
    # literal -inf. With batched, padded sequences (tutorial 7) a padding
    # query position can end up with every key masked (causally invalid AND
    # padding) — softmax of an all -inf row is 0/0 = NaN, which can then leak
    # into other positions through a later layer's padding-masked key. A
    # finite sentinel makes a fully-masked row softmax to a harmless uniform
    # distribution instead: still garbage (that position's output is
    # discarded anyway), but not NaN. Configurable in case a given dtype's
    # range or a future kernel needs a different magnitude.
    mask_neg_inf: float = -1e9


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


def precompute_rope(head_dim, max_seq_len, theta=10000.0, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [max_seq_len, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq_len, head_dim]
    return emb.cos(), emb.sin()


def _causal_bias(q_len, k_len, past_len, neg_inf_value, device, dtype):
    """Shared by CausalSelfAttention.forward and .forward_paged: additive
    causal mask where query i (absolute position past_len + i) may attend
    to key j iff j <= past_len + i.
    """
    q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)  # [q_len, 1]
    k_pos = torch.arange(0, k_len, device=device).unsqueeze(0)  # [1, k_len]
    neg_inf = torch.full((), neg_inf_value, device=device, dtype=dtype)
    return torch.where(k_pos <= q_pos, torch.zeros((), device=device, dtype=dtype), neg_inf)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    # q, k: [batch, n_heads, seq_len, head_dim]
    # cos, sin: [seq_len, head_dim] when every sequence in the batch shares
    # the same positions (no padding — tutorials 3-6), or
    # [batch, seq_len, head_dim] when positions differ per sequence (left-padded
    # batches, tutorial 7: real tokens need their true position regardless of
    # how much padding precedes them).
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, head_dim]
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)  # [B, 1, T, head_dim]
        sin = sin.unsqueeze(1)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Hand-written scaled-dot-product attention with GQA.

    Deliberately not using F.scaled_dot_product_attention here: this is the
    exact computation tutorial 10's custom CUDA kernel will later replace,
    so it needs to be visible, not fused into a black-box call.

    Optional KV cache (tutorial 6): pass `past_kv=(past_k, past_v)` and
    `use_cache=True` to append this call's K/V onto a cached prefix instead
    of recomputing it, and get the updated (k, v) back to cache for next
    time. Default `use_cache=False` is the exact tutorial 3 computation —
    nothing about that path changes.

    Optional padding mask (tutorial 7): pass `attention_mask` — shape
    [batch, T_total] (T_total = past cache length + this call's new tokens),
    1 for real tokens, 0 for padding — to additionally block every query
    from attending to padded key positions, on top of the causal mask.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.hidden_dim % config.n_heads == 0
        assert config.n_heads % config.n_kv_heads == 0
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.hidden_dim // config.n_heads
        self.dropout = config.dropout
        # getattr fallback: checkpoints/best.pt was pickled with an older
        # ModelConfig that predates this field, and unpickling it won't
        # retroactively add the default — it just won't have the attribute.
        self.mask_neg_inf = getattr(config, "mask_neg_inf", -1e9)

        self.q_proj = nn.Linear(config.hidden_dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_dim, bias=False)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False, attention_mask=None):
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # cos/sin are already sliced/gathered by the caller to the true
        # absolute position of every token in this chunk, so RoPE lands each
        # token correctly whether or not padding or a cache is involved.
        q, k = apply_rope(q, k, cos, sin)

        if use_cache and past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v) if use_cache else None

        # GQA: repeat each KV head n_rep times so it lines up with its group of query heads
        k_rep = k.repeat_interleave(self.n_rep, dim=1)
        v_rep = v.repeat_interleave(self.n_rep, dim=1)

        att = (q @ k_rep.transpose(-2, -1)) * (self.head_dim ** -0.5)  # [B, n_heads, T, T_total]

        # Causal mask expressed in absolute positions. With no cache
        # (past_len=0, T_total=T) this is exactly the plain upper-triangular
        # mask tutorial 3 used — same values, same result.
        T_total = k_rep.shape[2]
        past_len = T_total - T
        att = att + _causal_bias(T, T_total, past_len, self.mask_neg_inf, x.device, att.dtype)

        if attention_mask is not None:
            # Blocks every query (including padding queries themselves — see
            # ModelConfig.mask_neg_inf docstring for why that's handled safely)
            # from attending to padded key positions.
            neg_inf = torch.full((), self.mask_neg_inf, device=x.device, dtype=att.dtype)
            pad_bias = torch.where(attention_mask.bool(), torch.zeros((), device=x.device, dtype=att.dtype), neg_inf)
            att = att + pad_bias.view(B, 1, 1, T_total)

        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)

        out = att @ v_rep  # [B, n_heads, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out), present_kv

    def forward_paged(self, x, cos, sin, cache, seq_id, layer_idx, total_len):
        """Paged-cache variant (tutorial 8) for ONE sequence at a time.

        Unlike `forward`, there's no `past_kv` tuple to cat onto — new K/V
        get written directly into `cache`'s pre-allocated pool (O(1), no
        reallocation), and this sequence's full K/V get reassembled from
        its blocks via `cache.gather` for the attention matmul. See
        paged_cache.py for why this avoids tutorial 6's O(n^2) cat cost.
        """
        B, T, C = x.shape
        assert B == 1, "forward_paged handles one sequence at a time — see generate_paged.py for batching"

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        # Write this step's new K/V into the pool, then read back this
        # sequence's FULL (past + new) K/V as one contiguous tensor.
        cache.append(seq_id, layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1))
        k_full, v_full = cache.gather(seq_id, layer_idx, total_len)  # each [total_len, n_kv_heads, head_dim]
        k_full = k_full.unsqueeze(0).transpose(1, 2)  # [1, n_kv_heads, total_len, head_dim]
        v_full = v_full.unsqueeze(0).transpose(1, 2)

        k_rep = k_full.repeat_interleave(self.n_rep, dim=1)
        v_rep = v_full.repeat_interleave(self.n_rep, dim=1)

        att = (q @ k_rep.transpose(-2, -1)) * (self.head_dim ** -0.5)  # [1, n_heads, T, total_len]
        past_len = total_len - T
        att = att + _causal_bias(T, total_len, past_len, self.mask_neg_inf, x.device, att.dtype)
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)

        out = att @ v_rep  # [1, n_heads, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = int(config.mlp_multiplier * config.hidden_dim)
        hidden = config.mlp_multiple_of * ((hidden + config.mlp_multiple_of - 1) // config.mlp_multiple_of)
        self.gate_proj = nn.Linear(config.hidden_dim, hidden, bias=False)
        self.up_proj = nn.Linear(config.hidden_dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.hidden_dim, bias=False)
        self.dropout = config.dropout

    def forward(self, x):
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        x = self.down_proj(x)
        return F.dropout(x, p=self.dropout, training=self.training)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False, attention_mask=None):
        attn_out, present_kv = self.attn(
            self.attn_norm(x), cos, sin, past_kv=past_kv, use_cache=use_cache, attention_mask=attention_mask
        )
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, present_kv

    def forward_paged(self, x, cos, sin, cache, seq_id, layer_idx, total_len):
        attn_out = self.attn.forward_paged(self.attn_norm(x), cos, sin, cache, seq_id, layer_idx, total_len)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x


class TinyLLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        head_dim = config.hidden_dim // config.n_heads
        cos, sin = precompute_rope(head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scale residual-path projections so the residual stream stays stable as depth grows
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, past_kv_list=None, use_cache=False, position_ids=None, attention_mask=None):
        """Default call shape (`use_cache=False`, the only mode tutorials 3-5
        use) is untouched: same 2-tuple `(logits, loss)` return as before.

        With `use_cache=True`: `past_kv_list` is `None` for a prefill call
        (process a whole prompt, start the cache) or a list of `(k, v)`
        tuples — one per layer — from a previous call, to continue
        generating one token at a time. Returns `(logits, loss, new_kv_list)`.

        `position_ids` (tutorial 7, shape [batch, T]): explicit per-token
        absolute positions, needed for left-padded batches where each
        sequence's real tokens start at a different offset. Omit for the
        single-sequence case (position is just this chunk's index range).

        `attention_mask` (tutorial 7, shape [batch, T_total]): 1 for real
        tokens, 0 for padding — passed straight through to every layer.
        """
        B, T = idx.shape

        if position_ids is not None:
            cos = self.rope_cos[position_ids].to(idx.device)  # [B, T, head_dim]
            sin = self.rope_sin[position_ids].to(idx.device)
        else:
            start_pos = past_kv_list[0][0].shape[2] if past_kv_list is not None else 0
            assert start_pos + T <= self.config.max_seq_len, (
                f"sequence length {start_pos + T} exceeds max_seq_len {self.config.max_seq_len}"
            )
            cos = self.rope_cos[start_pos:start_pos + T].to(idx.device)
            sin = self.rope_sin[start_pos:start_pos + T].to(idx.device)

        x = self.tok_emb(idx)

        new_kv_list = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past_kv = past_kv_list[i] if past_kv_list is not None else None
            x, present_kv = block(
                x, cos, sin, past_kv=past_kv, use_cache=use_cache, attention_mask=attention_mask
            )
            if use_cache:
                new_kv_list.append(present_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        if use_cache:
            return logits, loss, new_kv_list
        return logits, loss

    def forward_paged(self, idx, cache, seq_id):
        """Paged-cache generation path (tutorial 8), one sequence at a time.

        `idx`: [1, T_new] — the whole prompt for a prefill call (first call
        for a new sequence, after `cache.allocate_sequence(seq_id)`), or a
        single token [1, 1] for a decode call. Same method either way; the
        only difference is how many new tokens are passed in versus how
        many are already in the cache.

        Returns logits only (no loss/use_cache plumbing — this path is for
        generation, not training).
        """
        B, T = idx.shape
        assert B == 1, "forward_paged handles one sequence at a time — see generate_paged.py for batching"

        old_len = cache.seq_lens[seq_id]
        total_len = old_len + T
        assert total_len <= self.config.max_seq_len, (
            f"sequence length {total_len} exceeds max_seq_len {self.config.max_seq_len}"
        )

        position_ids = torch.arange(old_len, total_len, device=idx.device).unsqueeze(0)  # [1, T]
        cos = self.rope_cos[position_ids].to(idx.device)
        sin = self.rope_sin[position_ids].to(idx.device)

        x = self.tok_emb(idx)

        cache.begin_step(seq_id, T)
        for layer_idx, block in enumerate(self.blocks):
            x = block.forward_paged(x, cos, sin, cache, seq_id, layer_idx, total_len)
        cache.commit_step(seq_id, T)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits

    def num_params(self, exclude_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if exclude_embedding:
            n -= self.tok_emb.weight.numel()
        return n
