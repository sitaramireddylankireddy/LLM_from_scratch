# Tutorial 3: Model Architecture From Scratch

Goal: hand-write the decoder-only transformer itself — attention, MLP,
normalization, positional encoding — and assemble it into a working model,
sized to fit training on a 4GB GPU with room to spare.

We use the modern small-LLM recipe (RoPE, RMSNorm, GQA, SwiGLU) rather than
the original GPT-2 recipe (learned position embeddings, LayerNorm, full MHA,
GELU MLP), both because it performs better and because several of these
choices matter directly for the KV-cache/paged-attention work later.

## Architecture choices, and why

**RoPE (Rotary Positional Embeddings) instead of learned absolute position
embeddings.** Position is encoded by rotating query/key vectors as a function
of position, applied inside attention (`apply_rope` in `model.py`) rather
than added once to the token embedding. This matters later: RoPE encodes
*relative* position, which is exactly what you want when generating one
token at a time and appending to a KV cache — there's no fixed absolute
position table that has to line up with a particular sequence length.

**RMSNorm instead of LayerNorm.** No mean-centering, no bias term — just
`x / rms(x) * weight`. Cheaper, and what most current models use. We upcast
to fp32 inside the norm for numerical stability regardless of the model's
working precision (this becomes relevant once tutorial 4 turns on mixed
precision).

**GQA (Grouped-Query Attention) instead of full multi-head attention — the
important one for this project's end goal.** In plain MHA, every query head
has its own K/V head, so the KV cache stores one K and one V per head. Here,
`n_heads=8` query heads share just `n_kv_heads=2` K/V heads — a 4x reduction
in what the KV cache has to store per token, for a small quality cost. This
is the exact lever real systems (vLLM, etc.) optimize against, so building it
in now means tutorials 6-11 (KV cache, paged attention) will be operating on
a realistic cache size, not an oversized toy one.

**Hand-written attention, not `F.scaled_dot_product_attention`.** The
`CausalSelfAttention` module computes `softmax((Q @ Kᵀ) / √d + causal_mask) @ V`
directly with raw matmuls, rather than calling PyTorch's fused/flash kernel.
This is slower and uses more memory than the fused version — but it's the
exact computation tutorial 10's custom CUDA kernel will later reimplement,
so we need it visible in Python first, not hidden behind a black-box call.

**SwiGLU MLP instead of a plain GELU MLP.** Three matrices instead of two
(`gate_proj`, `up_proj`, `down_proj`), gated with SiLU:
`down(silu(gate(x)) * up(x))`. Modest quality-per-parameter improvement,
standard in LLaMA/Mistral/Qwen-style models.

**Weight tying.** `lm_head.weight` is literally the same tensor as
`tok_emb.weight` (`self.lm_head.weight = self.tok_emb.weight` in
`TinyLLM.__init__`), not a copy. Saves `vocab_size × hidden_dim` parameters
— ties back to tutorial 2's vocab-size-vs-memory discussion.

**No bias terms anywhere.** Standard in RMSNorm-based architectures; one
less set of parameters, negligible effect on quality at this scale.

## Implementation decisions (no tradeoff to weigh, just documenting them)

- **GPT-2-style init:** every weight starts at `N(0, 0.02)`. Additionally,
  the two projections that write directly into the residual stream
  (`o_proj`, `down_proj`) are scaled down by `1/√(2·n_layers)` — without
  this, the residual stream's variance grows with depth and training becomes
  unstable. This is a standard trick, not something we're deriving from
  scratch.
- **Dropout = 0.0 by default**, but configurable via `ModelConfig.dropout`.
  TinyStories has hundreds of millions of tokens against a ~20M parameter
  model, so overfitting risk is low; we can raise it later if training
  curves say otherwise.
- **fp32 by default.** The model itself is precision-agnostic; tutorial 4's
  training loop applies mixed precision via autocast, not this file.

## The config we're using

```python
ModelConfig(
    vocab_size=8192,      # from tutorial 2's tokenizer
    n_layers=6,
    n_heads=8,
    n_kv_heads=2,          # 4x GQA ratio: 8 query heads share 2 KV heads
    hidden_dim=512,
    max_seq_len=256,       # covers TinyStories without truncation
    mlp_multiplier=8/3,    # SwiGLU intermediate size, rounded to a multiple of 128
    rope_theta=10000.0,
)
```

Worked out by hand: attention is `655,360` params/layer, SwiGLU MLP is
`2,162,688` params/layer (intermediate size rounds `8/3 × 512 = 1365.3` up to
`1408`), norms are negligible. Times 6 layers, plus the tied embedding
(`8192 × 512 = 4,194,304`, counted once):

**≈ 21.1M total parameters** (≈ 16.9M outside the embedding). Comfortably
inside the 10-125M target from tutorial 1, with plenty of headroom left in
the 4GB budget for batch size once tutorial 4 adds the optimizer.

## Files

- **`model.py`** (repo root) — `ModelConfig`, `RMSNorm`, `precompute_rope`/
  `apply_rope`, `CausalSelfAttention`, `SwiGLU`, `TransformerBlock`,
  `TinyLLM`. Framework-only — no training logic here.
- **`scripts/smoke_test_model.py`** — instantiates the model, runs a forward
  pass on random token ids, and checks:
  - Logits shape is `[batch, seq_len, vocab_size]`
  - Loss on an untrained model is near `ln(vocab_size)` (what you'd expect
    from an ~uniform prediction before any learning happens)
  - **Causal masking is actually causal**: changing the last token in the
    input must not change any earlier position's logits. This is the one
    bug that's easy to introduce silently in hand-written attention (e.g. an
    off-by-one in the triangular mask) and would otherwise only show up much
    later as "the model trains fine but generation is weird."
  - Peak GPU memory used for this forward pass

## Steps to run

```powershell
python scripts/smoke_test_model.py
```

Expect: shape check passes, loss near `ln(8192) ≈ 9.01`, causal mask check
`PASS`, and a peak GPU memory figure (should be well under 4GB for this
config at batch size 4).

## Next

Tutorial 4: training loop — mixed precision, gradient accumulation,
checkpointing, and actually training this model on the TinyStories `.bin`
files from tutorial 2.
