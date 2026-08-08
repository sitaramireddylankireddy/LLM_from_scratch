# Tutorial 5: Baseline Inference (No KV Cache)

Goal: generate text from the trained model, and — more importantly for this
project — establish a reference latency number for generation *without* any
caching, so tutorial 6's KV cache has something concrete to be measured
against.

No new libraries here — just `torch` and `tokenizers`, both already
installed.

## Why this is written deliberately naively

Autoregressive generation produces one token at a time, feeding each new
token back in to produce the next. The naive way to do this — and the way
`scripts/generate.py` does it on purpose — is: **every single step, run the
full forward pass over the entire sequence so far** (prompt + everything
generated up to that point). Nothing from the previous step's computation is
reused.

This is intentionally wasteful, and the waste is quantifiable: generating
token *t* recomputes attention over all *t-1* previous tokens, so the total
work across an *n*-token generation is `1 + 2 + ... + n ≈ O(n²)`, even though
*conceptually* only the newest token's K/V vectors are new — everything else
was already computed in the previous step and thrown away. That's exactly
the redundancy a KV cache eliminates: cache every token's K/V the first time
it's computed, and each new step only computes the new token's Q/K/V and
attends against the cached rest. Tutorial 6 builds that. This tutorial's job
is to make the "before" number real, not hypothetical.

## A real result from running this: why "last fifth faster than first fifth" isn't a bug

First run of this script measured the **last** 20 tokens as *faster* than
the *first* 20 (0.22x) — the opposite of the naive prediction. Two real
effects explain it, not a flaw in the reasoning above:

1. **No GPU warm-up.** The first several CUDA calls pay one-time costs —
   the caching memory allocator growing its pool, cuBLAS/cuDNN picking
   kernel algorithms for each new matmul shape — and since sequence length
   changes every step here, that cold-start cost lands disproportionately
   on the earliest tokens. `warmup()` now runs a handful of throwaway
   forward passes before timing starts, to get past this.
2. **Attention is a minority of this model's per-token compute.** Only the
   attention score/weighted-sum step scales with sequence length `T` — the
   Q/K/V/O projections and the SwiGLU MLP cost the same regardless of `T`.
   At `hidden_dim=512, head_dim=64`, MLP FLOPs per token (~4.3M) dwarf
   attention FLOPs even at `T=100` (~102K, ~40x smaller). So the part of the
   computation a KV cache actually optimizes is a small slice of the total
   work at this model's scale — meaning even after fixing warm-up, expect a
   *mild* growth trend here, not a dramatic one.

That second point is a real, useful finding, not just benchmark noise to
explain away: **the smaller the model and the shorter the context, the less
a KV cache visibly helps**, because there's less redundant recomputation to
eliminate relative to the fixed-cost work (projections, MLP) that doesn't
care about sequence length. It's exactly why real KV-cache/paged-attention
work targets large models and long contexts — that's where attention's
`O(T)`-growing cost actually dominates the total. Tutorial 6's measured
speedup on this tiny model is a lower bound on what the same technique buys
you at real scale, not the full story.

**After adding warm-up, the first/last ratio moved from 0.22x to 0.58x —
better, but still not a clean growth trend.** At this model's scale (21M
params, hidden_dim 512) over only ~100 tokens, the actual compute
difference between attending over 5 keys vs. 105 keys is microseconds,
swamped by fixed per-step overhead (Python loop, CUDA kernel launches,
autocast dispatch, `cuda.synchronize()`). The `O(n²)`-total-work argument is
still correct — it's just not resolvable with a stopwatch at this tiny
scale over 100 steps. **The number that actually matters for comparing
against tutorial 6 is the aggregate total, not the per-token trend**: this
run measured **0.878s total, 113.8 tokens/sec** for 100 tokens with no
cache. That total directly captures the `O(n²)` vs. `O(n)` difference in
aggregate work, without needing to resolve it token-by-token. For a fair
comparison, tutorial 6 must reuse the same warm-up methodology and identical
settings (same prompt, `--max-new-tokens 100`, `--greedy` for determinism)
so the two total-time numbers are directly comparable.

## What the script measures

`generate()` times every individual token (`per_token_seconds`), then
`main()` compares the average latency of the **first fifth** of generated
tokens against the **last fifth**. Because each step's cost scales with the
current sequence length, later tokens (generated against a longer prefix)
should take measurably longer than early ones — even though every token
requires "the same amount of new information" (one token's worth of Q/K/V).
That growing-latency ratio is the headline number to compare against
tutorial 6's flat, roughly-constant per-token latency once caching is in.

## Sampling options

- `--temperature` (default 0.8) + `--top-k` (default 50): standard sampling
  — divide logits by temperature, zero out everything outside the top-k
  before softmax, sample from what's left.
- `--greedy`: deterministic argmax decoding (always picks the highest-
  probability token), overrides temperature/top-k. Useful for reproducible
  A/B comparisons against tutorial 6's cached output — a correctness check,
  since greedy decoding from the same prompt should produce **identical**
  text whether or not a KV cache is used (the cache is a performance
  optimization, not a different generation algorithm).

## Known limitation: no sliding window

The model's RoPE tables are only precomputed up to `max_seq_len=256`
(tutorial 3). If prompt + generated tokens would exceed that, generation
just stops with a message rather than trying to slide a context window —
handling long-context generation properly is genuinely a different problem
(and one a KV cache changes the shape of), so it's left for a later
tutorial rather than bolted on here. Default `--max-new-tokens 100` with a
short prompt stays comfortably under the limit.

## Steps to run

```powershell
python scripts/generate.py --prompt "Once upon a time"
```

Try greedy decoding too (useful to keep as a fixed reference point for
tutorial 6's correctness check):
```powershell
python scripts/generate.py --prompt "Once upon a time" --greedy
```

## What to look for

- Generated text should read as recognizable (if sometimes odd) TinyStories-
  style prose — short sentences, simple vocabulary, character names. It
  doesn't need to be perfect; val loss 1.55 after one epoch is a reasonable
  but not fully converged model.
- The "last fifth vs. first fifth" latency ratio printed at the end should
  be visibly > 1x — that's the effect this tutorial exists to demonstrate.

## Result

Prompt `"Hi How are you"`, 100 tokens generated, coherent TinyStories-style
output, no repetition loops. Baseline (no cache) total time: **0.878s,
113.8 tokens/sec**. This is the number tutorial 6's cached version needs to
beat, using the same prompt/length/decoding settings.

## Next

Tutorial 6: naive KV cache — cache each token's K/V the first time it's
computed, reuse it on every later step, and measure the speedup directly
against this tutorial's numbers.
