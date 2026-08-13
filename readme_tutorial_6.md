# Tutorial 6: Naive KV Cache

Goal: stop recomputing the entire sequence on every generated token. Cache
each layer's K/V the first time they're computed, reuse them on every later
step, and measure the speedup directly against tutorial 5's baseline.

## The core idea

In tutorial 5's baseline, generating token *t* means running the whole
model over all *t-1* previous tokens again, just to get the next one. But
almost all of that is wasted work: a given token's K and V vectors only
depend on that token and the model's weights — they never change once
computed, no matter what gets generated afterward. So instead of
recomputing them, cache them:

1. **Prefill** — process the prompt once, in one forward pass. Every
   layer's attention keeps the K and V it computed for every prompt
   position. This is a multi-token forward pass, same shape as the
   baseline's calls.
2. **Decode** — for every token after that, feed the model *only the single
   most recent token*. Its Q/K/V get computed fresh (unavoidable — it's a
   new token), but its attention runs against `[cached K/V] + [this
   token's K/V]` instead of recomputing the cached part. The new K/V get
   appended to the cache for next time.

Total work across an *n*-token generation drops from `O(n²)` (baseline) to
`O(n)` (one new token's worth of work per step) — this is the exact
optimization tutorial 5's readme predicted was coming.

## Why this needed a `model.py` change, and why it's safe

The cache has to live *inside* attention — each layer needs its own cached
K/V, and RoPE needs to know each token's true absolute position (not just
its position within the current input chunk) to rotate it correctly. That
can't be bolted on from outside `model.py` without duplicating the whole
architecture, so `CausalSelfAttention`, `TransformerBlock`, and
`TinyLLM.forward` all gained two new optional parameters: `past_kv` (or
`past_kv_list` at the top level) and `use_cache`.

**The no-cache path is unchanged by construction, not just by intent**:
`use_cache` defaults to `False` everywhere, and the causal mask is now
computed generally in terms of absolute positions —
`query i (at position past_len + i) may attend to key j iff j <= past_len + i`
— which, when `past_len=0` (no cache), is mathematically the exact same
mask tutorial 3 built with `torch.triu`. Tutorials 3, 4, and 5's calls
(`model(idx, targets)`, `model(idx)`) don't pass either new parameter, so
they take the `use_cache=False` path and get back the same 2-tuple
`(logits, loss)` as before — nothing about training or the tutorial 5
baseline changes.

**Before trusting this**, re-run tutorial 3's smoke test — it's the fastest
way to confirm the refactor didn't silently change the no-cache math:
```powershell
python scripts/smoke_test_model.py
```
Expect the same output as before: shape check passes, loss near
`ln(8192) ≈ 9.01`, causal mask check `PASS`.

## Why a separate script instead of editing `generate.py`

`scripts/generate_kv_cache.py` is a standalone script, deliberately not a
modification of `scripts/generate.py`. Same CLI flags, same defaults, same
warm-up methodology — so the two are diffable and their timing output is
directly comparable, but neither risks breaking the other. `generate.py`
stays as the permanent "naive" reference point.

## What's different inside `generate_kv_cache.py`

- **`warmup()`** now warms up *two* CUDA kernel shapes, not one: the
  multi-token prefill call and the single-token decode call (with a
  growing cache) are different shapes and can hit different cuBLAS kernel
  selection. No sampling happens during warmup (matches `generate.py`'s
  approach), so RNG state — and therefore reproducibility — is unaffected.
- **`generate_with_cache()`** does one prefill call, then a loop that feeds
  only `next_id` (a `[batch, 1]` tensor) each iteration, carrying
  `kv_cache` forward from call to call.
- The end-of-run first-fifth-vs-last-fifth latency comparison is still
  printed, but the expectation is now the opposite of tutorial 5's: it
  should sit close to **1.0x**, not grow, because every decode step does
  the same constant amount of work regardless of how long the sequence has
  gotten.

## Correctness check: greedy output must match tutorial 5 exactly

A KV cache is a performance optimization, not a different generation
algorithm — it must produce **bit-for-bit identical text** to the
uncached baseline under greedy decoding, given the same prompt and seed.
Run both and diff the generated text:
```powershell
python scripts/generate.py --prompt "Hi How are you" --greedy
python scripts/generate_kv_cache.py --prompt "Hi How are you" --greedy
```
If these two don't produce the same text, something in the cache/masking
logic is wrong (a common bug source: an off-by-one in the position
indexing, or RoPE being applied at the wrong absolute position) — worth
stopping and debugging rather than moving on.

## Steps to run

1. **Confirm no regression** (see above):
   ```powershell
   python scripts/smoke_test_model.py
   ```
2. **Correctness check** (see above): greedy outputs from both scripts
   should match exactly.
3. **Compare speed**, same settings as tutorial 5's baseline run:
   ```powershell
   python scripts/generate_kv_cache.py --prompt "Hi How are you"
   ```
   Baseline to beat: **0.878s / 113.8 tokens/sec** (tutorial 5, same
   prompt, 100 tokens, no `--greedy`).

## Result

**Smoke test**: shape check passed, loss 9.1197 (near `ln(8192) ≈ 9.01`),
**causal mask check: PASS** — confirms the generalized absolute-position
mask reduces to tutorial 3's exact behavior when there's no cache. No
regression.

**Correctness**: greedy output from `generate.py` and `generate_kv_cache.py`
was **byte-for-byte identical** given the same prompt/seed — the cache
logic (position offsets, RoPE, masking, concatenation) is correct.

**Speed — the naive cache was slower, not faster**: baseline 1.141s / 87.6
tok/s vs. cached 1.384s / 72.3 tok/s (greedy, same prompt, 100 tokens) —
cache ~21% *slower*, consistent across both a sampling run and a greedy run
(not noise). Root cause: `torch.cat([past_k, k])` /
`torch.cat([past_v, v])` run 12 times per decode step (2 per layer × 6
layers), and each call **reallocates and copies the entire growing cache**
— genuine `O(n)` work per step, `O(n²)` total across generation, which eats
directly into the savings caching is supposed to provide. Combined with the
kernel-launch-bound behavior established in tutorial 5 (this model is small
enough that GPU dispatch overhead dominates over actual compute), the
`cat`-based cache costs more than it saves at this scale.

This is a legitimate, useful finding, not a failed tutorial. It's exactly
why production KV cache implementations pre-allocate a fixed buffer and
write into it in place instead of reallocating every step — which is
essentially what tutorial 8's paged attention does properly (fixed-size
blocks, no reallocation). The point of *this* tutorial was to prove the
caching logic is correct (confirmed via the greedy match) and to surface
concretely why "naive" isn't good enough yet (confirmed via this timing
result) — both done.

## Next

Tutorial 7: batching & continuous batching — serving multiple sequences at
once, and the padding/scheduling overhead that comes with it.
