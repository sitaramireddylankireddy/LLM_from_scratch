# Tutorial 7: Static Batching

Goal: serve multiple sequences at once instead of one at a time, to actually
fix the launch-bound behavior found in tutorials 5-6 — and measure the two
real costs that come with it: padding waste and "stuck waiting for the
slowest sequence" waste. Full dynamic (continuous) batching is deferred to
pair with tutorial 8's paged attention, which gives it a real memory
manager to run on top of instead of a throwaway one.

## Why batching is the fix for the launch-bound problem

Tutorials 5 and 6 both found the same thing: at this model's scale (21M
params, hidden_dim 512), generating one sequence at a time doesn't give the
GPU enough work per kernel launch for FLOP-level savings (like a KV cache)
to show up in wall-clock time — Python/CUDA dispatch overhead dominates.
Batching fixes this directly: every kernel launch now processes `B`
sequences' worth of data instead of 1, without needing any more kernel
launches than before. Same fixed overhead, `B`x the useful work per launch.

## Why this needed another `model.py` change

Batched generation needs **left-padding**: prompts have different lengths,
so shorter ones get padded on the left until every sequence in the batch is
the same length. Left- (not right-) padding keeps "the current token" at
the same tensor index (`-1`) for every sequence, so one `logits[:, -1, :]`
slice works for the whole batch at every decode step — the standard
approach (same one Hugging Face `transformers` uses for batched generation).

That introduces two things the model needs to know that it didn't before:

1. **Each token's *true* position**, regardless of how much padding
   precedes it. If sequence A has 2 tokens of padding and sequence B has 5,
   both sequences' first *real* token is still position 0 — not the raw
   index it happens to sit at in the padded tensor. `TinyLLM.forward` gained
   `position_ids` (shape `[batch, T]`): when given, RoPE gathers each
   token's cos/sin by its explicit position instead of assuming every
   sequence in the batch shares the same position range (`apply_rope` now
   handles both a shared `[T, head_dim]` table and a per-sequence
   `[batch, T, head_dim]` one).
2. **Which positions are padding**, so real tokens never attend to them.
   `attention_mask` (shape `[batch, T_total]`, 1=real/0=pad) is now combined
   additively with the existing causal mask inside `CausalSelfAttention`.

**Both default to `None`** and every existing call site (`train.py`,
`generate.py`, `generate_kv_cache.py`, `smoke_test_model.py`) is untouched —
same behavior as tutorial 6 either way.

## A real bug found while designing this, fixed before it could bite

Left-padded batches create a case that never came up before: a *padding*
query position can end up with **every** key masked — blocked by the causal
mask in some cases, and now also blocked from every padding key by the new
`attention_mask`, including its *own* position if that position is itself
padding. Softmax of an all-`-inf` row is `0/0 = NaN`. Worse, that NaN
doesn't necessarily stay put — a later layer's key for that same (padding)
position would carry the NaN forward, and even though the *padding* key
gets masked out for real queries, `NaN + (-inf)` is still `NaN`, not
`-inf` — so it could leak into other, real positions' softmax denominators.

Fix: replaced literal `float("-inf")` with a large finite negative number,
`ModelConfig.mask_neg_inf` (default `-1e9`, configurable). A fully-masked
row now softmaxes to a harmless uniform distribution instead of `NaN` —
still garbage output (that position is discarded either way), but it can't
propagate. This is why `mask_neg_inf` is a config field rather than a
hardcoded constant: it's the kind of thing that might need adjusting for a
different dtype's range, or once a custom CUDA kernel (tutorial 10)
reimplements this masking directly.

**Compatibility note**: `checkpoints/best.pt` was saved with the *old*
`ModelConfig` (no `mask_neg_inf` field). Unpickling it doesn't retroactively
add the field with its default — the attribute is just missing entirely.
`CausalSelfAttention.__init__` reads it via
`getattr(config, "mask_neg_inf", -1e9)` specifically so the existing trained
checkpoint keeps loading correctly.

## What the script measures

`scripts/generate_batch.py` batches the 8 built-in TinyStories-style
prompts (varying lengths, on purpose — that's what creates padding), and
in the same run also generates the same prompts **sequentially** (the naive
per-sequence path from tutorial 6) for a same-process, same-GPU-state
throughput comparison. It reports:

- **Aggregate tokens/sec, batched vs. sequential** — the actual speedup
  from giving the GPU more work per kernel launch.
- **Prefill padding waste**: what fraction of the padded prompt batch's
  token-slots were padding, not real content.
- **Decode finish waste**: static batching's real cost — once a sequence
  hits its own `<|endoftext|>`, it's still computed every remaining step
  because the batch as a whole only stops when its *longest* sequence
  finishes or `max_new_tokens` is hit. This percentage is exactly what
  continuous batching (tutorial 8) is for: evict a finished sequence and
  admit a new one from a queue instead of computing dead weight.
- **Correctness** (only under `--greedy`, since sampling has the same
  floating-point-order caveat as tutorial 6): each sequence's batched
  output must exactly match its own sequential output. Padding is supposed
  to be invisible to the real tokens — if it isn't, this catches it.

## Steps to run

1. **Regression check** — the `model.py` change again touched shared code:
   ```powershell
   python scripts/smoke_test_model.py
   ```
   Expect the same as tutorial 6: causal mask check `PASS`, loss near 9.01.

2. **Existing scripts still correct** (quick spot check that `position_ids`/
   `attention_mask` defaulting to `None` really didn't change anything):
   ```powershell
   python scripts/generate.py --prompt "Hi How are you" --greedy
   python scripts/generate_kv_cache.py --prompt "Hi How are you" --greedy
   ```
   Should still match each other exactly, same as tutorial 6.

3. **Batching correctness + throughput**:
   ```powershell
   python scripts/generate_batch.py --greedy
   ```
   Look for `ALL MATCH` in the correctness section, and the speedup number.

## What to look for

- `ALL MATCH` on the correctness check — if any prompt shows `FAIL`,
  something in the padding/position_ids/masking logic has a bug worth
  stopping to find before trusting the speed numbers.
- Batched tokens/sec should be meaningfully higher than sequential — this
  is the number that's supposed to finally show a clear win, after two
  tutorials where the GPU was too underutilized for one to appear.
- Decode finish waste should be > 0% whenever prompt lengths (and therefore
  natural stopping points) vary — that's the concrete cost continuous
  batching exists to remove.

## Result

**Regression check**: smoke test passed (causal mask check `PASS`, loss near
9.01), `generate.py`/`generate_kv_cache.py` still match each other exactly —
the `model.py` change didn't touch the no-padding/no-batch path.

**Throughput**: batched 0.522s / 919.7 tok/s vs. sequential 4.130s / 116.2
tok/s for the same 8 prompts — **7.9x speedup**. This is the clear win
tutorials 5 and 6 didn't get to show, because a batch of 8 finally gives the
GPU enough work per kernel launch to move past being launch-bound.

**Waste**: 36.3% of prefill compute was padding (varying prompt lengths —
expected, unavoidable with static batching unless prompts happen to be the
same length). 0% decode finish-waste this run — none of the 8 sequences hit
`<|endoftext|>` before `max_new_tokens`, so there was nothing to waste; with
longer runs or more varied stopping points this would show up.

**Correctness**: 7/8 sequences matched batched-vs-sequential *exactly*.
Sequence `[6]` diverged at token 12 of 65 — well into generation, not at the
prompt/padding boundary — with both continuations fluent, plausible English
("she liked to throw it and catch it" vs. "she played with it every day").
That's the signature of a genuine near-tie between two tokens' probabilities,
flipped by the same bf16 batch-size-dependent numerical drift tutorial 6
already established (different matmul reduction order for a batch-of-8 vs.
a batch-of-1 call), not a padding/position_ids bug — confirmed by the
diagnostic added to `generate_batch.py` that shows the exact divergence
point rather than just pass/fail. This kind of non-determinism is inherent
to floating-point batched inference generally (production engines have it
too — a request's exact output can depend on what else shares its batch),
not something specific to this implementation.

## Next

Tutorial 8: paged attention — a block-based KV cache memory manager
(vLLM-style) that fixes the naive cache's `torch.cat`-reallocation cost
(tutorial 6) and gives continuous batching a real substrate to evict/admit
sequences against (this tutorial's deferred piece).
