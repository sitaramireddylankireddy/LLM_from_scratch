# Tutorial 4: Training Loop

Goal: actually train `TinyLLM` (tutorial 3) on the tokenized TinyStories data
(tutorial 2) — with mixed precision, gradient accumulation, TensorBoard
logging, and checkpointing/resume. First deliverable is a quick ~800-step
smoke run that proves the whole pipeline works end to end; a longer real
training run follows once that's confirmed.

## Design choices, and why

**bf16 autocast instead of fp16 + GradScaler.** `torch.autocast(...,
dtype=torch.bfloat16)` wraps the forward pass so matmuls run in bf16 while
master weights and gradients stay fp32. We picked bf16 over the more common
fp16 mixed-precision recipe because bf16 has the same exponent range as
fp32 (just less mantissa precision) — no gradient underflow/overflow, so no
`GradScaler` and no loss-scaling logic to get right. This works because the
RTX 2050 is Ampere (compute capability 8.6), which has native bf16 tensor
core support; on older (pre-Ampere) GPUs this choice wouldn't be free.

**Gradient accumulation.** `--micro-batch-size 16 --grad-accum-steps 4` runs
4 forward/backward passes of 16 sequences each before one optimizer step —
an effective batch size of 64 sequences (16,384 tokens/step at seq_len=256)
without needing 64 sequences' worth of activations in VRAM at once. Loss is
divided by `grad_accum_steps` before each `.backward()` so the accumulated
gradient matches what a single batch-of-64 step would have produced.

**Weight decay only on matrices, not norm scales.** `build_optimizer` splits
parameters into two groups: anything with `ndim >= 2` (Linear/Embedding
weights) gets `weight_decay=0.1`, anything with `ndim == 1` (RMSNorm's scale
vector) gets none. Decaying a norm's scale toward zero actively fights what
the norm is trying to do, so it's excluded — standard practice, not
something specific to this project.

**Cosine LR schedule with linear warmup**, computed by hand in `get_lr`
rather than a `torch.optim.lr_scheduler` object — a short linear ramp from 0
to `--lr` over `--warmup-steps`, then cosine decay down to `--min-lr` by
`--max-steps`. Warmup matters more than usual here because the residual
stream is freshly initialized; a full-strength update on step 1 before the
model has any calibrated sense of gradient scale is a common source of early
instability.

**Gradient clipping** (`clip_grad_norm_`, max norm 1.0) after accumulation,
before the optimizer step — caps any single update's size regardless of how
large the accumulated gradient gets, a cheap insurance policy against
instability spikes.

**TensorBoard for logging** (your choice over local-CSV-only or wandb) — logs
`train/loss`, `train/lr` every step and `eval/train_loss`, `eval/val_loss`
every `--eval-interval` steps to `runs/`, viewable locally with no account
needed:
```powershell
tensorboard --logdir runs
```

**Checkpointing + resume.** Every `--eval-interval` steps: `checkpoints/latest.pt`
is always overwritten (model, optimizer, step, best_val_loss — enough to
resume exactly), and `checkpoints/best.pt` is written only when val loss
improves. `python scripts/train.py --resume` picks up from `latest.pt` if it
exists.

**Why a smoke run first, not a long run immediately:** ~800 steps takes a
few minutes and exercises every part of the pipeline — data loading off the
memmap, forward/backward, gradient accumulation, the eval loop, checkpoint
save/load. If something's subtly wrong (e.g. a batching bug), this surfaces
in minutes instead of after a couple hours of an unattended longer run.

## `get_batch`: why the memmap is reopened every call

```python
data = np.memmap(bin_path, dtype=np.uint16, mode="r")
```
This line runs on *every* call, rather than opening the memmap once outside
the loop and reusing it. That looks wasteful, but keeping a single
`np.memmap` object alive across many thousands of random-access reads is a
known source of creeping host memory growth (the same reason nanoGPT's data
loader does the same thing) — reopening is cheap (it doesn't re-read the
file, just re-maps it) and avoids that.

## What's deliberately not here yet

- **No `torch.compile`.** It needs Triton for CUDA codegen, and (per
  tutorial 1/2's notes) Triton has no official Windows wheels — revisit once
  tutorial 9 moves kernel work to WSL2.
- **No dropout tuning based on results yet** — still 0.0 from tutorial 3's
  default; if the smoke run's train/val loss gap looks like overfitting,
  we'll revisit.

## Steps to run

1. **Install the new dependency:**
   ```powershell
   pip install tensorboard
   ```

2. **Run the smoke training run** (~800 steps, a few minutes):
   ```powershell
   python scripts/train.py
   ```

3. **Watch progress in TensorBoard** (in a second terminal, same venv):
   ```powershell
   tensorboard --logdir runs
   ```
   Open the printed `http://localhost:6006` URL.

4. **Optional — resume** (mostly to sanity-check the resume path works):
   ```powershell
   python scripts/train.py --resume --max-steps 1000
   ```

## What to look for

- Loss should start near `ln(8192) ≈ 9.01` (matches the smoke test from
  tutorial 3) and trend downward.
- No CUDA out-of-memory errors — if you hit one, lower `--micro-batch-size`
  (grad accumulation keeps the effective batch size the same).
- `checkpoints/latest.pt` and `checkpoints/best.pt` should appear after the
  first eval at step 100.
- Val loss should track train loss reasonably closely at this scale/step
  count — a big gap this early would be a red flag worth stopping to
  investigate, not expected overfitting.

## Result

Smoke run (800 steps, ~13 min): loss `9.01 -> 2.3853` train / `2.4061` val.

Full run (one epoch, 16,000 steps — exact count computed from the real
`data/train.bin` token count, not the ~36k rough estimate guessed before
running): loss `2.39 -> 1.5291` train / `1.5531` val, ~18,013s (~5.0 hours).
Train/val stayed close throughout — no overfitting signal. Best checkpoint:
`checkpoints/best.pt`.

## Next

Tutorial 5: baseline inference — naive greedy/sampling generation without a
KV cache, to get a reference latency before tutorial 6 adds one.
