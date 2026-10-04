# LLM From Scratch — Tutorial Roadmap

Goal: build a decoder-only LLM from scratch, then implement inference-serving
internals — KV cache strategies, paged attention, and custom CUDA kernels —
on top of it.

Hardware: NVIDIA GeForce RTX 2050, 4GB VRAM (laptop GPU, driver 546.18 / CUDA 12.3).

**Scope note:** a 1B-parameter model is not trainable on 4GB VRAM — mixed
precision + 8-bit Adam still needs roughly 10-16GB for weights + gradients +
optimizer state alone, before activations. We're training a much smaller model
(10M-125M params, GPT-2-small / nanoGPT scale) with a modern architecture
(RoPE, RMSNorm, SwiGLU, GQA) instead. Paged attention, KV cache strategies,
and CUDA kernels are inference-time techniques — they're independent of model
size, so everything built at small scale transfers unchanged to a bigger model
later.

| # | Tutorial | Outcome | Status |
|---|---|---|---|
| 1 | [Setup](readme_tutorial_1.md) | Python env, PyTorch+CUDA verified on the RTX 2050 | ✅ Done |
| 2 | [Tokenizer & data pipeline](readme_tutorial_2.md) | Custom BPE tokenizer (TinyStories, 8192 vocab), corpus tokenized to `.bin` | ✅ Done |
| 3 | [Model architecture from scratch](readme_tutorial_3.md) | Decoder-only transformer: RMSNorm, RoPE, GQA, SwiGLU — hand-written (~21M params) | ✅ Done |
| 4 | [Training loop](readme_tutorial_4.md) | Mixed precision (bf16), grad accumulation, TensorBoard logging, checkpointing — trained 1 epoch, val loss 1.55 | ✅ Done |
| 5 | [Baseline inference](readme_tutorial_5.md) | Naive greedy/sampling generation, no cache — 0.878s/100 tokens (113.8 tok/s) reference | ✅ Done |
| 6 | [Naive KV cache](readme_tutorial_6.md) | Append-only cache — correctness confirmed (greedy match), but `torch.cat`-per-step makes it slower than baseline at this scale (see readme) | ✅ Done |
| 7 | [Static batching](readme_tutorial_7.md) | Left-padded batched generation — 7.9x throughput vs. sequential, padding/finish-waste measured; continuous batching deferred to #8 | ✅ Done |
| 8 | [Paged attention (Python reference)](readme_tutorial_8.md) | Block-based KV cache — bit-exact correctness, 16.7% memory waste vs #7's 36.3%; found+fixed a hot-loop overhead bug along the way | ✅ Done |
| 9 | Triton primer | Gentler ramp to custom kernels before raw CUDA (likely via WSL2 — see below) | ⬜ Not started |
| 10 | Custom CUDA kernel | Hand-written CUDA/C++ PyTorch extension for attention | ⬜ Not started |
| 11 | Advanced KV cache strategies | MQA/GQA, quantized (int8/fp8) KV cache, sliding-window, prefix caching | ⬜ Not started |
| 12 | Mini inference server | Wire it together: paged attention + custom kernels + continuous batching | ⬜ Not started |

## Notes carried forward between tutorials

- Official `triton` PyPI package has no Windows wheels (Linux-only). Tutorial 9
  (and likely 10) will probably move to WSL2 for CUDA/Triton kernel work.
- Environment: Python venv managed via the Windows `py` launcher (`py -3.12`),
  not the system default Python (3.14, unsupported by PyTorch at time of writing).
