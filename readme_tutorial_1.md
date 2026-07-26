# Tutorial 1: Setup

Goal: get a working Python + PyTorch + CUDA environment that can see the GPU,
and confirm what model scale is realistic on the available hardware.

## Hardware / driver

- GPU: NVIDIA GeForce RTX 2050, **4096 MiB (4GB) VRAM**
- Driver: 546.18, CUDA (driver-supported) version: 12.3
  - This caps us to CUDA 12.1-12.3 wheel builds. Torch `cu124`+ builds require
    driver ≥551, so we install the `cu121` build instead.

## Why not 1B parameters

Training needs memory for weights + gradients + optimizer state + activations.
Even with mixed precision and 8-bit Adam, the floor is roughly **10-16 bytes
per parameter** for weights/gradients/optimizer state alone:

| Component | Precision | Bytes/param |
|---|---|---|
| Weights | fp16 | 2 |
| Gradients | fp16 | 2 |
| Optimizer state (8-bit Adam) | int8 x2 | ~2-4 |
| Master weight copy | fp32 | 4 |

For 1B params that's **~10-16GB minimum**, before a single activation tensor —
not achievable on 4GB. Decision: train a **10M-125M parameter** model instead
(GPT-2-small / nanoGPT scale). Paged attention, KV cache strategies, and CUDA
kernels are inference-serving techniques independent of model size, so this
doesn't cost us anything on the actual learning goal — it just means faster
iteration.

## Steps performed

1. **Checked GPU/driver:**
   ```powershell
   nvidia-smi
   ```
   Confirmed RTX 2050, 4GB VRAM, driver 546.18, CUDA 12.3.

2. **Checked default Python — found it was too new:**
   ```powershell
   python --version   # Python 3.14.3 — no PyTorch wheels available yet
   ```

3. **Installed Python 3.12 alongside 3.14**, then created the project venv
   with it explicitly via the `py` launcher:
   ```powershell
   py -0p                        # list installed Python versions
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version              # Python 3.12.10
   python -m pip install --upgrade pip
   ```

4. **Installed PyTorch with CUDA 12.1 support** (matches the driver's max
   supported CUDA of 12.3):
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

5. **Verified GPU visibility to PyTorch:**
   ```powershell
   python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
   ```
   Output:
   ```
   2.5.1+cu121
   True
   NVIDIA GeForce RTX 2050
   ```

6. **Installed remaining base tooling:**
   ```powershell
   pip install ninja numpy tqdm
   ```
   Skipped `triton` here — the official PyPI package ships no Windows wheels
   (Linux-only). Deferred to tutorial 9, likely under WSL2.

## Result

- Python 3.12.10 venv at `c:\repos\LLM_from_scratch\.venv`
- `torch==2.5.1+cu121`, CUDA available, RTX 2050 detected
- `ninja`, `numpy`, `tqdm` installed
- Target model scale for training: 10M-125M parameters

## Next

Tutorial 2: tokenizer & data pipeline.
