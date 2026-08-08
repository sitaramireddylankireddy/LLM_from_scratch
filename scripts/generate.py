"""Baseline text generation from TinyLLM — no KV cache.

Every generated token triggers a full forward pass over the *entire*
sequence so far (prompt + everything generated up to that point) — nothing
from the previous step is reused. This is deliberately naive: it's the
O(n^2)-total-compute baseline that tutorial 6's KV cache is built to fix,
and this script's timing output is the number we'll compare against.

Usage:
    python scripts/generate.py --prompt "Once upon a time"
    python scripts/generate.py --prompt "The little dog" --greedy
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tokenizers import Tokenizer

from model import TinyLLM


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    model = TinyLLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt.get("best_val_loss")


@torch.no_grad()
def warmup(model, idx, device, n=10):
    """Run a few throwaway forward passes before timing starts.

    The first several CUDA calls pay one-time costs (memory allocator
    growing its pool, cuBLAS/cuDNN picking kernel algorithms) that have
    nothing to do with sequence length. Without this, that cold-start cost
    lands on the first few generated tokens and swamps the actual
    per-token latency trend we're trying to measure.
    """
    for _ in range(n):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            model(idx)
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature, top_k, eot_id, device):
    """Naive autoregressive generation: re-runs the full forward pass on the
    whole sequence so far for every single new token. No caching of any kind.
    """
    per_token_seconds = []
    for _ in range(max_new_tokens):
        if idx.shape[1] >= model.config.max_seq_len:
            print(f"\n[stopped: hit max_seq_len={model.config.max_seq_len} — this naive "
                  f"generator has no sliding window; that's future-tutorial territory "
                  f"once the KV cache changes how context is managed]")
            break

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _ = model(idx)  # recomputes attention over the ENTIRE sequence every call
        logits = logits[:, -1, :]

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        if device == "cuda":
            torch.cuda.synchronize()
        per_token_seconds.append(time.perf_counter() - t0)

        idx = torch.cat([idx, next_id], dim=1)
        if next_id.item() == eot_id:
            break

    return idx, per_token_seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--greedy", action="store_true",
        help="deterministic argmax decoding (overrides temperature/top-k)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.greedy:
        args.temperature = 0.0

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    model, config, best_val_loss = load_model(args.checkpoint, device)
    print(f"Loaded {model.num_params():,}-param model from {args.checkpoint} "
          f"(checkpoint val loss: {best_val_loss:.4f})")

    prompt_ids = tokenizer.encode(args.prompt).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    warmup(model, idx, device)

    t_start = time.perf_counter()
    out_idx, per_token_seconds = generate(
        model, idx, args.max_new_tokens, args.temperature, args.top_k, eot_id, device
    )
    total_time = time.perf_counter() - t_start

    text = tokenizer.decode(out_idx[0].tolist())
    n_generated = len(per_token_seconds)

    print(f"\n--- Generated ({n_generated} tokens) ---")
    print(text)

    print(f"\n--- Baseline (no KV cache) latency ---")
    print(f"Total time: {total_time:.3f}s for {n_generated} tokens "
          f"({n_generated / total_time:.1f} tokens/sec)")
    if n_generated >= 10:
        k = max(1, n_generated // 5)
        first = sum(per_token_seconds[:k]) / k
        last = sum(per_token_seconds[-k:]) / k
        print(f"Avg latency, first {k} tokens: {first * 1000:.1f} ms/token")
        print(f"Avg latency, last {k} tokens:  {last * 1000:.1f} ms/token "
              f"({last / first:.2f}x slower — this growth is the cost of "
              f"recomputing the whole prefix every step; tutorial 6's KV "
              f"cache eliminates it)")


if __name__ == "__main__":
    main()
