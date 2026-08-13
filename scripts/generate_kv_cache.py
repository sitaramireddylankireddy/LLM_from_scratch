"""Text generation from TinyLLM using a naive (append-only) KV cache.

Contrast with scripts/generate.py: there, every generated token re-runs the
full forward pass over the whole sequence so far. Here, the prompt is
processed once ("prefill"), caching every layer's K/V; after that, each new
token only computes its own Q/K/V, appends it to the cached K/V, and attends
against the cache — no recomputation of anything already seen.

Mirrors generate.py's CLI flags/defaults/warmup methodology exactly, so the
two scripts' timing output is directly comparable.

Usage:
    python scripts/generate_kv_cache.py --prompt "Once upon a time"
    python scripts/generate_kv_cache.py --prompt "Hi How are you" --greedy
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


def sample_next_token(logits, temperature, top_k):
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def warmup(model, idx, device, n=5):
    """Warm up CUDA for both shapes this script actually uses: the
    multi-token prefill forward, and the single-token decode forward with a
    growing cache. No sampling here (forward passes only), so this doesn't
    touch RNG state — the real run's randomness is unaffected.
    """
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, _, kv_cache = model(idx, use_cache=True)
    dummy_next = idx[:, -1:].clone()
    for _ in range(n):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, _, kv_cache = model(dummy_next, past_kv_list=kv_cache, use_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens, temperature, top_k, eot_id, device):
    per_token_seconds = []

    # Prefill: one forward pass over the whole prompt, builds the initial cache.
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits, _, kv_cache = model(idx, use_cache=True)
    next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
    if device == "cuda":
        torch.cuda.synchronize()
    per_token_seconds.append(time.perf_counter() - t0)

    idx_out = torch.cat([idx, next_id], dim=1)
    if next_id.item() == eot_id:
        return idx_out, per_token_seconds

    # Decode: each step feeds ONLY the single most recent token — the cache
    # already holds every earlier token's K/V, so nothing else is recomputed.
    for _ in range(max_new_tokens - 1):
        cached_len = kv_cache[0][0].shape[2]
        if cached_len >= model.config.max_seq_len:
            print(f"\n[stopped: hit max_seq_len={model.config.max_seq_len} — see readme_tutorial_5.md's "
                  f"note on why this naive generator has no sliding window]")
            break

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _, kv_cache = model(next_id, past_kv_list=kv_cache, use_cache=True)
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k)

        if device == "cuda":
            torch.cuda.synchronize()
        per_token_seconds.append(time.perf_counter() - t0)

        idx_out = torch.cat([idx_out, next_id], dim=1)
        if next_id.item() == eot_id:
            break

    return idx_out, per_token_seconds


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
    out_idx, per_token_seconds = generate_with_cache(
        model, idx, args.max_new_tokens, args.temperature, args.top_k, eot_id, device
    )
    total_time = time.perf_counter() - t_start

    text = tokenizer.decode(out_idx[0].tolist())
    n_generated = len(per_token_seconds)

    print(f"\n--- Generated ({n_generated} tokens) ---")
    print(text)

    print(f"\n--- KV-cache latency ---")
    print(f"Total time: {total_time:.3f}s for {n_generated} tokens "
          f"({n_generated / total_time:.1f} tokens/sec)")
    if n_generated >= 10:
        k = max(1, n_generated // 5)
        first = sum(per_token_seconds[:k]) / k
        last = sum(per_token_seconds[-k:]) / k
        print(f"Avg latency, first {k} tokens: {first * 1000:.1f} ms/token")
        print(f"Avg latency, last {k} tokens:  {last * 1000:.1f} ms/token "
              f"({last / first:.2f}x) — expect this much closer to 1.0x than "
              f"generate.py's baseline, since every decode step here does the "
              f"same constant amount of work (one new token) regardless of "
              f"how long the sequence has grown.")


if __name__ == "__main__":
    main()
