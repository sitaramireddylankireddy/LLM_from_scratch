"""Batched text generation with a naive KV cache — static batching.

Contrast with generate_kv_cache.py (one sequence at a time): here N prompts
of different lengths are padded (on the LEFT) to a common length and
generated together in lockstep, one new token per sequence per step. This
amortizes each CUDA kernel launch across N sequences' worth of work instead
of one — which is what actually addresses the launch-bound behavior found
in tutorials 5-6, where a single tiny sequence couldn't give the GPU enough
work per kernel call to matter.

Left-padding + explicit position_ids (rather than right-padding) is the
standard approach: it keeps "the current token" at the same tensor index
for every sequence, so a single `logits[:, -1, :]` works for the whole
batch at every decode step.

Static batching's cost: the whole batch only finishes when its LONGEST
sequence finishes (or hits max_new_tokens) — every sequence that reaches
its own <|endoftext|> earlier keeps being computed anyway, for nothing.
This script measures that waste directly (padding waste at prefill,
post-finish waste during decode), and runs the same prompts through the
sequential (batch-size-1) path in the same process for a same-conditions
throughput comparison.

Usage:
    python scripts/generate_batch.py
    python scripts/generate_batch.py --max-new-tokens 60 --greedy
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tokenizers import Tokenizer

from model import TinyLLM

DEFAULT_PROMPTS = [
    "Once upon a time",
    "Hi How are you",
    "The little dog",
    "Lily and Ben went to the park",
    "One day, a boy named Tom found a box",
    "The sun was shining and the birds were singing today",
    "Sara had a red ball",
    "In the forest there lived a small rabbit",
]


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]
    model = TinyLLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt.get("best_val_loss")


def sample_next_token(logits, temperature, top_k):
    # logits: [B, vocab]
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def build_padded_batch(encoded, pad_id, device):
    """Left-pad a list of token-id lists to a common length.

    Returns idx [B, max_len], attention_mask [B, max_len] (1=real, 0=pad),
    position_ids [B, max_len] (each sequence's real tokens numbered 0..L-1
    regardless of how much padding precedes them), and each prompt's real
    length.
    """
    lengths = [len(ids) for ids in encoded]
    max_len = max(lengths)
    B = len(encoded)

    idx = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    position_ids = torch.zeros((B, max_len), dtype=torch.long)

    for b, ids in enumerate(encoded):
        L = len(ids)
        pad_len = max_len - L
        idx[b, pad_len:] = torch.tensor(ids, dtype=torch.long)
        attention_mask[b, pad_len:] = 1
        position_ids[b, pad_len:] = torch.arange(L)
        # position_ids[b, :pad_len] stays 0 — a safe filler, since those
        # positions are fully masked out of attention (see model.py's
        # ModelConfig.mask_neg_inf docstring for why that's NaN-safe).

    return idx.to(device), attention_mask.to(device), position_ids.to(device), lengths


@torch.no_grad()
def warmup_batch(model, idx, attention_mask, position_ids, device, n=5):
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        _, _, kv_cache = model(idx, use_cache=True, position_ids=position_ids, attention_mask=attention_mask)
    B = idx.shape[0]
    dummy_next = idx[:, -1:].clone()
    running_mask = attention_mask
    pos = position_ids[:, -1:].clone()
    for _ in range(n):
        pos = pos + 1
        running_mask = torch.cat([running_mask, torch.ones((B, 1), dtype=running_mask.dtype, device=device)], dim=1)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, _, kv_cache = model(
                dummy_next, past_kv_list=kv_cache, use_cache=True, position_ids=pos, attention_mask=running_mask
            )
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate_batch(model, idx, attention_mask, position_ids, lengths, max_new_tokens, temperature, top_k, eot_id, device):
    B = idx.shape[0]
    finish_step = [None] * B  # decode step (0-indexed over generated tokens) each sequence hit EOT

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits, _, kv_cache = model(idx, use_cache=True, position_ids=position_ids, attention_mask=attention_mask)
    next_ids = sample_next_token(logits[:, -1, :], temperature, top_k)  # [B, 1]
    if device == "cuda":
        torch.cuda.synchronize()
    step_seconds = [time.perf_counter() - t0]

    out = torch.cat([idx, next_ids], dim=1)
    running_mask = attention_mask
    cur_pos = torch.tensor(lengths, dtype=torch.long, device=device)  # position of `next_ids`

    for b in range(B):
        if next_ids[b, 0].item() == eot_id:
            finish_step[b] = 0

    for i in range(max_new_tokens - 1):
        if all(f is not None for f in finish_step):
            break
        cached_len = kv_cache[0][0].shape[2]
        if cached_len >= model.config.max_seq_len:
            print(f"\n[stopped: hit max_seq_len={model.config.max_seq_len}]")
            break

        step_position_ids = cur_pos.unsqueeze(1)
        running_mask = torch.cat([running_mask, torch.ones((B, 1), dtype=running_mask.dtype, device=device)], dim=1)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _, kv_cache = model(
                next_ids, past_kv_list=kv_cache, use_cache=True,
                position_ids=step_position_ids, attention_mask=running_mask,
            )
        next_ids = sample_next_token(logits[:, -1, :], temperature, top_k)
        if device == "cuda":
            torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - t0)

        out = torch.cat([out, next_ids], dim=1)
        cur_pos = cur_pos + 1
        for b in range(B):
            if finish_step[b] is None and next_ids[b, 0].item() == eot_id:
                finish_step[b] = i + 1

    return out, step_seconds, finish_step


@torch.no_grad()
def generate_sequential_one(model, idx, max_new_tokens, temperature, top_k, eot_id, device):
    """Same naive-cache algorithm as generate_kv_cache.py, batch size 1 —
    used here purely as the comparison baseline, run under identical
    conditions (same process, same warm GPU state) as the batched path.
    """
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits, _, kv_cache = model(idx, use_cache=True)
    next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
    out = torch.cat([idx, next_id], dim=1)
    if next_id.item() == eot_id:
        return out

    for _ in range(max_new_tokens - 1):
        if kv_cache[0][0].shape[2] >= model.config.max_seq_len:
            break
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _, kv_cache = model(next_id, past_kv_list=kv_cache, use_cache=True)
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
        out = torch.cat([out, next_id], dim=1)
        if next_id.item() == eot_id:
            break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--prompts", type=str, default=None, help="'|'-separated list, overrides the built-in default prompts")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.greedy:
        args.temperature = 0.0

    prompts = args.prompts.split("|") if args.prompts else DEFAULT_PROMPTS
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    torch.manual_seed(args.seed)
    model, config, best_val_loss = load_model(args.checkpoint, device)
    print(f"Loaded {model.num_params():,}-param model (checkpoint val loss: {best_val_loss:.4f})")
    print(f"Batch of {len(prompts)} prompts, max_new_tokens={args.max_new_tokens}\n")

    encoded = [tokenizer.encode(p).ids for p in prompts]
    idx, attention_mask, position_ids, lengths = build_padded_batch(encoded, pad_id=eot_id, device=device)
    max_len = idx.shape[1]

    warmup_batch(model, idx, attention_mask, position_ids, device)

    # --- Batched run ---
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    out, step_seconds, finish_step = generate_batch(
        model, idx, attention_mask, position_ids, lengths,
        args.max_new_tokens, args.temperature, args.top_k, eot_id, device,
    )
    batched_time = time.perf_counter() - t0
    n_decode_steps = len(step_seconds)

    print("--- Batched generation ---")
    batched_texts = []
    batched_token_ids = []
    for b in range(len(prompts)):
        gen_len = (finish_step[b] + 1) if finish_step[b] is not None else n_decode_steps
        real_tokens = out[b, max_len - lengths[b]: max_len + gen_len].tolist()  # this sequence's prompt + its own real generated tokens
        text = tokenizer.decode(real_tokens)
        batched_texts.append(text)
        batched_token_ids.append(real_tokens)
        finished_note = f"finished at token {finish_step[b] + 1}" if finish_step[b] is not None else "did not finish (hit max_new_tokens)"
        print(f"[{b}] ({finished_note}) {text}")

    # --- Sequential comparison run, same prompts, same process ---
    t0 = time.perf_counter()
    seq_texts = []
    seq_token_ids = []
    seq_tokens_generated = 0
    for b, ids in enumerate(encoded):
        # Note: this can't reproduce the batched run's exact sampled tokens under
        # temperature > 0 — the batched run draws all B sequences from one shared
        # RNG call per step, sequential draws each sequence from its own fresh
        # stream. Only matters for --greedy (no randomness involved either way).
        torch.manual_seed(args.seed + b)
        p_idx = torch.tensor([ids], dtype=torch.long, device=device)
        out_seq = generate_sequential_one(model, p_idx, args.max_new_tokens, args.temperature, args.top_k, eot_id, device)
        seq_tokens_generated += out_seq.shape[1] - len(ids)
        seq_token_ids.append(out_seq[0].tolist())
        seq_texts.append(tokenizer.decode(out_seq[0].tolist()))
    sequential_time = time.perf_counter() - t0

    # --- Waste accounting ---
    prefill_slots = len(prompts) * max_len
    prefill_useful = sum(lengths)
    prefill_waste_pct = 100 * (1 - prefill_useful / prefill_slots)

    decode_slots = len(prompts) * n_decode_steps
    decode_useful = sum((finish_step[b] + 1) if finish_step[b] is not None else n_decode_steps for b in range(len(prompts)))
    decode_waste_pct = 100 * (1 - decode_useful / decode_slots) if decode_slots else 0.0

    batched_real_tokens = decode_useful

    print(f"\n--- Batched vs. sequential (same {len(prompts)} prompts, same run) ---")
    print(f"Batched:    {batched_time:.3f}s total, {batched_real_tokens} real tokens generated "
          f"({batched_real_tokens / batched_time:.1f} tokens/sec)")
    print(f"Sequential: {sequential_time:.3f}s total, {seq_tokens_generated} real tokens generated "
          f"({seq_tokens_generated / sequential_time:.1f} tokens/sec)")
    print(f"Speedup (batched vs. sequential): {sequential_time / batched_time:.2f}x")
    print(f"\nPrefill padding waste:  {prefill_waste_pct:.1f}% of prefill compute was on padding "
          f"({prefill_slots - prefill_useful} of {prefill_slots} token-slots)")
    print(f"Decode finish waste:    {decode_waste_pct:.1f}% of decode compute was on sequences that had "
          f"already hit <|endoftext|> ({decode_slots - decode_useful} of {decode_slots} token-slots) — "
          f"this is exactly what continuous batching (tutorial 8) eliminates")

    if args.greedy:
        print("\n--- Correctness check: batched vs. sequential greedy output must match ---")
        all_match = True
        for b in range(len(prompts)):
            match = batched_texts[b] == seq_texts[b]
            all_match &= match
            print(f"[{b}] {'PASS' if match else 'FAIL'}")
            if not match:
                a, s = batched_token_ids[b], seq_token_ids[b]
                first_diff = next((i for i in range(min(len(a), len(s))) if a[i] != s[i]), min(len(a), len(s)))
                print(f"    diverges at token index {first_diff} of {len(a)} "
                      f"(prompt was {lengths[b]} tokens) — "
                      f"{'right at/before the prompt ends: likely a real padding/position_ids bug' if first_diff < lengths[b] + 2 else 'well into generation: likely a tiny bf16 numerical difference between batch-size-8 and batch-size-1 matmuls flipping an argmax tie, not a logic bug'}")
                print(f"    batched:    ...{tokenizer.decode(a[max(0, first_diff - 5):first_diff + 8])}...")
                print(f"    sequential: ...{tokenizer.decode(s[max(0, first_diff - 5):first_diff + 8])}...")
        print("ALL MATCH" if all_match else "MISMATCH")


if __name__ == "__main__":
    main()
