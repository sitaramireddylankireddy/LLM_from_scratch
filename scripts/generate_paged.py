"""Text generation using a paged (block-based) KV cache — tutorial 8.

Pure PyTorch reference: each sequence's K/V live in fixed-size blocks
carved out of one shared pool (paged_cache.PagedKVCache), instead of
tutorial 6's per-sequence tensor grown with torch.cat every step. Two
things get measured here, against tutorials 6 and 7's established numbers:

1. SINGLE-SEQUENCE: paged vs. tutorial 6's cat-based cache. Writing a new
   token is now an in-place write into the current block (no reallocation),
   so this should be at least as fast — and must produce BIT-EXACT
   identical greedy output to tutorial 6, since it's the same B=1
   computation with the same K/V values, just stored differently. No
   numerical-drift caveat applies here (that only arises when *batch size*
   changes what kernel/reduction order gets used — this comparison never
   changes batch size).

2. MULTI-SEQUENCE: 8 prompts, each with its own block table in the SAME
   shared pool, stepped in a Python loop (one forward_paged() call per
   sequence per round) rather than tutorial 7's single fused batched
   matmul. This trades tutorial 7's throughput advantage for two things
   pure block-based paging gets almost for free:
     - near-zero padding waste (a sequence only ever reserves up to
       block_size-1 extra tokens, not padded out to the batch's longest
       prompt)
     - zero "finish waste" (a finished sequence's loop iteration is simply
       skipped — no lockstep tensor forcing every sequence to keep being
       computed until the whole batch's longest sequence is done)
   Expect this to be SLOWER in wall-clock than tutorial 7, because looping
   per sequence in Python reintroduces per-sequence kernel-launch overhead.
   Getting memory efficiency AND throughput at the same time needs a fused
   kernel that reads directly from non-contiguous blocks across the whole
   batch in one launch — exactly what tutorial 10's custom CUDA kernel is
   for. A pure-Python reference can give you one advantage or the other,
   not both at once.

Usage:
    python scripts/generate_paged.py --greedy
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tokenizers import Tokenizer

from model import TinyLLM
from paged_cache import PagedKVCache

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
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def make_cache(model, config, num_blocks, block_size, device):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    head_dim = config.hidden_dim // config.n_heads
    cache = PagedKVCache(
        n_layers=config.n_layers, num_blocks=num_blocks, block_size=block_size,
        n_kv_heads=config.n_kv_heads, head_dim=head_dim, device=device, dtype=dtype,
    )
    pool_mb = (cache.k_pool.nelement() + cache.v_pool.nelement()) * cache.k_pool.element_size() / 1e6
    print(f"Paged pool: {num_blocks} blocks x {block_size} tokens = {num_blocks * block_size} token capacity, "
          f"{pool_mb:.1f} MB")
    return cache


@torch.no_grad()
def warmup_paged(model, cache, prompt_ids, device, n=5):
    seq_id = "__warmup__"
    cache.allocate_sequence(seq_id)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits = model.forward_paged(idx, cache, seq_id)
    next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    for _ in range(n):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model.forward_paged(next_id, cache, seq_id)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    if device == "cuda":
        torch.cuda.synchronize()
    cache.free_sequence(seq_id)


@torch.no_grad()
def generate_one_paged(model, cache, seq_id, prompt_ids, max_new_tokens, temperature, top_k, eot_id, device):
    cache.allocate_sequence(seq_id)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits = model.forward_paged(idx, cache, seq_id)
    next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
    out_ids = list(prompt_ids) + [next_id.item()]

    if next_id.item() != eot_id:
        for _ in range(max_new_tokens - 1):
            if cache.seq_lens[seq_id] >= model.config.max_seq_len:
                break
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model.forward_paged(next_id, cache, seq_id)
            next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
            out_ids.append(next_id.item())
            if next_id.item() == eot_id:
                break

    cache.free_sequence(seq_id)
    return out_ids


@torch.no_grad()
def generate_one_cat_cache(model, prompt_ids, max_new_tokens, temperature, top_k, eot_id, device):
    """Tutorial 6's cat-based cache, reimplemented inline for a same-process
    comparison baseline (mirrors generate_kv_cache.py's algorithm)."""
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits, _, kv_cache = model(idx, use_cache=True)
    next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
    out_ids = list(prompt_ids) + [next_id.item()]

    if next_id.item() != eot_id:
        for _ in range(max_new_tokens - 1):
            if kv_cache[0][0].shape[2] >= model.config.max_seq_len:
                break
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits, _, kv_cache = model(next_id, past_kv_list=kv_cache, use_cache=True)
            next_id = sample_next_token(logits[:, -1, :], temperature, top_k)
            out_ids.append(next_id.item())
            if next_id.item() == eot_id:
                break
    return out_ids


@torch.no_grad()
def generate_batch_paged(model, cache, encoded, max_new_tokens, temperature, top_k, eot_id, device):
    B = len(encoded)
    seq_ids = [f"seq{i}" for i in range(B)]
    out_ids = [list(ids) for ids in encoded]
    finished = [False] * B
    finish_step = [None] * B

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    next_ids = [None] * B
    for b in range(B):
        cache.allocate_sequence(seq_ids[b])
        idx = torch.tensor([encoded[b]], dtype=torch.long, device=device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model.forward_paged(idx, cache, seq_ids[b])
        nid = sample_next_token(logits[:, -1, :], temperature, top_k)
        next_ids[b] = nid
        out_ids[b].append(nid.item())
        if nid.item() == eot_id:
            finished[b] = True
            finish_step[b] = 0

    for step in range(1, max_new_tokens):
        if all(finished):
            break
        for b in range(B):
            if finished[b]:
                continue  # skip entirely -- the benefit a shared pool + per-sequence stepping gives for free
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model.forward_paged(next_ids[b], cache, seq_ids[b])
            nid = sample_next_token(logits[:, -1, :], temperature, top_k)
            next_ids[b] = nid
            out_ids[b].append(nid.item())
            if nid.item() == eot_id:
                finished[b] = True
                finish_step[b] = step

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0

    total_blocks_used = sum(len(cache.block_tables[sid]) for sid in seq_ids)
    for sid in seq_ids:
        cache.free_sequence(sid)

    return out_ids, finish_step, total_time, total_blocks_used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="Hi How are you")
    parser.add_argument("--prompts", type=str, default=None, help="'|'-separated, overrides default prompts for the batch section")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--batch-max-new-tokens", type=int, default=60)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.greedy:
        args.temperature = 0.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    torch.manual_seed(args.seed)
    model, config, best_val_loss = load_model(args.checkpoint, device)
    print(f"Loaded {model.num_params():,}-param model (checkpoint val loss: {best_val_loss:.4f})\n")

    # ============ Part 1: single sequence, paged vs. cat-based (tutorial 6) ============
    print("=== Single sequence: paged vs. tutorial 6's cat-based cache ===")
    prompt_ids = tokenizer.encode(args.prompt).ids
    cache = make_cache(model, config, args.num_blocks, args.block_size, device)
    warmup_paged(model, cache, prompt_ids, device)

    t0 = time.perf_counter()
    paged_ids = generate_one_paged(model, cache, "single", prompt_ids, args.max_new_tokens, args.temperature, args.top_k, eot_id, device)
    paged_time = time.perf_counter() - t0
    paged_new = len(paged_ids) - len(prompt_ids)

    t0 = time.perf_counter()
    cat_ids = generate_one_cat_cache(model, prompt_ids, args.max_new_tokens, args.temperature, args.top_k, eot_id, device)
    cat_time = time.perf_counter() - t0
    cat_new = len(cat_ids) - len(prompt_ids)

    print(f"Paged:     {paged_time:.3f}s for {paged_new} tokens ({paged_new / paged_time:.1f} tok/s)")
    print(f"Cat-based: {cat_time:.3f}s for {cat_new} tokens ({cat_new / cat_time:.1f} tok/s)")
    print(f"Generated: {tokenizer.decode(paged_ids)}")

    if args.greedy:
        match = paged_ids == cat_ids
        print(f"Correctness (must be bit-exact, same B=1 computation either way): {'PASS' if match else 'FAIL'}")

    # ============ Part 2: batch of 8, paged (Python loop) vs. tutorial 7's padded batch ============
    print("\n=== Batch of 8: paged (per-sequence loop) memory/waste vs. tutorial 7's padded batch ===")
    prompts = args.prompts.split("|") if args.prompts else DEFAULT_PROMPTS
    encoded = [tokenizer.encode(p).ids for p in prompts]
    lengths = [len(ids) for ids in encoded]

    cache2 = make_cache(model, config, args.num_blocks, args.block_size, device)
    warmup_paged(model, cache2, encoded[0], device)

    torch.manual_seed(args.seed)
    out_ids, finish_step, batch_time, total_blocks_used = generate_batch_paged(
        model, cache2, encoded, args.batch_max_new_tokens, args.temperature, args.top_k, eot_id, device
    )

    real_tokens = sum((finish_step[b] + 1) if finish_step[b] is not None else (len(out_ids[b]) - lengths[b]) for b in range(len(prompts)))
    reserved_tokens = total_blocks_used * args.block_size
    waste_pct = 100 * (1 - real_tokens / reserved_tokens) if reserved_tokens else 0.0

    print(f"Paged batched: {batch_time:.3f}s total, {real_tokens} real tokens generated "
          f"({real_tokens / batch_time:.1f} tokens/sec)")
    print(f"Blocks used: {total_blocks_used} ({total_blocks_used * args.block_size} token capacity reserved) "
          f"for {real_tokens} real tokens -> {waste_pct:.1f}% waste "
          f"(vs. tutorial 7's 36.3% padding waste on the same 8 prompts)")
    print("(Wall-clock speed here is expected to trail tutorial 7's single fused batched matmul — "
          "see this script's module docstring for why.)")


if __name__ == "__main__":
    main()
