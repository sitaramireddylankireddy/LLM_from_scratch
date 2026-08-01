"""Sanity-check the model from model.py: shapes, param count, causal masking, GPU memory.

Usage:
    python scripts/smoke_test_model.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model import ModelConfig, TinyLLM


def main():
    config = ModelConfig()
    model = TinyLLM(config)

    total = model.num_params()
    non_emb = model.num_params(exclude_embedding=True)
    print(f"Config: {config}")
    print(f"Total parameters:            {total:,}")
    print(f"Non-embedding parameters:    {non_emb:,}")
    print(f"Embedding (tied) parameters: {total - non_emb:,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"\nRunning smoke test on: {device}")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    batch_size, seq_len = 4, config.max_seq_len
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    logits, loss = model(idx, targets)
    expected_shape = (batch_size, seq_len, config.vocab_size)
    print(f"Logits shape: {tuple(logits.shape)}  (expected {expected_shape})")
    assert tuple(logits.shape) == expected_shape, "logits shape mismatch"

    expected_loss = math.log(config.vocab_size)
    print(f"Loss: {loss.item():.4f}  (untrained model should be near ln(vocab_size) = {expected_loss:.4f})")

    # Causal mask correctness: changing the last token must not change any earlier-position logits.
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % config.vocab_size
    logits2, _ = model(idx2)
    same = torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-4)
    print(f"Causal mask check (earlier logits unaffected by last token): {'PASS' if same else 'FAIL'}")

    if device == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        print(f"Peak GPU memory used: {peak_mb:.1f} MB")

    print("\nSmoke test passed." if same else "\nSmoke test FAILED causal mask check.")


if __name__ == "__main__":
    main()
