"""Train a byte-level BPE tokenizer from scratch on TinyStories.

Usage:
    python scripts/train_tokenizer.py --vocab-size 8192
"""
import argparse
from pathlib import Path

from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer


def iter_text(dataset, text_field="text", limit=None):
    for i, example in enumerate(dataset):
        if limit is not None and i >= limit:
            break
        yield example[text_field]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--out-dir", type=str, default="tokenizer")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap the number of examples used to fit the tokenizer (full train split works fine for TinyStories, ~2M rows)",
    )
    args = parser.parse_args()

    print("Loading TinyStories (train split)...")
    dataset = load_dataset("roneneldan/TinyStories", split="train")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        iter_text(dataset, limit=args.limit),
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tokenizer.json"
    tokenizer.save(str(out_path))
    print(f"Saved tokenizer to {out_path} (vocab size {tokenizer.get_vocab_size()})")


if __name__ == "__main__":
    main()
