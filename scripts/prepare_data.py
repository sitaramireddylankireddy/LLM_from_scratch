"""Tokenize TinyStories into train/val .bin files of uint16 token ids.

Each story is followed by an <|endoftext|> token so the model can learn
document boundaries. Token ids are stored as raw uint16 (vocab size < 65536)
so training can later memory-map the file instead of loading it all into RAM.

Usage:
    python scripts/prepare_data.py
"""
import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


def tokenize_split(dataset, tokenizer, eot_id):
    ids = []
    for example in tqdm(dataset, desc="tokenizing"):
        encoding = tokenizer.encode(example["text"])
        ids.extend(encoding.ids)
        ids.append(eot_id)
    return np.array(ids, dtype=np.uint16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json")
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eot_id = tokenizer.token_to_id("<|endoftext|>")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, hf_split in [("train", "train"), ("val", "validation")]:
        print(f"\nLoading TinyStories [{hf_split}]...")
        dataset = load_dataset("roneneldan/TinyStories", split=hf_split)

        arr = tokenize_split(dataset, tokenizer, eot_id)
        out_path = out_dir / f"{split_name}.bin"
        arr.tofile(out_path)
        print(f"{split_name}: {len(arr):,} tokens -> {out_path} ({arr.nbytes / 1e6:.1f} MB)")

        if split_name == "train":
            sample = tokenizer.decode(arr[:60].tolist())
            print(f"Sanity check, decoded first 60 tokens:\n  {sample!r}")


if __name__ == "__main__":
    main()
