from datasets import load_dataset
ds = load_dataset('roneneldan/TinyStories', split='train')
print(f'{len(ds):,} stories')
from pathlib import Path
n = Path('data/train.bin').stat().st_size // 2; print(f'{n:,} tokens')
