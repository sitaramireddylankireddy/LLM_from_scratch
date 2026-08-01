# Tutorial 2: Tokenizer & Data Pipeline

Goal: pick a training corpus, train our own tokenizer on it (not reuse GPT-2's),
and turn the corpus into a flat binary token stream ready for training.

## Dataset choice: TinyStories

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) is a
synthetic dataset of short children's stories, generated specifically to let
small models (a few million to tens of millions of parameters) produce
coherent text. That matches our hardware decision from tutorial 1 (10M-125M
param target) far better than a general web-text corpus like OpenWebText,
where models under ~1B params usually just produce incoherent output — we'd
have no way to tell whether bugs in tutorials 3-4 are architecture bugs or
"model too small for this data" issues.

## Libraries used, and why

| Library | Role in this tutorial | Why this one |
|---|---|---|
| `datasets` (Hugging Face) | Downloads and loads TinyStories | Handles the download, caching, and split logic for us; internally backed by Arrow, so even the raw dataset is memory-mapped from disk rather than fully loaded into RAM — the efficiency lesson from tutorial 1 (don't load more than you need into RAM) is already baked into this library before we write a line of our own code |
| `tokenizers` (Hugging Face) | Trains and runs the byte-level BPE tokenizer | Rust-backed, not pure Python — training BPE merges over ~2M stories in pure Python would be painfully slow. This is the same library GPT-2/RoBERTa's tokenizers are built with, so it's production-grade rather than a toy implementation |
| `numpy` | Packs token ids into a fixed-width binary array | Needed to get a compact `uint16` array we can write straight to disk with `.tofile()`, and later `np.memmap` back in tutorial 4 |
| `tqdm` | Progress bar during tokenization | ~2M+ stories takes a few minutes to tokenize; a progress bar tells us it's alive, not hung |

## Tokenizer choice: train our own byte-level BPE, small vocab

We train a fresh byte-level BPE tokenizer rather than reusing GPT-2's
50,257-token vocab (e.g. via `tiktoken`), for one concrete reason: **vocab
size directly sets embedding table size**, and the embedding table is shared
(tied) with the output projection in most small LLMs (we'll wire that tying
up in tutorial 3). At hidden size 512:

| Vocab size | Embedding params |
|---|---|
| 50,257 (GPT-2) | 25.7M |
| 8,192 (ours) | 4.2M |

On a 10-125M parameter budget, GPT-2's vocab alone would eat a huge fraction
of it. See "Why vocab size = 8192" below for the full reasoning, including a
second, often-overlooked memory cost.

Each story is separated by a special `<|endoftext|>` token so the model can
later learn where one story ends and another begins.

## The methods we're actually calling

- **`ByteLevelBPETokenizer()`** — initializes an empty tokenizer whose base
  alphabet is all 256 possible byte values. This is what makes byte-level BPE
  robust: any Unicode text, in any language, decomposes into *some* sequence
  of bytes, so there is never an "unknown token" the way there is with a
  fixed word-level vocabulary.
- **`.train_from_iterator(texts, vocab_size, min_frequency, special_tokens)`**
  — runs the actual BPE merge-learning loop described above, streaming over
  our text instead of requiring it all in memory at once.
  - `min_frequency=2` — a candidate merge must occur at least twice in the
    corpus to be adopted. This is a bias/variance tradeoff: it stops the
    tokenizer from "learning" a merge rule from a single typo or one-off
    string, at the cost of not forming a dedicated token for genuinely rare
    but meaningful subwords (they just fall back to smaller pieces, which is
    a safe failure mode).
  - `special_tokens=["<|endoftext|>"]` — reserves an id for our boundary
    marker up front, so it can never collide with a merge learned from the
    data.
- **`tokenizer.save(...)` / `Tokenizer.from_file(...)`** — serialize/reload
  the vocab + merge rules as a single JSON file. The reload path is what
  tutorial 3+ will use at inference time too.
- **`tokenizer.encode(text).ids`** — applies the learned merges to new text,
  returning the integer id sequence.
- **`tokenizer.decode(ids)`** — the inverse, used only for our sanity check.
- **`np.array(ids, dtype=np.uint16)` + `.tofile(path)`** — packs the id list
  into a fixed-width binary blob (see storage format below).

## Why vocab size = 8192 (and what changes if you raise it)

Vocab size drives *two separate* memory costs, and it's easy to only think
about the first one:

**1. Parameter memory (embedding table)** — scales linearly with vocab size,
independent of batch size or sequence length: `vocab_size × hidden_dim`
weights, plus gradients and optimizer state on top during training (see
tutorial 1's per-parameter byte breakdown). This is the one everyone
remembers.

**2. Activation memory (the output logits tensor)** — easy to forget, and
often *bigger*. Every forward pass produces a logits tensor of shape
`[batch, seq_len, vocab_size]`, which has to be kept around for the
cross-entropy backward pass. Unlike hidden-layer activations, this tensor's
size doesn't depend on the model's hidden dimension at all — only on
`batch × seq_len × vocab_size`. Concretely, at `batch=32, seq_len=256`,
`fp16`:

| Vocab size | Logits tensor (forward) | With backward pass kept too |
|---|---|---|
| 8,192 (ours) | ~134 MB | ~270 MB |
| 50,257 (GPT-2) | ~823 MB | ~1.6 GB |

On a 4GB card, that one tensor going from ~270MB to ~1.6GB is the difference
between comfortable headroom and the model not fitting at all — and this is
*before* counting the embedding table itself, or any other activations.

**Tradeoff going the other way (why not vocab size 1,000 or smaller):**
smaller vocab means each token covers less text, so the same story becomes a
*longer* token sequence. Since self-attention cost scales roughly with
`seq_len²`, over-shrinking the vocab trades memory savings in the embedding/
logits layer for extra compute and memory in every attention layer — and
makes the model work harder to learn dependencies that used to be inside a
single token. There's a sweet spot, not a monotonic "smaller is always
better."

**Why 8192 specifically lands near that sweet spot for us:** TinyStories uses
a deliberately simple, repetitive vocabulary (children's-book English). Most
of the common words and word-fragments in the entire dataset are covered
within a few thousand merges — going to 16k or 32k would mostly add merges
for words that appear rarely, which cost embedding/logit memory but buy
little compression. If we switched to a general web-text corpus later, a
larger vocab (16k-32k) would earn its keep because the vocabulary of ideas
and words is genuinely much bigger.

**Rule of thumb if you want to experiment:** raising `--vocab-size` trades
GPU memory + compute (embedding table and, more importantly, the logits
tensor) for shorter sequences and (if the corpus supports it) better
compression. On this dataset, expect diminishing returns past ~8k-16k.

## Storage format: raw uint16 token ids

Token ids are written to flat `.bin` files as `uint16` (2 bytes/token)
rather than e.g. JSON or a list of Python ints. This lets the training loop
in tutorial 4 `np.memmap` the file directly — no need to load the whole
dataset into RAM, and random-batch sampling becomes a cheap slice of the
memmap instead of a parse.

**Tradeoff:** `uint16` caps us at a 65,536-token vocabulary — plenty of
headroom over our 8,192, but if a future tutorial pushes vocab size past
65,536 (unlikely at this model scale, but worth naming), we'd need to switch
to `uint32`, doubling on-disk size and halving how much of the file the OS
page cache can hold at once. We're also tokenizing each split fully into a
Python list before writing it in one shot — simple and fine for TinyStories
(a few hundred MB), but it wouldn't scale to a many-GB web-text corpus
without switching to chunked/streaming writes.

## Other tradeoffs worth naming

- **Training our own tokenizer vs. reusing a pretrained one (e.g. GPT-2's via
  `tiktoken`):** ours is smaller and better-fit to this dataset, but it's
  now incompatible with any pretrained checkpoint or tokenizer-matched
  benchmark out there — you can't drop in GPT-2 weights later. Since we're
  building everything from scratch anyway, that cost doesn't bite us, but
  it's the reason most people *don't* train a custom tokenizer for anything
  meant to interoperate with existing models.
- **Byte-level base alphabet vs. word-level:** byte-level never hits an
  "unknown token" wall, at the cost of the tokenizer needing more merges to
  reach the same compression a word-level vocabulary would get for free.

## Steps to run

1. **Install the new dependencies:**
   ```powershell
   pip install datasets tokenizers
   ```

2. **Train the tokenizer** (downloads TinyStories train split, ~2M rows,
   fits a BPE tokenizer on it — takes a few minutes):
   ```powershell
   python scripts/train_tokenizer.py --vocab-size 8192
   ```
   Produces `tokenizer/tokenizer.json`.

3. **Tokenize the dataset into train/val `.bin` files:**
   ```powershell
   python scripts/prepare_data.py
   ```
   Produces `data/train.bin` and `data/val.bin`, and prints a decoded sample
   of the first 60 tokens as a sanity check — it should read as coherent
   story text, not garbage.

## Expected result

- `tokenizer/tokenizer.json` — vocab + merge rules, ~8192 tokens
- `data/train.bin` — TinyStories train split tokenized (expect roughly
  400-500M tokens depending on vocab size, several hundred MB on disk)
- `data/val.bin` — validation split tokenized (much smaller)
- Decoded sanity-check sample reads as real story text

`data/` and `tokenizer/*.bin` are gitignored (regeneratable from scripts);
the tokenizer.json itself is small enough to keep if you want it versioned.

## Next

Tutorial 3: model architecture from scratch (RMSNorm, RoPE, GQA, SwiGLU).
