# Building an LLM From Scratch on a 4GB GPU: Setup, Data, Architecture & Training (Part 1 of 2)

*A hands-on log of building a decoder-only transformer from raw tensor ops, training it on a laptop GPU, and the reality checks that shaped every decision along the way. This is Part 1 of 2 — covering setup, the data pipeline, model architecture, and the training loop. Part 2 covers inference: KV caching, batching, and paged attention.*

---

## Why build an LLM from scratch?

Most of us use LLMs through an API or a `transformers` import and never see what's underneath. I wanted to actually build one — not to compete with today's frontier models, but to understand the machinery well enough to eventually implement the systems-level stuff that makes LLM *serving* fast: KV caches, paged attention, custom CUDA kernels. You can't productively optimize what you don't understand, so step one was: build a real, working transformer from tensor ops, by hand.

The catch: my only GPU is a laptop **NVIDIA RTX 2050 with 4GB of VRAM**.

## Reality check #1: 1 billion parameters does not fit in 4GB

My original plan was a 1-billion-parameter model. Some quick math ruled that out immediately.

Training needs memory for four things: weights, gradients, optimizer state, and activations. Even with mixed precision and 8-bit Adam (the most memory-frugal realistic setup), a practical lower-bound estimate is roughly **10–12 bytes per parameter** just for weights + gradients + optimizer state — the exact number varies with the optimizer implementation and framework, but this is a reasonable estimate for reasoning about whether something fits:

| Component | Precision | Bytes/param |
|---|---|---|
| Weights | bf16 | 2 |
| Gradients | bf16 | 2 |
| Optimizer state (8-bit Adam) | int8 × 2 | ~2–4 |
| Master weight copy | fp32 | 4 |

For 1B parameters, that's **10–12GB minimum** — before a single activation tensor or batch is loaded. My 4GB card wasn't in range, and no trick (gradient checkpointing, tiny batches) closes a gap that size.

The fix: scale down to a **10–125M parameter model** instead. The upside is that this costs nothing on the actual goal. Paged attention, KV cache strategies, and custom CUDA kernels are *inference-serving* techniques — they operate on how attention and cache memory are laid out, not on model size. The core techniques and code patterns built at small scale transfer directly to a bigger model later — the exact performance characteristics (kernel tuning, memory layout, multi-GPU concerns) would need revisiting at real production scale, but the architecture and implementation approach itself wouldn't — and iteration is a lot faster in the meantime.

Worth flagging: the 10–12 bytes/param analysis above assumes the aggressive memory-savings recipe (bf16-stored weights, 8-bit Adam) — the *best case* needed to even discuss fitting 1B params in 4GB. The 21M model actually trained later didn't need any of that: plain fp32 weights, plain fp32 AdamW, autocast only for forward-pass compute. That's roughly 16 bytes/param — at 21.1M params, about **338 MB**, comfortably inside the 4GB budget without the tricks the 1B case would have required.

## Step 1: Setup

Environment first. Python venv via the `py` launcher (had to specifically target Python 3.12 — my system default, 3.14, had no PyTorch wheels available yet as of when I started this; that gap closes over time, so take it as a snapshot rather than a permanent limitation), PyTorch built for CUDA 12.1 (compatible with the RTX 2050's driver — my installed driver only supports up to CUDA 12.3, so newer `cu124`+ wheels wouldn't work on this laptop).

```powershell
py -3.12 -m venv .venv
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verification:

```
torch: 2.5.1+cu121
CUDA available: True
Device: NVIDIA GeForce RTX 2050
```

4GB confirmed. Time to build something that fits.

## Step 2: Tokenizer & Data Pipeline

**Dataset: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)** — a synthetic dataset of short children's stories, generated specifically so that *small* models (a few million to tens of millions of parameters) can produce coherent text. This mattered a lot given the 10–125M parameter budget: training a tiny model on general web text (Wikipedia, OpenWebText) usually just produces incoherent output, and I'd have no way to tell whether a bug later was an architecture bug or a "model too small for this data" issue. TinyStories greatly reduces that confound.

### Loading the dataset

Loading it is a single line via Hugging Face's `datasets` library:

```python
from datasets import load_dataset
dataset = load_dataset("roneneldan/TinyStories", split="train")
```

The first call downloads and caches the dataset locally (a few hundred MB); every call after that reads from the cache. What comes back behaves like a list of dictionaries — `dataset[0]` is one story, `dataset[0]["text"]` is its raw text.

### What the raw data actually looks like

Here's an unedited example, `dataset[0]["text"]`:

> Once upon a time, there was a little car named Beep. Beep loved to go fast and play in the sun. Beep was a healthy car because he always had good fuel. Good fuel made Beep happy and strong.
>
> One day, Beep was driving in the park when he saw a big tree. The tree had many leaves that were falling. Beep liked how the leaves fall and wanted to play with them. Beep drove under the tree and watched the leaves fall on him. He laughed and beeped his horn.
>
> Beep played with the falling leaves all day. When it was time to go home, Beep knew he needed more fuel. He went to the fuel place and got more healthy fuel. Now, Beep was ready to go fast and play again the next day. And Beep lived happily ever after.

Short, simple sentences, a small recurring cast, no vocabulary or grammar beyond what a small model has a real chance of learning — this is exactly why TinyStories works for a project sized like this one.

**Tokenizer: a custom byte-level BPE tokenizer, trained from scratch, vocab size 8,192** — not GPT-2's 50,257-token vocabulary. This is a deliberate memory tradeoff, and it's worth walking through because it directly shapes the architecture decisions in the next section:

Vocabulary size drives *two* separate memory costs:

1. **The embedding table** — `vocab_size × hidden_dim` parameters, scales linearly with vocab size.
2. **The output logits tensor** — shape `[batch, seq_len, vocab_size]` on every forward pass, kept around for the backward pass. This one's easy to forget, and it's often *bigger* than the first.

At `batch=32, seq_len=256`, in bf16:

| Vocab size | Embedding params | Logits tensor (fwd) | Approx. memory if logits are retained for backward |
|---|---|---|---|
| 50,257 (GPT-2) | 25.7M | ~823 MB | ~1.6 GB |
| 8,192 (ours) | 4.2M | ~134 MB | ~270 MB |

(Back-of-envelope: roughly 2× the forward tensor for the gradient buffer, not a profiled number.)

On a 4GB card, that's the difference between comfortable headroom and the model not fitting at all — and TinyStories' vocabulary is simple enough (children's-book English) that a small vocab is a reasonable tradeoff for this dataset, without needing to run a separate vocab-size ablation to justify it.

### How the tokenizer actually splits text

Feeding the trained tokenizer the sentence *"Once upon a time, there was a little girl named Lily."* produces these tokens:

```
['Once', 'Ġupon', 'Ġa', 'Ġtime', ',', 'Ġthere', 'Ġwas', 'Ġa', 'Ġlittle', 'Ġgirl', 'Ġnamed', 'ĠLily', '.']
[431,     447,     259,   396,     12,  399,      282,    259,   397,      446,     500,      364,     14]
```

A few things worth pointing out:

- **In this example, almost every word became exactly one token.** With an 8,192-token vocabulary trained specifically on TinyStories' simple, repetitive vocabulary, common words like "little," "girl," and "named" each earned their own dedicated token during BPE training — no further splitting needed. This is the payoff of training a tokenizer on your own data instead of reusing a general-purpose one: on text this simple, a modest vocabulary already covers nearly everything.
- **That `Ġ` isn't a typo.** Byte-level BPE encodes the space *before* a word as part of that word's token, using `Ġ` as a visible stand-in for the space character. That's why "upon" appears as `Ġupon` (there was a space before it) while the very first token, `Once`, has no `Ġ` (nothing precedes it). Punctuation like `,` and `.` gets its own token with no `Ġ`, since it directly follows the previous character with no space.
- **Each token maps to an integer id** (`431`, `447`, `259`, …) — that integer, not the text, is what actually gets fed into the model's embedding table.

Each story is tokenized this way and separated from the next by a special `<|endoftext|>` token, so the model can learn document boundaries. The whole corpus — every story's token ids, one after another — is then written to disk as raw `uint16` binary, not JSON and not a Python list, so the training loop can memory-map it directly instead of loading everything into RAM.

## Step 3: Model Architecture From Scratch

This is the core of the project — a decoder-only transformer, hand-written from raw tensor operations, using the modern small-LLM recipe (RoPE, RMSNorm, GQA, SwiGLU) rather than the original Transformer/GPT-2-era recipe (absolute positional encodings, LayerNorm, full multi-head attention, a plain GELU MLP). Every choice below earns its place for a specific reason — nothing here is decoration.

> *[DIAGRAM: overall model architecture — see `architecture/model_overview.mmd`]*

### The shape of one layer: stabilize, mix, stabilize, think

Before getting into individual components, it helps to see the rhythm every one of the 6 stacked layers repeats: **normalize the numbers → mix information across tokens (attention) → normalize again → transform each token's information on its own (the MLP)**. Two of these steps (the normalizations) exist purely to keep training numerically stable; the other two are where the model actually does its work — one gathering context from other words, one thinking that context through. Keeping this map in mind makes each component below easier to place.

One structural detail underlies all of this and is worth naming explicitly: attention and the MLP don't *replace* a token's representation, they **add** to it. Each layer keeps a running "residual stream" — the token's representation as it exists so far — and attention's output gets added back onto it, then (after another normalization) the MLP's output gets added back onto that. Nothing in a layer ever overwrites what came before; every layer only ever contributes a small update on top of an unbroken running total. This is a major reason deep stacks of layers (6 here, 96 in a much larger model) stay practical to optimize — without this repeated add-back pattern, signal and gradients struggle to survive the trip through many stacked layers. The overview diagram shows this explicitly as the `+` nodes after both attention and the MLP.

### RMSNorm — keeping the numbers well-behaved

As a token's representation passes through 6 stacked layers, small effects compound layer after layer — values can drift toward extremes, growing too large or shrinking toward zero, especially under the limited precision of bf16. Either extreme destabilizes training.

RMSNorm's purpose is to prevent that: before every attention step and every MLP step, it rescales each token's numbers by their root-mean-square magnitude, bringing every token back to a consistent, predictable scale regardless of how large or small it drifted in the previous layer. It doesn't add intelligence or new information — it's plumbing, the equivalent of resetting a volume knob to a standard level before every stage of a signal chain, so each layer always receives input at a scale it was trained to expect. RMSNorm does this more cheaply than the older LayerNorm (no mean-centering, no bias term) for essentially the same stabilizing effect, which is why it's the standard choice in current small and large models alike.

### RoPE — position as a rotation, not an address

A transformer needs to know where each token sits in the sequence — without that, "the cat sat on the mat" and "the mat sat on the cat" would look identical to attention. Earlier approaches represented position explicitly and added it to the token's embedding once: the original 2017 Transformer used fixed sinusoidal encodings, and GPT-2 later used learned positional embeddings instead — different mechanisms, but both amount to assigning each seat in a room a fixed address.

RoPE does something different: it rotates each token's query and key vectors by an angle that grows with position — a little more rotation for each step further into the sequence. When two tokens' vectors are later compared inside attention, what naturally falls out of that comparison is the *difference* in their rotation — in other words, how far apart they are — not their absolute position in the sequence. That relative-distance property turns out to matter beyond training too — though it's worth being precise about why. KV caching (Part 2's subject) works regardless of how position is encoded: a token's key and value, once computed, simply never need to be recomputed later, whatever positional scheme produced them. What RoPE specifically adds on top of that is convenience: because position is baked in as a rotation rather than an absolute address, a newly generated token only ever needs its own small rotation applied — nothing about the rotations already baked into earlier tokens' cached keys needs to be touched or redone. That makes RoPE a natural fit for the incremental, one-token-at-a-time decoding path explored in Part 2, even though it isn't the mechanism that makes caching possible in the first place.

### Grouped-Query Attention — many questions, few shared answer-keys

Attention works by giving every token three roles, computed from the same input via three separate learned transformations: a **query** (what this token is looking for), a **key** (how other tokens can find and match against this one), and a **value** (the actual content this token offers if it's a good match) — the same relationship a library search has between your search terms, a book's index tags, and the book's actual content.

The model splits this search into 8 parallel **heads**. Every head sees a token's *entire* representation, but each head learns to compress it down into its own compact 64-number summary, specialized to notice a different kind of relationship — one head might learn to track the word immediately before it, another might track a sentence's subject, another might track broader topic continuity. Running 8 of these specialized searches in parallel, then recombining their findings, produces a far richer picture than a single generic search ever could.

Here's the tradeoff **Grouped-Query Attention (GQA)** makes: while all 8 heads keep asking their own independent questions, they don't each get their own independent key/value pair. Instead, the 8 query heads are split into 2 groups of 4, and each group shares one key/value pair — like 8 researchers each pursuing their own angle, but pulling from only 2 shared reference catalogs instead of maintaining 8 separate ones. This matters enormously for what comes later in this project: during text generation, it's the key/value data — not the queries — that has to be stored and carried forward from one token to the next. Cutting that from 8 sets down to 2 is a direct 4× reduction in how much has to be remembered per token. Published GQA research reports this trades off against only a modest quality cost relative to full multi-head attention — though the actual size of that cost depends on model scale and training setup, and this project didn't run its own head-to-head ablation to confirm it directly. Building this in from the start means the caching and memory-management work covered in Part 2 operates on a realistically-sized cache, not an inflated toy one.

> *[DIAGRAM: attention internals — GQA + RoPE — see `architecture/attention.mmd`]*

One more deliberate choice here: attention is computed from raw matrix multiplications, step by step, rather than calling PyTorch's fused, black-box attention function. It's slower — but it's the exact computation a future custom CUDA kernel in this series needs to reimplement by hand, so it has to be fully visible in Python first, not hidden behind a single optimized call.

### SwiGLU — the "thinking" step for each token, alone

Attention's job is mixing information *across* tokens. But the model also needs a step where each token, independently, transforms what it just gathered into something new — that's the MLP's job, applying a nonlinear transformation to each token's representation after attention has mixed in context from the rest of the sequence.

SwiGLU builds this transformation out of three parts, each with a distinct purpose:

- One projection **expands** the token's compact representation into a much larger space — more room to represent many candidate features and patterns than the tight residual stream normally allows. Think of it as a brainstorming step: generate a large pool of raw candidate ideas.
- A second, separate projection produces a **gate** — a learned, per-feature signal, smoothed by the SiLU activation function into a soft dimmer rather than a hard on/off switch, that decides, dynamically and differently for every token, how much of each candidate idea from the first projection should actually be kept versus suppressed. This is what makes the transformation *selective* rather than applying one fixed nonlinearity uniformly to every input.
- A third projection **compresses** the filtered result back down to the token's normal working size, so it can be added back into the ongoing representation and passed to the next layer.

The gate and the expansion are kept as two independently-learned projections on purpose — one learns *what the candidate ideas are*, the other learns *how much to trust each one right now*, and conflating those into a single signal would prevent the model from controlling them separately. This gated design produces measurably better quality than a plain, ungated MLP at a comparable parameter budget, which is why it's the standard choice in current models like LLaMA and Mistral.

One number worth explaining: the expanded size is 1,408, not the rounder 2,048 a plain MLP might use. A plain (ungated) MLP typically expands to 4× the hidden dimension using 2 weight matrices. SwiGLU uses 3 matrices instead of 2 (gate, expand, compress) — so to keep the total parameter budget comparable, the expansion size shrinks to roughly 8/3× the hidden dimension instead of 4×, then gets rounded up to a clean multiple (128, in this implementation) for efficiency: `8/3 × 512 ≈ 1365`, rounded up to **1,408**.

> *[DIAGRAM: SwiGLU MLP internals — see `architecture/mlp.mmd`]*

### Weight tying

The input embedding table and the final output projection share the same underlying matrix — literally the same tensor, not a separate copy. Since both are `vocab_size × hidden_dim`-shaped and conceptually inverse operations (turning a token into a vector, and turning a vector back into token probabilities — the output projection applies it as `x @ Wᵀ`), reusing one matrix for both saves an entire second copy of it, which matters when vocabulary size is already a meaningful slice of the total parameter budget.

### Model configuration

| Setting | Value |
|---|---|
| Vocabulary size | 8,192 (from the custom tokenizer) |
| Transformer layers | 6 |
| Query heads | 8 |
| Key/value heads | 2 (4× GQA ratio) |
| Hidden dimension | 512 |
| Max sequence length | 256 |
| MLP intermediate size | 1,408 |

### Parameter count

Per layer, the attention block and the SwiGLU MLP are the two big-ticket items — each layer also has two small RMSNorm scale vectors (one before attention, one before the MLP):

| Per-layer component | Parameters |
|---|---|
| Attention (Q/K/V/O projections) | 655,360 |
| SwiGLU MLP (gate/up/down projections) | 2,162,688 |
| 2 RMSNorm scale vectors | 1,024 |
| **Per-layer total** | **2,819,072** |

Scaling up to the full model, with weight tying already accounted for:

| Full-model component | Parameters |
|---|---|
| 6 transformer layers (per-layer total × 6) | 16,914,432 |
| Tied embedding / output head | 4,194,304 |
| Final RMSNorm (before the output head) | 512 |
| **Total** | **21,109,248 (~21.1M)** |

**~21.1M parameters total** — squarely inside the 10–125M target, in fp32 that's about 84MB of weights, well within the 4GB budget with plenty of headroom left for activations, gradients, and optimizer state.

A hand-written smoke test confirmed the shapes and, importantly, that the causal mask actually prevents a token from seeing the future — the one bug that's easy to introduce silently in hand-rolled attention and that would otherwise only show up much later as "training looks fine but generation is weird."

## Step 4: Training Loop

With a correct model in hand, the training loop:

- **bf16 mixed precision** via `torch.autocast`, not fp16 + `GradScaler`. bf16 has the same exponent range as fp32 (just less mantissa precision), which makes it far less prone to the overflow/underflow problems that motivate loss scaling with fp16 — so a `GradScaler` is generally unnecessary. In this setup, the model's actual parameters stay in fp32 throughout — `torch.autocast` only controls the dtype used by eligible operations during the forward pass, it doesn't change what dtype the weights themselves are stored in, so nothing here is casting the weights down to lower precision. The RTX 2050 is Ampere architecture (a GA107 part, despite the "2050" name suggesting otherwise), with native bf16 tensor core support, so that operation-level casting is fast.
- **Gradient accumulation**: micro-batch 16 × 4 accumulation steps = an effective batch of 64 sequences (16,384 tokens/step), without needing 64 sequences' worth of activations in VRAM simultaneously.
- **Weight decay only on matrices** (`ndim ≥ 2`), not on RMSNorm's scale vector — decaying a norm's scale toward zero fights against what the norm is trying to do.
- **Cosine LR schedule with linear warmup**, gradient clipping at norm 1.0, checkpointing with resume support, and TensorBoard logging.

### Hyperparameters used for the full training run

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW (betas = 0.9, 0.95) |
| Weight decay | 0.1 (matrices only) |
| Max learning rate | 3e-4 |
| Min learning rate | 3e-5 |
| LR schedule | cosine decay with linear warmup |
| Warmup steps | 1,000 |
| Gradient clipping | max norm 1.0 |
| Micro-batch size | 16 sequences |
| Gradient accumulation steps | 4 |
| Effective batch size | 64 sequences |
| Tokens per optimizer step | 16,384 |
| Max steps | 16,000 (~56% of one epoch) |
| Precision | bf16 (`torch.autocast`) |
| Eval interval | every 500 steps |
| Eval iterations | 30 batches (at micro-batch size 16), averaged |

### Results

A quick ~800-step smoke run (a few minutes) validated the whole pipeline end-to-end before committing to a longer run: loss dropped from **9.01** (untrained — matches `ln(8192)`, the expected loss for a random uniform prediction over an 8,192-token vocabulary) down to **2.39** train / **2.41** val.

Training ran for 16,000 steps — at 16,384 tokens/step, that's about **262.1M tokens** sampled. The tokenized training corpus itself is larger: **466,735,384 tokens**, from the dataset's **2,119,719 stories**, so this run covered roughly **56%** of one full pass over the data, not a complete epoch. It took about **5 hours** on the RTX 2050:

```
step 15990 | loss 1.4874 | lr 3.00e-05 | 18013.0s
eval @ step 15999: train 1.5291 | val 1.5531
```

Final loss: **1.53 train / 1.55 val** — close together at this final checkpoint, a reasonable sign against overfitting, though this reflects the endpoint numbers rather than a full inspection of the intermediate TensorBoard curves.

And it actually writes coherent (if simple) stories. Given the prompt *"Hi How are you"*, greedy decoding continues (note the model's stray quotation mark — a real greedy-decoding artifact, not a typo):

> *Hi How are you?"*
>
> *The bird said, "I'm a parrot. I like to talk and sing songs. Do you want to be friends?"*
>
> *Lily said, "Yes, please. You are very nice too."*

For a ~21M-parameter model trained from nothing in about 5 hours on a laptop GPU, that's a real, working result.

---

## What's next

Part 2 covers what actually motivated this whole project: taking this trained model and building the inference-serving internals on top of it — a naive KV cache, why it was slower than no cache at all until batching fixed that, static batching's throughput win, and a block-based paged attention implementation that trades a pure-Python reference's throughput for near-zero memory waste. All the surprises (and there were several) included.
