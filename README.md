# Mini GPT from Scratch

A small decoder-only GPT, written in PyTorch to understand how Transformers work inside. The attention, Transformer
block and model are implemented by hand. PyTorch provides tensors, autograd, `nn.Linear`/`nn.Embedding` and the optimizer.

> **Status:** all components are built and tested, and two model sizes have been trained. The default model
> (3.24M parameters) reaches a validation loss of 1.458 nats per character. Every number in this repository comes from
> running its code. Full write-up: [`docs/results.md`](docs/results.md).

## What it is

A character-level language model trained on [Tiny Shakespeare](data/README.md). Given a prompt, it predicts the next
character, appends it, and repeats. It is an educational model of a few million parameters, built to show how every
piece works; it is not meant to be useful as a language model.

## Architecture (default config)

```
text ─▶ char tokenizer ─▶ token emb + position emb ─▶ 4 × [LN → causal multi-head attn → + ─▶ LN → MLP → +]
     ─▶ final LN ─▶ linear head ─▶ logits over 66 characters ─▶ sample next char ─▶ repeat
```

| hyperparameter | value |
|---|---|
| context length `block_size` | 256 characters |
| embedding size `n_embd` | 256 |
| heads `n_head` | 4 (head size 64) |
| layers `n_layer` | 4 |
| vocabulary | 66 (65 characters + `<unk>`) |

All hyperparameters live in [`config/default.yaml`](config/default.yaml). A stage-by-stage walkthrough with tensor shapes
is in [`docs/architecture.md`](docs/architecture.md), along with the reasoning behind each design choice.

## Implemented components

| component | file | notes |
|---|---|---|
| Character tokenizer | `src/tokenizer/tokenizer.py` | vocab from the training split, `<unk>` for unseen characters, JSON save/load |
| Data pipeline | `src/data/dataset.py` | contiguous 90/10 split, random `(x, y)` batches where `y` is `x` shifted by one |
| Embeddings | `src/model/embeddings.py` | token table + learned (default) or sinusoidal positions |
| Causal self-attention head | `src/model/attention.py` | `softmax(QKᵀ/√d + mask) V`, written out by hand |
| Multi-head self-attention | `src/model/attention.py` | 4 heads in parallel via one fused QKV projection, concatenation, output projection |
| Transformer block | `src/model/block.py` | pre-norm: `x + Attn(LN(x))`, then `x + MLP(LN(x))`; MLP is Linear(C,4C) → GELU → Linear(4C,C) |
| GPT model | `src/model/gpt.py` | N blocks, final LayerNorm, LM head tied to the token embedding |
| Training and generation | `src/training/`, `src/generation/` | AdamW, cosine schedule, checkpoints; temperature and top-k sampling |

## Train and generate

```bash
python scripts/train.py                              # default model
python scripts/train.py --config config/small.yaml   # small model
python scripts/generate.py --ckpt checkpoints/default/best.pt --prompt "ROMEO:"
python scripts/plot_attention.py --ckpt checkpoints/default/best.pt
```

Run these after the setup steps below.

## Results

| model | parameters | best validation loss | training time (M2, MPS) |
|---|---|---|---|
| small | 438,016 | 1.733 | 172 s |
| default | 3,241,984 | 1.458 | about 650 s |

One seed each. ![loss curves](experiments/loss_comparison.png)

## Setup

Tested with Python 3.12.9 on macOS (Apple M2, MPS backend).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py      # fetches Tiny Shakespeare and verifies its SHA-256
```

## Tests

```bash
python -m pytest -q
```

The suite currently has 86 tests. Some worth reading:

- `tests/test_attention.py::test_changing_future_tokens_does_not_change_past_outputs`: scrambles every token after
  position *t* and checks the outputs at positions ≤ *t* do not change. This is the causal-mask guarantee.
- `tests/test_attention.py::test_matches_manual_formula_and_pytorch_reference`: the hand-written head agrees with
  PyTorch's built-in attention, which is used only as a test oracle.
- `tests/test_dataset.py::test_train_and_val_windows_do_not_overlap`: no validation token can appear in a training batch.

## Roadmap

- [x] Tokenizer and data pipeline
- [x] Token and positional embeddings
- [x] Single-head causal self-attention
- [x] Multi-head attention
- [x] Transformer block (pre-norm, MLP, residuals)
- [x] GPT model
- [x] Training loop, checkpoints (`scripts/train.py`)
- [x] Autoregressive generation (temperature, top-k)
- [x] Experiments: loss curves, two model sizes, samples before and after training, attention heatmaps

## Acknowledgements

The dataset was collected by Andrej Karpathy for char-rnn. The architecture follows GPT-2 (Radford et al., 2019) and
*Attention Is All You Need* (Vaswani et al., 2017).
