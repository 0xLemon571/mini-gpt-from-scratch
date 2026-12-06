# Architecture

> **Status:** in progress. This document covers only the stages implemented so far (tokenizer, data pipeline,
> embeddings, single-head and multi-head attention). The Transformer block, the full model, training and generation
> will be added as they are built. Shapes below use the default config (`config/default.yaml`) and were
> checked by running the code.

Notation: `B` batch size, `T` sequence length (≤ `block_size`), `C` embedding size `n_embd`, `V` vocabulary size,
`d` head size.

```
"ROMEO:"  ──tokenizer──▶  ids (B, T)  ──token table──▶ (B, T, C) ─┐
                                                                  (+)──▶ dropout ──▶ x (B, T, C)
          positions 0..T-1 ──position table──▶ (T, C) ───────────┘
                                                                          │
                                                          causal self-attention head
                                                                          ▼
                                                                  (B, T, d)
```

## 1. Tokenizer: `src/tokenizer/tokenizer.py`

Character-level. The vocabulary is `<unk>` (id 0) plus the sorted set of characters in the training split.

| | value |
|---|---|
| distinct characters in Tiny Shakespeare | 65 |
| vocabulary size `V` | 66 (65 + `<unk>`) |
| unknown characters in the validation split | 0 |

`encode` maps any unseen character to `<unk>`, and `decode` renders `<unk>` as `U+FFFD`. Why character-level rather
than BPE: with only 65 symbols the embedding table is tiny, there is nothing to train, and the tokenizer can be tested
exhaustively. The cost is longer sequences: 256 tokens cover only 256 characters of text.

## 2. Data pipeline: `src/data/dataset.py`

```
text (1,115,394 chars) ──split 90/10 (contiguous)──▶ train 1,003,854 | val 111,540 tokens
get_batch: random start s  →  window ids[s : s+T+1]  →  x = window[:-1], y = window[1:]
```

| tensor | shape | dtype |
|---|---|---|
| `x` (inputs) | `(B, T)` = `(32, 256)` | int64 |
| `y` (targets) | `(B, T)` | int64 |

`y[b, t]` is the token that follows `x[b, : t+1]`, so one window gives `T` next-token prediction examples. A real
batch, decoded:

```
x: 'k mans the wall!\n\nWARWICK:\nO u'
y: ' mans the wall!\n\nWARWICK:\nO un'
```

Windows are drawn only from inside one split, so no validation character ever appears in a training batch (tested in
`tests/test_dataset.py::test_train_and_val_windows_do_not_overlap`).

## 3. Embeddings: `src/model/embeddings.py`

| step | operation | shape |
|---|---|---|
| token embedding | row lookup in a `(V, C)` table | `(B, T)` → `(B, T, C)` |
| positional embedding | rows `0..T-1` of a `(block_size, C)` table | `(T, C)` |
| sum | broadcast over batch | `(B, T, C)` |
| dropout | p = 0.1 during training | `(B, T, C)` |

Parameters with the default config: `66·256 + 256·256 = 82,432` (token table + learned position table).

**Why positions at all?** Attention is a weighted average over a set of vectors. Shuffling the input shuffles the
output the same way, so without position vectors the model cannot tell "to be or not" from "not or be to".

**Learned vs sinusoidal.** Both are implemented (`model.positional` in code):

| | learned (default) | sinusoidal |
|---|---|---|
| parameters | `block_size × C` | 0 (fixed buffer) |
| beyond `block_size` | impossible | defined, though not necessarily useful |
| used by | GPT-2 | original Transformer (Vaswani et al., 2017) |

The context length is fixed at 256 here, so the sinusoidal advantage (handling longer sequences) never comes into
play, and learned embeddings are the simpler choice.

## 4. Causal self-attention, one head: `src/model/attention.py`

| step | formula | shape |
|---|---|---|
| projections | `Q = xW_q, K = xW_k, V = xW_v` | each `(B, T, d)`, `d = 64` |
| scores | `S = QKᵀ / √d` | `(B, T, T)` |
| causal mask | `S[i, j] = −∞` for `j > i` | `(B, T, T)` |
| weights | `A = softmax(S)` over the last dim | `(B, T, T)`, each row sums to 1 |
| output | `A V` | `(B, T, d)` |

Parameters per head: `3 · C · d = 3 · 256 · 64 = 49,152` (no biases; D-007).

**Why √d?** If the entries of `q` and `k` are independent with unit variance, `q·k` has variance `d`. Large scores make
softmax nearly one-hot, and its gradient vanishes. Dividing by `√d` brings the variance back to about 1 (measured in
`tests/test_attention.py::test_scaling_keeps_score_variance_near_one`).

**Why `−∞` before the softmax?** `exp(−∞) = 0`, so future positions get exactly zero weight and the remaining weights
still sum to 1. Zeroing *after* the softmax would leave rows that no longer sum to 1.

**Proof of causality.** `test_changing_future_tokens_does_not_change_past_outputs` replaces every input after position
`t` with large random values and checks the outputs at positions `0..t` are unchanged, for every `t`.

## 5. Multi-head causal self-attention: `src/model/attention.py`

`h = 4` heads of size `d = C / h = 64` run in parallel. No Python loop is needed: one fused projection produces Q, K and
V for every head, and a reshape turns the head index into a batch dimension.

| step | operation | shape |
|---|---|---|
| fused projection | `x W_qkv` | `(B, T, C)` → `(B, T, 3C)` |
| split | Q, K, V | 3 × `(B, T, C)` |
| split heads | `view(B, T, h, d).transpose(1, 2)` | 3 × `(B, h, T, d)` |
| attention (per head, batched) | `softmax(QKᵀ/√d + mask) V` | scores `(B, h, T, T)`, out `(B, h, T, d)` |
| concatenate heads | `transpose(1, 2).view(B, T, C)` | `(B, T, C)` |
| output projection + dropout | `W_o`, bias included | `(B, T, C)` |

Measured at the default config on MPS: input `(32, 256, 256)`, output `(32, 256, 256)`, attention weights
`(32, 4, 256, 256)`, and **262,400 parameters** (`3C² + C² + C`).

**Why several heads instead of one wide head?** One softmax per position gives one distribution over the past. With 4
heads, a position can attend in 4 different ways at once (for example, one head to the previous character and one to
the start of the current word), at the same cost as a single 256-wide head.

**Why `W_o`?** After concatenation, each block of 64 features comes from exactly one head. `W_o` mixes them, so later
layers see combinations of what different heads found.

**Correctness checks** (`tests/test_multihead_attention.py`):
- The fused layer equals 4 independent `SelfAttentionHead`s built from the matching weight rows, concatenated and
  passed through `W_o`. This proves the reshape is exactly concatenation.
- It agrees with `torch.nn.MultiheadAttention` given the same weights (a test oracle only).
- The future-token leak test passes for every position, and every head's attention rows sum to 1.
- `n_embd` not divisible by `n_head` raises an error.

## 6. Transformer block (`src/model/block.py`)

```
x ─▶ LN1 ─▶ multi-head attention ─▶ + ─▶ LN2 ─▶ MLP ─▶ + ─▶ out        (B, T, C) → (B, T, C)
└──────────────────────────────────┘  └─────────────────┘   (residual additions)
```

Attention lets positions exchange information; the MLP (`Linear(C, 4C) → GELU → Linear(4C, C)`) then processes each
position on its own. **Pre-norm** (LayerNorm before each sub-layer, as in GPT-2) leaves the residual stream
un-normalised, so gradients pass straight through the additions, which is what lets a stack of blocks train stably.

Measured at the default config (C = 256): MLP **525,568** parameters, two LayerNorms **1,024**, attention 262,400, so
one block has **789,760**.

**Correctness checks** (`tests/test_block.py`): output equals the hand-written `x + attn(ln1(x))` then `+ mlp(ln2(x))`;
with both output projections zeroed the block is the identity; the future-token leak test passes; every parameter
receives a gradient; parameter counts match the formula; dropout is active only in train mode; CPU and MPS agree.

## 7. The GPT model (`src/model/gpt.py`)

```
idx (B, T) ─▶ embeddings ─▶ N × block ─▶ final LN ─▶ lm_head (C → vocab) ─▶ logits (B, T, vocab)
```

With targets, the loss is cross-entropy averaged over all `B·T` positions. Choices:
- **Weight tying:** `lm_head.weight` is the token-embedding table, saving `vocab × C` parameters (16,896 at the default
  config) and putting input and output characters in one shared space.
- **Init:** normal(0, 0.02) for linear and embedding weights, zero biases, and the two residual-branch output
  projections in each block scaled by `1/√(2·n_layer)` (GPT-2) so the residual stream's variance does not grow with depth.
- Sequences longer than `block_size` raise an error.

Measured at the default config (vocab 66, 4 layers): **3,241,984 parameters** = 82,432 (embeddings) + 4 × 789,760
(blocks) + 512 (final LN); the head adds none because it is tied.

**Correctness checks** (`tests/test_gpt.py`): logits shape; initial loss within 0.3 of ln(vocab); tying shares storage;
parameter count matches the formula; no future leak end to end; the model can overfit a single batch (loss falls below
half its start); the sinusoidal variant runs.

## 8. Training (`src/training/trainer.py`)

Each step: sample a random batch, forward, cross-entropy, backward, clip the gradient norm to 1.0, AdamW step.
- **LR schedule:** linear warmup for `warmup_steps`, then cosine decay from `learning_rate` to `min_lr` at `max_steps`.
- **Weight decay** applies to weight matrices only; biases and LayerNorm parameters are excluded.
- **Evaluation** every `eval_interval` steps averages `eval_iters` batches per split, using the same fixed random batches
  each time so successive points on the curve are comparable. `best.pt` keeps the lowest validation loss, `last.pt` the
  latest, and `history.json` the loss curve.

## 9. Generation (`src/generation/generate.py`)

Feed the last `block_size` tokens, take the final position's logits, divide by temperature, keep the top-k logits
(others set to -inf), softmax, sample, append, repeat. Temperature below 1 sharpens the distribution, above 1 flattens
it, and 0 is greedy. Top-k cuts the long tail of unlikely characters.

**Tests:** `tests/test_generation.py` (top-k membership, `top_k=1` equals greedy, temperature effect, seeded
determinism) and `tests/test_smoke.py`, which runs the whole pipeline on a tiny corpus: tokenizer, data, model, training,
checkpoint reload, generation, decode.
