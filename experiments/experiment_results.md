# Experiment results

All numbers below were produced by `scripts/train.py` on 2026-12-07 (Apple M2, MPS, torch 2.15.0) and read from
`checkpoints/<run>/history.json` (not committed; regenerate with `python scripts/train.py`, adding
`--config config/small.yaml` for run 2).

## Run 1: default config

| setting | value |
|---|---|
| layers / heads / n_embd / block_size | 4 / 4 / 256 / 256 |
| parameters | 3,241,984 |
| batch size, steps | 32, 3000 |
| optimiser | AdamW, lr 1e-3 cosine to 1e-4, 100 warmup steps, weight decay 0.1, grad clip 1.0 |
| dropout | 0.1 |
| seed | 1337 |

| step | train loss | val loss |
|---|---|---|
| 0 | 4.267 | 4.264 |
| 500 | 1.768 | 1.915 |
| 1000 | 1.443 | 1.635 |
| 2000 | 1.242 | 1.496 |
| 2750 | 1.175 | 1.458 (best) |
| 3000 | 1.165 | 1.458 |

- Loss at step 0 is 4.27 against ln(66) = 4.19 for a uniform guess, so the untrained model is about as good as chance.
- Validation loss flattens from about step 2000 while training loss keeps falling: the gap grows from 0.15 at step 500
  to 0.29 at step 3000, so the model has started to fit the training text more than the validation text. Best
  checkpoint is step 2750 (1.4583 against 1.4584 at step 3000, effectively a tie).
- Training time: 604 s up to step 2750 (about 0.22 s per step). The recorded `elapsed_s` at step 3000 is 1,649 s,
  roughly 1,000 s more than the pace implies. I did not investigate the cause (the machine may have slept or
  stalled), so treat 1,649 s as wall-clock including an unexplained pause, and about 650 s as the training compute.
- Each loss is an average over 50 fixed random batches (one seed), a single run: differences of a few thousandths
  are within noise.

Plot: `loss_default.png`. Samples before and after training: `samples_default.md`.

## Run 2: small config (`config/small.yaml`)

Same data, steps, batch size, schedule and seed as run 1. Only the model size differs: 2 layers and n_embd 128
(4 heads of size 32), **438,016 parameters**.

| step | train loss | val loss |
|---|---|---|
| 0 | 4.187 | 4.186 |
| 500 | 2.264 | 2.307 |
| 1000 | 1.902 | 2.025 |
| 2000 | 1.623 | 1.809 |
| 3000 | 1.552 | 1.733 (best) |

Training took 172 s. Validation loss was still falling at the last eval (1.739 at step 2750, 1.733 at 3000), but the
learning rate had reached its floor, so this run does not show where the small model would end up with more steps.

## Comparison

| | small | default |
|---|---|---|
| parameters | 438,016 | 3,241,984 |
| best val loss | 1.733 | 1.458 |
| final train loss | 1.552 | 1.165 |
| val minus train at step 3000 | 0.18 | 0.29 |
| training time | 172 s | about 650 s (see run 1 note) |

The default model has 7.4 times the parameters, takes roughly 3.8 times as long to train, and reaches a validation
loss 0.27 nats lower. Its larger train/validation gap shows it overfits more, but it is still clearly better on
held-out text. This compares two sizes with one seed each; it does not separate the effect of depth from width.

Plot: `loss_comparison.png` (the y-axis starts at 1.0 and stops at 2.6, so the step-0 losses near 4.2 are off the chart).
