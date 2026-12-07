# Results

Everything here comes from runs of this repository's code on an Apple M2 (MPS). Full settings and loss tables are in
[`../experiments/experiment_results.md`](../experiments/experiment_results.md). One seed per model.

## Model size comparison

| | small | default |
|---|---|---|
| layers / heads / n_embd | 2 / 4 / 128 | 4 / 4 / 256 |
| parameters | 438,016 | 3,241,984 |
| best validation loss (nats per character) | 1.733 | 1.458 |
| training time, 3000 steps | 172 s | about 650 s |

(The default run's recorded wall-clock was 1,649 s, which includes an unexplained pause of about 1,000 s.)

![loss curves](../experiments/loss_comparison.png)

## Before and after training

The untrained model produces random symbols. After training the default model writes speaker names, line breaks and
mostly real words, but the sentences do not make sense. See [`samples_default.md`](../experiments/samples_default.md).

## What the attention heads learned

Reproduce with `python scripts/plot_attention.py --ckpt checkpoints/default/best.pt`. The numbers are the mean
attention weight on the character *k* positions back, over 20 validation windows of 256 characters.

**Layer 1: the heads split up the recent past.**

| head | k=1 | k=2 | k=3 |
|---|---|---|---|
| 0 | 0.032 | 0.301 | 0.435 |
| 1 | 0.074 | **0.853** | 0.018 |
| 2 | **0.954** | 0.000 | 0.000 |
| 3 | 0.540 | 0.223 | 0.013 |

Head 2 is almost purely a "previous character" head, head 1 looks two characters back, and head 0 mostly two to three
back. Nothing in the code asks for this; it came out of training. Together they give the next layer something like a
short n-gram of the recent characters (that last sentence is my interpretation, not something measured).

![layer 1 attention](../experiments/attention_layer1.png)

**Layer 4** has no head that follows a fixed offset like this (all weights for k = 1 to 3 are far below the layer 1
peaks). The heatmaps show vertical bands: many positions attending to the same few earlier characters.

![layer 4 attention](../experiments/attention_layer4.png)

## Limits

- Character-level model with 256 characters of context; it learns the look of the text, not meaning.
- Validation loss of the default model stopped improving around step 2750 while training loss kept falling.
- No repeated seeds, no hyperparameter search, and depth and width were changed together in the comparison.
