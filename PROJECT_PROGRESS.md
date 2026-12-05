# Project progress

Journal for the Mini GPT week (Fri 4 Dec to Thu 10 Dec 2026). Design decisions are in [DECISIONS.md](DECISIONS.md).
Only things that actually happened are recorded here.

## Fri 4 Dec 2026 (Day 1)

**Planned:** environment, project structure, tokenizer, dataset pipeline, tests.

**Completed**
- Project venv `.venv`: Python 3.12.9, torch 2.15.0, numpy, pyyaml, matplotlib, pytest. MPS backend available (Apple M2, 8 GB).
- Tiny Shakespeare downloaded via `scripts/download_data.py` (1,115,394 bytes, SHA-256 verified).
- `CharTokenizer`: vocab built from the training split, `<unk>` at id 0, save/load to JSON.
- Data pipeline: contiguous 90/10 split, random `get_batch`, deterministic `TokenWindowDataset`.
- On the real data: vocab 66, train 1,003,854 tokens, val 111,540 tokens, 0 `<unk>` in val.

**Tests:** `python -m pytest -q` gave 16 passed.

**Problems:** one tokenizer test used `!` as a "known" character, but `!` was not in the fixture text, so it also became
`<unk>`. The code was correct; the test input was fixed.

**Next:** token and positional embeddings, then single-head scaled dot-product attention with a causal mask.

### Milestone 2 (started early, Fri 4 Dec 01:45): embeddings and single-head attention

Brought forward from Saturday at the user's request.

**Completed**
- `src/model/embeddings.py`: `TokenEmbedding`, `LearnedPositionalEmbedding`, `SinusoidalPositionalEncoding`,
  `GPTEmbedding` (token + position + dropout, selectable `learned` / `sinusoidal`).
- `src/model/attention.py`: `causal_mask`, hand-written `scaled_dot_product_attention`, `SelfAttentionHead`
  (Q/K/V projections, scores / sqrt(d), mask with -inf, softmax, weighted sum of V).

**Tests:** `python -m pytest -q` gave 34 passed (0 skipped), including:
- causal leak test: scrambling tokens after position t leaves outputs at positions <= t unchanged, for every t;
- attention rows sum to 1 and the upper triangle is exactly 0;
- the head matches both a manual formula and `torch.nn.functional.scaled_dot_product_attention` (oracle only);
- the variance check behind sqrt(d) scaling: raw q·k variance ≈ d, scaled ≈ 1;
- the same results on MPS and CPU.

**Commit:** committed at the 06:44 IST cron tick (34 tests passing).

### Cron tick, Fri 4 Dec 02:44
- Next pending task (multi-head attention) is Sunday's scope, more than one day ahead, so it was not started.
- Started `docs/architecture.md` for the stages built so far (tokenizer, data, embeddings, single head). Shapes and
  parameter counts were measured by running the code: embeddings 82,432 params, one head 49,152 params.
- Tests: 34 passed. No commit (window opens 05:42 IST).

### Cron tick, Fri 4 Dec 08:44
- Friday scope (and Saturday's, brought forward) is done; the next task (multi-head attention) is Sunday's, so it was not started.
- Added `README.md` covering only what exists: overview, implemented components, setup, tests, roadmap. It states
  explicitly that there are no training results yet.
- Tests: 34 passed. The 10:44 tick skipped the commit (3h59m50s since the last one); committed at 12:15 IST.

### Fri 4 Dec 12:16 (user said "continue")
- Committed the README as `d3f9165` (12:16 IST): today's third commit.
- Multi-head attention brought forward from Sunday at the user's request:
  `MultiHeadSelfAttention` in `src/model/attention.py` (fused QKV, split heads, batched attention, concat, `W_o`).
- At the default config on MPS: output `(32, 256, 256)`, attention `(32, 4, 256, 256)`, 262,400 parameters.
- Tests: 44 passed. Key new test: fused multi-head == 4 independent heads concatenated + `W_o`.
- Docs: architecture.md section 5, README components/roadmap, DECISIONS D-008, D-009.
- Commit: held for the Friday cap; committed Sat 5 Dec 00:44 IST as Saturday's first commit.

### End of day report: Fri 4 Dec

| status | items |
|---|---|
| **Completed** | env + data (`dc1355e`); tokenizer + data pipeline (`dc1355e`); embeddings + single-head attention (`4c93ee5`); README (`d3f9165`); multi-head attention (built and tested, not yet committed) |
| **In progress** | `docs/architecture.md` (sections 1–5 of the planned 9) |
| **Blocked** | none |
| **Not started** | Transformer block, GPT model, trainer, generation, experiments, plots, LinkedIn caption, Canva carousel |

- Commits today: `dc1355e` 01:42, `4c93ee5` 06:44, `d3f9165` 12:16 (daily cap of 3 reached).
- Tests: 44 passed at the last run (20:44).
- Problems: one wrong tokenizer test input (fixed); the 10:44 tick fired 10 s before the 4 h window (commit deferred).
- Schedule: about 2 days ahead (Sunday's multi-head work done). Open question to the user: pull the Transformer block
  forward, or use the slack for extra tests and attention visualisations.
- Next: commit multi-head attention as Saturday's first commit (after 00:00).

## Sat 5 Dec 2026 (Day 2)

**Planned (original schedule):** embeddings and attention. This was already done on Friday, so Saturday is slack time
until the user decides whether to pull the Transformer block forward.

- 00:44: committed multi-head attention (44 tests passing).
- 02:44: added `src/utils/visualize.py::plot_attention`, a heatmap of attention weights (one panel per head, a shared
  0–1 single-hue blue scale, masked future cells left blank), plus 7 tests in `tests/test_visualize.py`. The output
  was rendered and inspected on an untrained model (not saved to the repo, since it shows only the mask, not
  learning). Tests: 51 passed. Committed at the 06:44 tick (04:44 tick was 10 s short of 4 h).
