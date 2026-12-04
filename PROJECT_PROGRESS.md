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
