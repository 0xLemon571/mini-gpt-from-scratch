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
