# Decisions

| ID | Date | Decision | Why | Alternatives considered |
|---|---|---|---|---|
| D-001 | 2026-12-04 | Dataset: Tiny Shakespeare | Small (1.1 MB), public domain, standard for char-level LMs, so results are comparable | WikiText-2 (larger, BPE-oriented), TinyStories (much larger download) |
| D-002 | 2026-12-04 | Character-level tokenizer with `<unk>` | 65 symbols means a tiny embedding table; nothing to train; trivially testable | Byte-level BPE (shorter sequences, but needs a trained merge table and hides less of the "from scratch" story) |
| D-003 | 2026-12-04 | Vocabulary built from the training split only | No information from validation leaks into the model; exercises `<unk>` handling | Build from the full text (common, harmless here since all 65 chars appear in train) |
| D-004 | 2026-12-04 | Contiguous 90/10 split, windows drawn inside a split | Shuffled character-level splits would leak through overlapping windows | Random split of fixed windows |
| D-005 | 2026-12-04 | Python 3.12 venv instead of Homebrew 3.14 | Widest wheel support for torch/matplotlib | 3.13/3.14 |
