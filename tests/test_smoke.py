"""End-to-end smoke test: text -> tokenizer -> data -> GPT -> train -> checkpoint -> reload -> generate -> decode."""

import torch

from src.data.dataset import TextData
from src.generation.generate import generate
from src.model.gpt import GPT, GPTConfig
from src.tokenizer.tokenizer import CharTokenizer
from src.training.trainer import TrainConfig, load_checkpoint, train

TEXT = "the quick brown fox jumps over the lazy dog. " * 80


def test_full_pipeline(tmp_path):
    data = TextData.from_text(TEXT)
    data.tokenizer.save(tmp_path / "tokenizer.json")
    model = GPT(GPTConfig(vocab_size=data.tokenizer.vocab_size, block_size=24, n_embd=48, n_head=4, n_layer=2,
                          dropout=0.0))
    cfg = TrainConfig(batch_size=16, max_steps=150, learning_rate=3e-3, min_lr=3e-4, warmup_steps=10,
                      eval_interval=50, eval_iters=5, out_dir=str(tmp_path))
    res = train(model, data, cfg, "cpu", log=lambda *_: None)
    assert res.history[-1]["val_loss"] < 0.5 * res.history[0]["val_loss"]  # actually learned the repetitive text

    tok = CharTokenizer.load(tmp_path / "tokenizer.json")
    loaded, _ = load_checkpoint(tmp_path / "best.pt")
    prompt = torch.tensor([tok.encode("the quick ")])
    out = generate(loaded, prompt, 60, temperature=0.0)
    text = tok.decode(out[0].tolist())
    assert text.startswith("the quick ") and len(text) == 70
    assert "�" not in text
    assert set(text) <= set(TEXT)  # only characters from the training alphabet
