import pytest

from src.tokenizer.tokenizer import UNK_TOKEN, CharTokenizer

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak."


@pytest.fixture
def tok():
    return CharTokenizer.from_text(TEXT)


def test_vocab_is_unk_plus_sorted_unique_chars(tok):
    assert tok.itos[0] == UNK_TOKEN
    assert tok.itos[1:] == sorted(set(TEXT))
    assert tok.vocab_size == len(set(TEXT)) + 1


def test_roundtrip(tok):
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_ids_are_in_range_and_never_unk_for_known_text(tok):
    ids = tok.encode(TEXT)
    assert len(ids) == len(TEXT)
    assert all(1 <= i < tok.vocab_size for i in ids)


def test_unknown_characters_map_to_unk(tok):
    ids = tok.encode("hi Z.")  # "Z" is not in TEXT; h, i, space and "." are
    assert ids[3] == tok.unk_id
    assert tok.decode(ids) == "hi �."


def test_encoding_is_deterministic_across_instances():
    assert CharTokenizer.from_text(TEXT).encode(TEXT) == CharTokenizer.from_text(TEXT[::-1]).encode(TEXT)


def test_decode_rejects_out_of_range(tok):
    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])


def test_save_load_roundtrip(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = CharTokenizer.load(p)
    assert tok2.itos == tok.itos
    assert tok2.encode(TEXT) == tok.encode(TEXT)


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        CharTokenizer.from_text("")
