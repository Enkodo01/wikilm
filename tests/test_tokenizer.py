import pytest

from wikilm.data import TOKENIZER_PATH
from wikilm.data.tokenizer import SPECIAL_TOKENS, WikiTokenizer, train_tokenizer

SAMPLES = [
    "The quick brown fox jumps over the lazy dog.",
    "In 1998, population was 12,345,678 (est.).",
    "Zürich, Kraków, São Paulo, 東京, Москва, عربى",
    "Emoji 🎉 and math: E = mc² ≈ 9×10^16 J",
    "  leading spaces\n\nnew paragraph\ttab\r\n",
    "def f(x):\n    return x ** 2",
    "",
]

CORPUS = [
    "Aarau is a town and the capital of the canton of Aargau. " * 20,
    "The population of the town was 21,036 in 2020. It lies on the river Aare. " * 20,
    "History\n\nThe town was founded around 1240 by the counts of Kyburg. " * 20,
]


@pytest.fixture(scope="module")
def tiny():
    return WikiTokenizer(train_tokenizer(iter(CORPUS), vocab_size=400))


def check_tokenizer(tok: WikiTokenizer):
    lengths = tok.token_bytes()
    for s in SAMPLES:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        assert lengths[ids].sum() == len(s.encode("utf-8"))


def test_specials_come_first(tiny):
    assert (tiny.bos_id, tiny.eos_id, tiny.mask_id) == (0, 1, 2)
    assert tiny.token_bytes()[:3].tolist() == [0, 0, 0]


def test_tiny_roundtrip(tiny):
    check_tokenizer(tiny)


def test_merges_learned(tiny):
    assert len(tiny.encode("Aarau is a town")) < len("Aarau is a town")


@pytest.mark.skipif(not TOKENIZER_PATH.exists(), reason="tokenizer not trained yet")
def test_real_tokenizer():
    tok = WikiTokenizer.from_file()
    assert tok.vocab_size == 32768
    assert tok.decode([tok.eos_id]) == SPECIAL_TOKENS[1]
    check_tokenizer(tok)
