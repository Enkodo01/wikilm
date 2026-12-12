import pytest
import torch

from wikilm.model import GPT

transformers = pytest.importorskip("transformers")

from wikilm.export import hf_tokenizer, to_llama  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = GPT.from_preset(
        "xs", pos="rope", norm="rms", bias=False, mlp="swiglu", n_kv_head=2, seq_len=64
    )
    with torch.no_grad():  # norm gains away from 1, so that their mapping is tested
        for name, p in m.named_parameters():
            if name.endswith(("ln1.weight", "ln2.weight", "ln_f.weight")):
                p.uniform_(0.5, 1.5)
    return m.eval()


def test_llama_gives_the_same_logits(model):
    llama = to_llama(model)
    idx = torch.randint(
        0, model.cfg.vocab_size, (2, 64), generator=torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        a, _ = model(idx)
        b = llama(idx).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    assert llama.lm_head.weight.data_ptr() == llama.model.embed_tokens.weight.data_ptr()


def test_gpt2_style_models_are_refused():
    with pytest.raises(ValueError):
        to_llama(GPT.from_preset("xs"))


def test_tokenizer_starts_texts_with_eos():
    tok = hf_tokenizer()
    ids = tok("The capital of Japan is")["input_ids"]
    assert ids[0] == tok.eos_token_id == 1
    assert tok.decode(ids[1:]) == "The capital of Japan is"
