import math

import pytest
import torch

from wikilm.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_param_count(model):
    V, T, L, d = CFG.vocab_size, CFG.seq_len, CFG.n_layer, CFG.d_model
    # per block: qkv 3d^2+3d, attn proj d^2+d, mlp 8d^2+5d, two layer norms 4d
    expected = V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d
    assert model.num_params() == expected
    assert model.num_params(non_embedding=True) == expected - V * d - T * d


def test_presets():
    sizes = {n: GPT.from_preset(n).num_params(non_embedding=True) for n in ("xs", "s", "m")}
    assert 3e6 < sizes["xs"] < 4e6
    assert 10e6 < sizes["s"] < 12e6
    assert 84e6 < sizes["m"] < 86e6


def test_initial_loss_is_uniform(model):
    # Targets must differ from inputs: with tied weights, the input token already
    # gets a slightly higher logit at init.
    idx, targets = torch.randint(0, CFG.vocab_size, (2, 4, CFG.seq_len))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.1


def test_causality(model):
    idx = torch.randint(0, CFG.vocab_size, (1, CFG.seq_len))
    t = 40
    changed = idx.clone()
    changed[0, t] = (idx[0, t] + 1) % CFG.vocab_size
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[:, :t], b[:, :t], atol=1e-5)
    assert not torch.allclose(a[:, t], b[:, t], atol=1e-5)


def test_weight_tying(model):
    assert model.lm_head.weight is model.tok_emb.weight


def test_matches_openai_gpt2():
    transformers = pytest.importorskip("transformers")
    from wikilm.model.hf import load_gpt2

    ours = load_gpt2().eval()
    ref = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
    idx = torch.randint(0, 50257, (2, 128), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, _ = ours(idx)
        b = ref(idx).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
