import pytest
import torch

from wikilm.model import GPT, GPTConfig
from wikilm.model.gpt import RMSNorm

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64)


def config(**kw) -> GPTConfig:
    return GPTConfig(**{**CFG.__dict__, **kw})


def test_rms_norm_formula():
    norm = RMSNorm(64)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(3, 5, 64) * 4 + 2
    expected = x / x.pow(2).mean(-1, keepdim=True).add(norm.eps).sqrt() * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-5)


def test_rms_norm_matches_hf_llama():
    pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    ours, ref = RMSNorm(64), LlamaRMSNorm(64, eps=1e-5)
    with torch.no_grad():
        ours.weight.uniform_(0.5, 1.5)
        ref.weight.copy_(ours.weight)
    x = torch.randn(2, 7, 64)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_rms_norm_is_scale_invariant_but_not_shift_invariant():
    norm = RMSNorm(64)
    x = torch.randn(4, 64)
    assert torch.allclose(norm(7.5 * x), norm(x), atol=1e-5)
    assert not torch.allclose(norm(x + 3), norm(x), atol=1e-2)
    assert norm(x.bfloat16()).dtype == torch.bfloat16


def test_no_bias_removes_every_bias():
    with_bias, without = GPT(config(bias=True)), GPT(config(bias=False))
    assert not any(n.endswith("bias") for n, _ in without.named_parameters())
    d, layers = CFG.d_model, CFG.n_layer
    linear = layers * (3 * d + d + 4 * d + d)
    norms = (2 * layers + 1) * d  # LayerNorm shifts
    assert with_bias.num_params() - without.num_params() == linear + norms


def test_rms_model_has_no_norm_shift():
    rms = GPT(config(norm="rms"))
    assert isinstance(rms.ln_f, RMSNorm)
    layer = GPT(config(norm="layer"))
    assert layer.num_params() - rms.num_params() == (2 * CFG.n_layer + 1) * CFG.d_model


def test_key_bias_gets_no_gradient():
    # q . (k + b) = q . k + q . b: the extra term is the same for every key of a
    # row, and softmax ignores it. Only true without RoPE, which rotates b.
    torch.manual_seed(0)
    model = GPT(config(bias=True))
    idx = torch.randint(0, CFG.vocab_size, (2, 32))
    model(idx, idx)[1].backward()
    d = CFG.d_model
    for block in model.blocks:
        grad = block.attn.qkv.bias.grad
        assert grad[d : 2 * d].abs().max() < 1e-6
        assert grad[:d].abs().max() > 1e-4 and grad[2 * d :].abs().max() > 1e-4


@pytest.mark.parametrize("norm", ["layer", "rms"])
@pytest.mark.parametrize("bias", [True, False])
def test_cache_matches_full_forward(norm, bias):
    torch.manual_seed(0)
    model = GPT(config(norm=norm, bias=bias, pos="rope")).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 24))
    full, _ = model(idx)
    cache = model.make_cache(2)
    steps = [model(idx[:, :8], cache=cache)[0]]
    steps += [model(idx[:, t : t + 1], cache=cache)[0] for t in range(8, 24)]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_old_checkpoint_loads_with_defaults(tmp_path):
    model = GPT(CFG)
    old_config = {k: v for k, v in CFG.__dict__.items() if k not in ("norm", "bias")}
    torch.save({"config": old_config, "model": model.state_dict()}, tmp_path / "ckpt.pt")
    loaded = GPT.from_checkpoint(tmp_path / "ckpt.pt")
    assert loaded.cfg.norm == "layer" and loaded.cfg.bias
