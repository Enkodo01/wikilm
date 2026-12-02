import pytest
import torch

from wikilm.model import GPT, GPTConfig
from wikilm.model.gpt import MLP, SwiGLU, swiglu_hidden

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64, mlp="swiglu")


def config(**kw) -> GPTConfig:
    return GPTConfig(**{**CFG.__dict__, **kw})


def test_hidden_size():
    assert swiglu_hidden(384) == 1024  # S, exactly 8d/3
    assert swiglu_hidden(768) == 2048  # M, exactly 8d/3
    assert swiglu_hidden(256) == 704  # XS, 682.7 rounded up
    assert swiglu_hidden(64) == 192


def test_same_weights_as_gelu_mlp():
    for d in (384, 768):  # where 8d/3 needs no rounding
        cfg = GPTConfig(d_model=d, n_head=6, bias=False)
        n_gelu = sum(p.numel() for p in MLP(cfg).parameters())
        n_swiglu = sum(p.numel() for p in SwiGLU(cfg).parameters())
        assert n_gelu == n_swiglu == 8 * d * d


def test_matches_hf_llama_mlp():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaMLP

    ours = SwiGLU(config(bias=False))
    hf_cfg = LlamaConfig(hidden_size=64, intermediate_size=192, hidden_act="silu", mlp_bias=False)
    ref = LlamaMLP(hf_cfg)
    with torch.no_grad():
        gate, up = ours.fc.weight.chunk(2, dim=0)
        ref.gate_proj.weight.copy_(gate)
        ref.up_proj.weight.copy_(up)
        ref.down_proj.weight.copy_(ours.proj.weight)
    x = torch.randn(2, 5, 64)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_closed_gate_blocks_the_value():
    mlp = SwiGLU(config(bias=True))
    h = swiglu_hidden(64)
    with torch.no_grad():
        mlp.fc.weight[:h].zero_()
        mlp.fc.bias[:h].fill_(-30.0)  # silu(-30) is about 0
    assert mlp(torch.randn(3, 64)).sub(mlp.proj.bias).abs().max() < 1e-6


def test_residual_projection_is_scaled_at_init():
    torch.manual_seed(0)
    model = GPT(config())
    std = model.blocks[0].mlp.proj.weight.std().item()
    assert std == pytest.approx(0.02 / (2 * CFG.n_layer) ** 0.5, rel=0.1)


def test_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(config(pos="rope", norm="rms", bias=False)).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 24))
    full, _ = model(idx)
    cache = model.make_cache(2)
    steps = [model(idx[:, :8], cache=cache)[0]]
    steps += [model(idx[:, t : t + 1], cache=cache)[0] for t in range(8, 24)]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)
