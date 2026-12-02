import math

import pytest
import torch

from wikilm.model import GPT
from wikilm.muon import Muon, orthogonalize
from wikilm.train import TrainConfig, make_optimizer


def ill_conditioned(rows, cols, seed=0):
    """A random matrix whose singular values span two orders of magnitude."""
    gen = torch.Generator().manual_seed(seed)
    k = min(rows, cols)
    u, _ = torch.linalg.qr(torch.randn(rows, k, generator=gen))
    v, _ = torch.linalg.qr(torch.randn(cols, k, generator=gen))
    s = torch.logspace(0, -2, k)
    return u @ torch.diag(s) @ v.T


@pytest.mark.parametrize("shape", [(64, 160), (160, 64), (96, 96)])
def test_orthogonalize_keeps_directions_and_flattens_singular_values(shape):
    g = ill_conditioned(*shape)
    x = orthogonalize(g)
    assert x.shape == g.shape and x.dtype == g.dtype
    s = torch.linalg.svdvals(x)
    # From 0.01 to 1 before. Five steps multiply a small singular value by about 3.4^5,
    # so directions much weaker than that stay below the others.
    assert s.min() > 0.6 and s.max() < 1.25
    # In the singular bases of g, x is nearly diagonal: the directions did not change.
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    inner = u.T @ x @ vh.T
    off = inner - torch.diag(torch.diagonal(inner))
    assert off.norm() < 0.05 * inner.norm()


def test_parts_are_orthogonalized_separately():
    gen = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(48, 32))
    p.grad = torch.randn(48, 32, generator=gen)
    opt = Muon([{"params": [p], "use_muon": True, "parts": (32, 8, 8)}], lr=0.1, momentum=0.9)
    opt.step()

    g = p.grad.lerp(p.grad * 0.1, 0.9)  # first step of the Nesterov momentum
    parts = g.split((32, 8, 8))
    expected = [-0.1 * orthogonalize(m) * 0.2 * math.sqrt(max(m.shape)) for m in parts]
    torch.testing.assert_close(p.data, torch.cat(expected))
    # Each part gets every direction moved by the same amount, the whole matrix does not.
    assert not torch.allclose(torch.cat([orthogonalize(m) for m in parts]), orthogonalize(g))


def test_adamw_groups_match_torch_adamw():
    gen = torch.Generator().manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(16, 8, generator=gen)), torch.nn.Parameter(torch.randn(8))]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    groups = lambda ps: [  # noqa: E731
        {"params": [ps[0]], "weight_decay": 0.1},
        {"params": [ps[1]], "weight_decay": 0.0},
    ]
    ours = Muon(groups(a), lr=1e-2, betas=(0.9, 0.95))
    ref = torch.optim.AdamW(groups(b), lr=1e-2, betas=(0.9, 0.95), foreach=False)
    for _ in range(5):
        grads = [torch.randn(p.shape, generator=gen) for p in a]
        for ps, opt in ((a, ours), (b, ref)):
            for p, g in zip(ps, grads, strict=True):
                p.grad = g.clone()
            opt.step()
    for p, q in zip(a, b, strict=True):
        torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("mlp", ["gelu", "swiglu"])
def test_muon_takes_the_block_matrices_only(mlp):
    model = GPT.from_preset("xs", pos="rope", mlp=mlp, n_kv_head=2)
    opt = make_optimizer(model, TrainConfig(optimizer="muon"), torch.device("cpu"))
    muon = [g for g in opt.param_groups if g["use_muon"]]
    adamw = [g for g in opt.param_groups if not g["use_muon"]]

    in_blocks = {id(p) for p in model.blocks.parameters() if p.dim() == 2}
    assert {id(p) for g in muon for p in g["params"]} == in_blocks
    assert any(p is model.tok_emb.weight for g in adamw for p in g["params"])
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == model.num_params()  # every parameter exactly once

    d, kv = model.cfg.d_model, model.blocks[0].attn.split[1]
    parts = {g["parts"] for g in muon}
    assert (d, kv, kv) in parts  # q, k and v
    if mlp == "swiglu":
        hidden = model.blocks[0].mlp.proj.weight.size(1)
        assert (hidden, hidden) in parts  # gate and up


def test_unknown_optimizer():
    with pytest.raises(ValueError, match="optimizer"):
        make_optimizer(GPT.from_preset("xs"), TrainConfig(optimizer="sgd"), torch.device("cpu"))
