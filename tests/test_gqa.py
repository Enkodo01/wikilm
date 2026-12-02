import pytest
import torch

from wikilm.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64, n_kv_head=2)
HEAD_DIM = CFG.d_model // CFG.n_head


def config(**kw) -> GPTConfig:
    return GPTConfig(**{**CFG.__dict__, **kw})


def test_all_heads_is_standard_attention():
    torch.manual_seed(0)
    a = GPT(config(n_kv_head=None))
    torch.manual_seed(0)
    b = GPT(config(n_kv_head=CFG.n_head))
    idx = torch.randint(0, CFG.vocab_size, (2, 16))
    assert torch.equal(a(idx)[0], b(idx)[0])


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_equals_attention_with_shared_kv_heads_copied(pos):
    # A GQA model is a standard model whose key/value heads are equal within a group.
    torch.manual_seed(0)
    gqa = GPT(config(pos=pos)).eval()
    mha = GPT(config(pos=pos, n_kv_head=None)).eval()
    state = gqa.state_dict()
    group = CFG.n_head // CFG.n_kv_head
    d, kv = CFG.d_model, CFG.n_kv_head * HEAD_DIM
    for name, p in list(state.items()):
        if "attn.qkv" not in name:
            continue
        q, k, v = p.split((d, kv, kv), dim=0)
        k, v = (t.unflatten(0, (CFG.n_kv_head, HEAD_DIM)) for t in (k, v))
        k, v = (t.repeat_interleave(group, dim=0).flatten(0, 1) for t in (k, v))
        state[name] = torch.cat([q, k, v])
    mha.load_state_dict(state)
    idx = torch.randint(0, CFG.vocab_size, (2, 32))
    assert torch.allclose(gqa(idx)[0], mha(idx)[0], atol=1e-5)


def test_fewer_parameters():
    gqa, mha = GPT(config(bias=False)), GPT(config(bias=False, n_kv_head=None))
    removed = CFG.n_layer * 2 * CFG.d_model * (CFG.n_head - CFG.n_kv_head) * HEAD_DIM
    assert mha.num_params() - gqa.num_params() == removed


def test_cache_is_smaller():
    gqa, mha = GPT(config()), GPT(config(n_kv_head=None))
    assert gqa.make_cache(1).k.shape[2] == CFG.n_kv_head
    assert mha.make_cache(1).k.numel() == 2 * gqa.make_cache(1).k.numel()


def test_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(config(pos="rope", norm="rms", bias=False, mlp="swiglu")).eval()
    idx = torch.randint(0, CFG.vocab_size, (2, 24))
    full, _ = model(idx)
    cache = model.make_cache(2)
    steps = [model(idx[:, :8], cache=cache)[0], model(idx[:, 8:13], cache=cache)[0]]
    steps += [model(idx[:, t : t + 1], cache=cache)[0] for t in range(13, 24)]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_causality():
    model = GPT(config(n_kv_head=1)).eval()  # one shared head: MQA
    idx = torch.randint(0, CFG.vocab_size, (1, CFG.seq_len))
    changed = idx.clone()
    changed[0, 40] = (idx[0, 40] + 1) % CFG.vocab_size
    a, b = model(idx)[0], model(changed)[0]
    assert torch.allclose(a[:, :40], b[:, :40], atol=1e-5)
    assert not torch.allclose(a[:, 40], b[:, 40], atol=1e-5)


def test_heads_must_divide():
    with pytest.raises(ValueError):
        GPT(config(n_kv_head=3))
