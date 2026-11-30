import pytest
import torch

from wikilm.model import GPT, GPTConfig
from wikilm.model.gpt import rope_tables, rotate

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64, pos="rope")
COS, SIN = rope_tables(CFG)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def rot(x, pos):
    return rotate(x, COS[pos], SIN[pos])


def test_score_depends_only_on_distance():
    q, k = torch.randn(2, 16, dtype=torch.float32)
    for m, n in [(3, 1), (10, 2), (40, 40)]:
        scores = [rot(q, m + s) @ rot(k, n + s) for s in (0, 5, 20)]
        assert torch.allclose(torch.stack(scores), scores[0].expand(3), atol=1e-4)


def test_rotation_keeps_norm_and_position_zero_is_identity():
    x = torch.randn(3, 16)
    assert torch.allclose(rot(x, 0), x)
    assert torch.allclose(rot(x, 33).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_matches_hf_llama():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import (
        LlamaRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    hf = LlamaConfig(hidden_size=64, num_attention_heads=4, max_position_embeddings=64)
    q, k = torch.randn(2, 2, 4, 20, 16)
    cos, sin = LlamaRotaryEmbedding(hf)(q, torch.arange(20)[None])
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos, sin)
    assert torch.allclose(rotate(q, COS[:20], SIN[:20]), q_ref, atol=1e-5)
    assert torch.allclose(rotate(k, COS[:20], SIN[:20]), k_ref, atol=1e-5)


def test_no_position_table(model):
    learned = GPT(GPTConfig(**{**CFG.__dict__, "pos": "learned"}))
    assert model.pos_emb is None
    assert learned.num_params() - model.num_params() == CFG.seq_len * CFG.d_model
    assert not any("rope" in k for k in model.state_dict())


def test_causality(model):
    idx = torch.randint(0, CFG.vocab_size, (1, CFG.seq_len))
    changed = idx.clone()
    changed[0, 40] = (idx[0, 40] + 1) % CFG.vocab_size
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[:, :40], b[:, :40], atol=1e-5)
    assert not torch.allclose(a[:, 40], b[:, 40], atol=1e-5)


def test_cache_matches_full_forward(model):
    idx = torch.randint(0, CFG.vocab_size, (2, 40))
    full, _ = model(idx)
    cache = model.make_cache(2)
    steps = [model(idx[:, :10], cache=cache)[0], model(idx[:, 10:25], cache=cache)[0]]
    steps += [model(idx[:, t : t + 1], cache=cache)[0] for t in range(25, 40)]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_longer_context_after_training(model):
    # Without a position table the same weights run on longer sequences.
    longer = GPT(GPTConfig(**{**CFG.__dict__, "seq_len": 128})).eval()
    longer.load_state_dict(model.state_dict())
    idx = torch.randint(0, CFG.vocab_size, (1, 128))
    a, _ = model(idx[:, :64])
    b, _ = longer(idx)
    assert torch.allclose(a, b[:, :64], atol=1e-5)
