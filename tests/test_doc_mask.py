import pytest
import torch

from wikilm.model import GPT
from wikilm.model.gpt import attend, document_mask

EOS = 1


def model(doc_mask=True, **kw):
    torch.manual_seed(0)
    kw = {"pos": "rope", "seq_len": 128, "n_kv_head": 2, "doc_mask": doc_mask, **kw}
    return GPT.from_preset("xs", **kw).eval()


def two_documents():
    gen = torch.Generator().manual_seed(0)
    a = torch.randint(2, 1000, (40,), generator=gen)
    b = torch.randint(2, 1000, (30,), generator=gen)
    eos = torch.tensor([EOS])
    return torch.cat([eos, a, eos, b])[None], torch.cat([eos, b])[None]


@torch.no_grad()
def test_a_document_is_read_as_if_it_were_alone():
    packed, alone = two_documents()
    m = model()
    logits_packed, _ = m(packed)
    logits_alone, _ = m(alone)
    # RoPE only sees distances, so the start of the window does not matter either.
    torch.testing.assert_close(logits_packed[:, -31:], logits_alone, atol=1e-5, rtol=1e-4)

    plain = model(doc_mask=False)
    logits_plain, _ = plain(packed)
    assert not torch.allclose(logits_plain[:, -31:], plain(alone)[0], atol=1e-3)


@torch.no_grad()
def test_still_causal():
    packed, _ = two_documents()
    m = model()
    changed = packed.clone()
    changed[0, 60:] = 7
    a, _ = m(packed)
    b, _ = m(changed)
    torch.testing.assert_close(a[:, :60], b[:, :60])


@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
def test_flex_attention_matches_the_dense_mask():
    packed, _ = two_documents()
    idx = torch.cat([packed, packed.flip(1)])  # a second row with other boundaries
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, idx.size(1), 16, generator=gen)
    k, v = (torch.randn(2, 2, idx.size(1), 16, generator=gen) for _ in range(2))
    dense = attend(q, k, v, 0, mask=document_mask(idx, EOS, flex=False))
    flex = attend(q, k, v, 0, mask=document_mask(idx, EOS, flex=True))
    torch.testing.assert_close(flex, dense, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_generation_with_cache_reads_one_document():
    _, alone = two_documents()
    m = model()
    full, _ = m(alone)
    cache = m.make_cache(1)
    prefill, _ = m(alone[:, :20], cache=cache)
    step, _ = m(alone[:, 20:21], cache=cache)
    torch.testing.assert_close(prefill, full[:, :20], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(step, full[:, 20:21], atol=1e-5, rtol=1e-4)


def test_needs_rope():
    with pytest.raises(ValueError, match="rope"):
        GPT.from_preset("xs", doc_mask=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels need CUDA")
@torch.no_grad()
def test_short_prompts_on_cuda_with_groups_of_three():
    # 6 query heads over 2 kv heads, as in the S model: the decoding kernel that
    # FlexAttention picks for short inputs rejects groups of 3, so these use the dense mask.
    m = model(n_head=6, d_model=192).cuda()
    prompt = torch.tensor([[EOS, 5, 6, 7, 8]], device="cuda")
    assert isinstance(document_mask(prompt, EOS), torch.Tensor)
    logits, _ = m(prompt)
    assert torch.isfinite(logits).all()
