import pytest
import torch

from wikilm.generate import filter_logits, generate
from wikilm.model import GPT, GPTConfig

CFG = GPTConfig(vocab_size=512, seq_len=64, n_layer=2, n_head=4, d_model=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


@pytest.fixture
def idx():
    return torch.randint(0, CFG.vocab_size, (2, 40), generator=torch.Generator().manual_seed(1))


def test_cache_matches_full_forward(model, idx):
    full, _ = model(idx)
    cache = model.make_cache(2)
    steps = [model(idx[:, :25], cache=cache)[0]]  # prefill
    for t in range(25, 40):
        steps.append(model(idx[:, t : t + 1], cache=cache)[0])  # one token at a time
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_chunked_prefill(model, idx):
    # Several new tokens on top of a non-empty cache need an explicit causal mask.
    full, _ = model(idx)
    cache = model.make_cache(2)
    a, _ = model(idx[:, :10], cache=cache)
    b, _ = model(idx[:, 10:], cache=cache)
    assert torch.allclose(full, torch.cat([a, b], dim=1), atol=1e-5)


def test_cache_overflow(model, idx):
    cache = model.make_cache(2, max_len=8)
    with pytest.raises(ValueError):
        model(idx[:, :9], cache=cache)


def test_greedy_same_with_and_without_cache(model):
    prompt = [1, 2, 3, 4]
    a = generate(model, prompt, 30, temperature=0)
    b = generate(model, prompt, 30, temperature=0, use_cache=False)
    assert a == b and len(a[0]) == 30


def test_top_k_one_is_greedy(model):
    prompt = [5, 6, 7]
    greedy = generate(model, prompt, 20, temperature=0)
    assert generate(model, prompt, 20, top_k=1, seed=0) == greedy


def test_seed_is_reproducible(model):
    a = generate(model, [1, 2], 20, num_samples=3, seed=42)
    assert a == generate(model, [1, 2], 20, num_samples=3, seed=42)
    assert len({tuple(s) for s in a}) > 1


def test_top_p():
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    kept = [torch.isfinite(filter_logits(logits, top_p=p)).sum().item() for p in (0.4, 0.7, 0.9)]
    assert kept == [1, 2, 3]


def test_top_k():
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    out = filter_logits(logits, top_k=2)
    assert torch.isfinite(out).tolist() == [[False, True, True, False]]


def test_stops_at_eos(model):
    first = generate(model, [1, 2], 1, temperature=0)[0][0]
    assert generate(model, [1, 2], 20, temperature=0, eos_id=first) == [[]]


def test_matches_hf_greedy():
    transformers = pytest.importorskip("transformers")
    from wikilm.model.hf import load_gpt2

    tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2")
    prompt = tok.encode("The Eiffel Tower is located in")
    ref = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
    expected = ref.generate(
        torch.tensor([prompt]), max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id
    )[0, len(prompt) :].tolist()
    assert generate(load_gpt2(), prompt, 20, temperature=0) == [expected]
