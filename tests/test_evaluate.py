import json
import math

import numpy as np
import pytest
import torch

from wikilm.data.loader import BatchLoader, TokenShards
from wikilm.evaluate import POSITION_EDGES, doc_positions, eval_windows, evaluate
from wikilm.model import GPT, GPTConfig

V, EOS = 64, 1


def write_tokens(path, tokens, shard_size):
    path.mkdir(parents=True, exist_ok=True)
    shards = []
    for i in range(0, len(tokens), shard_size):
        name = f"t_{len(shards):04d}.bin"
        tokens[i : i + shard_size].astype(np.uint16).tofile(path / name)
        shards.append({"file": name, "tokens": len(tokens[i : i + shard_size])})
    meta = {"dtype": "uint16", "vocab_size": V, "eos_id": EOS, "shards": shards}
    (path / "meta.json").write_text(json.dumps(meta))
    return TokenShards(path)


@pytest.fixture
def tokens():
    return np.random.default_rng(0).integers(0, V, 1000)


@pytest.fixture
def data(tmp_path, tokens):
    return write_tokens(tmp_path, tokens, shard_size=300)


def test_targets_are_shifted_inputs(data, tokens):
    x, y = BatchLoader(data, batch_size=2, seq_len=8).next_batch()
    flat = tokens[:17]
    assert x.flatten().tolist() == flat[:-1].tolist()
    assert y.flatten().tolist() == flat[1:].tolist()


def test_ranks_split_each_step(data):
    single = BatchLoader(data, batch_size=4, seq_len=8)
    ranks = [BatchLoader(data, 2, 8, rank=r, world_size=2) for r in range(2)]
    for _ in range(5):
        x, _ = single.next_batch()
        parts = [loader.next_batch()[0] for loader in ranks]
        assert torch.equal(x, torch.cat(parts))


def test_wraps_and_resumes(data):
    loader = BatchLoader(data, batch_size=4, seq_len=50)  # 200 tokens per step
    for _ in range(4):
        loader.next_batch()
    state = loader.state_dict()
    expected = loader.next_batch()
    assert loader.epoch == 1  # only 4 full steps fit in 1000 tokens

    resumed = BatchLoader(data, batch_size=4, seq_len=50)
    resumed.load_state_dict(state)
    assert all(torch.equal(a, b) for a, b in zip(resumed.next_batch(), expected, strict=True))


def test_epoch_over_the_first_tokens(tmp_path, tokens):
    # 2 steps of 200 tokens, plus the target of the last input.
    data = write_tokens(tmp_path, tokens, shard_size=300)
    short = TokenShards(tmp_path, max_tokens=401)
    assert len(data) == 1000 and len(short) == 401
    loader = BatchLoader(short, batch_size=4, seq_len=50)
    first, second, third = (loader.next_batch() for _ in range(3))
    assert loader.epoch == 1 and torch.equal(third[0], first[0])
    assert second[1].flatten().tolist() == tokens[201:401].tolist()


@pytest.mark.parametrize("max_tokens", [None, 130, 64])
def test_every_token_is_a_target_once(data, tokens, max_tokens):
    xs, ys = zip(*eval_windows(data, seq_len=32, batch_size=3, max_tokens=max_tokens), strict=True)
    n = len(tokens) if max_tokens is None else max_tokens
    assert np.concatenate([y.ravel() for y in ys]).tolist() == tokens[:n].tolist()
    assert np.concatenate([x.ravel() for x in xs]).tolist() == [EOS] + tokens[: n - 1].tolist()


def test_uniform_model_bpb(data, tokens):
    # Zero embeddings give zero logits through the tied head: loss is exactly ln V.
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=V, seq_len=32, n_layer=1, n_head=2, d_model=16))
    with torch.no_grad():
        model.tok_emb.weight.zero_()
    token_bytes = np.full(V, 3)
    token_bytes[EOS] = 0
    out = evaluate(model, data, token_bytes, batch_size=4)

    kept = (tokens != EOS).sum()
    assert out["tokens"] == kept and out["bytes"] == 3 * kept
    assert out["loss"] == pytest.approx(math.log(V), rel=1e-5)
    assert out["bpb"] == pytest.approx(math.log2(V) / 3, rel=1e-5)


def test_loss_matches_forward(data, tokens):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=V, seq_len=1000, n_layer=1, n_head=2, d_model=16)).eval()
    out = evaluate(model, data, np.ones(V, dtype=np.int64))
    x = torch.tensor([[EOS] + tokens[:-1].tolist()])
    _, loss = model(x, torch.tensor([tokens.tolist()]))
    assert out["loss"] == pytest.approx(loss.item(), rel=1e-5)


def test_gpt2_tokenizer_bytes():
    from wikilm.model.hf import load_gpt2_tokenizer

    tok = load_gpt2_tokenizer()
    text = "The Eiffel Tower, élégante, was built in 1889.\n\nIt is 330 m tall."
    assert tok.eos_id == 50256
    assert tok.token_bytes()[tok.encode(text)].sum() == len(text.encode("utf-8"))


def test_doc_positions():
    tokens = np.array([5, 6, EOS, 7, EOS, EOS, 8, 9])
    # As if the stream started with eos; an eos is the last token of its document.
    assert doc_positions(tokens, EOS).tolist() == [0, 1, 2, 0, 1, 0, 0, 1]


def test_loss_by_position_matches_forward(tmp_path):
    # Long documents, so that several position buckets are filled.
    rng = np.random.default_rng(0)
    tokens = rng.integers(2, V, 3000)
    tokens[[700, 1900]] = EOS
    data = write_tokens(tmp_path, tokens, shard_size=1000)
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=V, seq_len=3000, n_layer=1, n_head=2, d_model=16)).eval()
    out = evaluate(model, data, np.ones(V, dtype=np.int64), by_position=True)

    x = torch.tensor([[EOS] + tokens[:-1].tolist()])
    logits, _ = model(x)
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(tokens), reduction="none")
    bucket = np.searchsorted(POSITION_EDGES, doc_positions(tokens, EOS), side="right") - 1
    rows = out["by_position"]
    assert sum(r["tokens"] for r in rows) == out["tokens"] == len(tokens)
    for i, row in enumerate(rows):
        sel = torch.from_numpy(bucket == i)
        assert row["tokens"] == sel.sum().item()
        if row["tokens"]:
            assert row["loss"] == pytest.approx(loss[sel].mean().item(), rel=1e-5)
