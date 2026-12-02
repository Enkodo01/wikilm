import json
import math

import numpy as np
import pytest
import torch

from wikilm.model import GPT
from wikilm.train import TrainConfig, git_commit, lr_at, make_optimizer, train

V = 32768


@pytest.fixture
def data_dir(tmp_path):
    # A short random article repeated: easy to learn, so the loss must drop fast.
    article = np.random.default_rng(0).integers(3, V, 63)
    tokens = np.tile(np.append(article, 1), 200).astype(np.uint16)
    for split in ("train", "val"):
        d = tmp_path / "tokens" / split
        d.mkdir(parents=True)
        tokens.tofile(d / f"{split}_0000.bin")
        shards = [{"file": f"{split}_0000.bin", "tokens": len(tokens)}]
        meta = {"dtype": "uint16", "vocab_size": V, "eos_id": 1, "shards": shards}
        (d / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def small_config(root, run, **kw) -> TrainConfig:
    base = dict(
        run=run,
        preset="xs",
        seq_len=32,
        batch_size=4,
        total_batch=256,  # two micro steps
        max_steps=8,
        lr=3e-3,
        warmup_steps=2,
        eval_every=4,
        eval_tokens=256,
        log_every=1,
        device="cpu",
        data_dir=str(root / "tokens"),
        out_dir=str(root / "ckpt"),
    )
    return TrainConfig(**{**base, **kw})


def train_losses(history):
    return [r["loss"] for r in history if "loss" in r]


def test_lr_schedule():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, max_steps=110, min_lr_ratio=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(60, cfg) == pytest.approx(0.55)
    assert lr_at(110, cfg) == pytest.approx(0.1)


def test_no_weight_decay_on_biases_and_norms():
    model = GPT.from_preset("xs")
    decay, no_decay = make_optimizer(model, TrainConfig(), torch.device("cpu")).param_groups
    assert all(p.dim() == 2 for p in decay["params"]) and decay["weight_decay"] > 0
    assert all(p.dim() == 1 for p in no_decay["params"]) and no_decay["weight_decay"] == 0
    n = sum(p.numel() for g in (decay, no_decay) for p in g["params"])
    assert n == model.num_params()  # the tied embedding is counted once


@pytest.mark.parametrize(
    "arch",
    [
        dict(pos="learned", norm="layer", bias=True),
        dict(pos="rope", norm="layer", bias=True),
        dict(pos="rope", norm="rms", bias=False),
        dict(pos="rope", norm="rms", bias=False, mlp="swiglu", n_kv_head=2),
    ],
    ids=["gpt2", "rope", "rope-rms-nobias", "all"],
)
def test_loss_goes_down(data_dir, arch):
    history = train(small_config(data_dir, "learn", max_steps=30, **arch))
    losses = train_losses(history)
    assert losses[0] == pytest.approx(math.log(V), abs=0.3)
    assert losses[-1] < losses[0] - 3
    vals = [r["val_bpb"] for r in history if "val_bpb" in r]
    assert vals[-1] < vals[0]


def test_resume_is_exact(data_dir):
    full = train(small_config(data_dir, "full"))
    first = train(small_config(data_dir, "cut"), stop_at=4)
    second = train(small_config(data_dir, "cut"))
    assert train_losses(first) + train_losses(second) == train_losses(full)

    a = GPT.from_checkpoint(data_dir / "ckpt" / "full" / "ckpt.pt")
    b = GPT.from_checkpoint(data_dir / "ckpt" / "cut" / "ckpt.pt")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_refuses_resume_with_other_config(data_dir):
    train(small_config(data_dir, "run"), stop_at=2)
    with pytest.raises(ValueError):
        train(small_config(data_dir, "run", lr=1e-3))


def test_resumes_checkpoint_made_before_new_fields(data_dir):
    train(small_config(data_dir, "old"), stop_at=2)
    path = data_dir / "ckpt" / "old" / "ckpt.pt"
    ckpt = torch.load(path, weights_only=True)
    for key in ("norm", "bias", "mlp", "n_kv_head"):
        del ckpt["train_config"][key]
    torch.save(ckpt, path)
    history = train(small_config(data_dir, "old"))
    assert history[0]["step"] == 2 and "commit" in history[0]


def test_git_commit(monkeypatch):
    assert git_commit()  # this repository
    monkeypatch.setenv("WIKILM_COMMIT", "abc1234")
    assert git_commit() == "abc1234"
