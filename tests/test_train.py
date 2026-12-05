import json
import math

import numpy as np
import pytest
import torch

from wikilm.model import GPT
from wikilm.train import TrainConfig, git_commit, lr_at, make_optimizer, parse_args, train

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


def test_wsd_schedule():
    cfg = TrainConfig(lr=1.0, warmup_steps=10, max_steps=110, schedule="wsd", decay_frac=0.2)
    cfg.min_lr_ratio = 0.0
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(10, cfg) == lr_at(87, cfg) == 1.0  # plateau until 110 - 22
    assert lr_at(88, cfg) == 1.0
    assert lr_at(99, cfg) == pytest.approx(1 - math.sqrt(0.5))
    assert lr_at(110, cfg) == 0.0
    with pytest.raises(ValueError):
        lr_at(500, TrainConfig(schedule="linear"))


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
        dict(pos="rope", norm="rms", bias=False, mlp="swiglu", n_kv_head=2, optimizer="muon"),
        dict(pos="rope", doc_mask=True),
    ],
    ids=["gpt2", "rope", "rope-rms-nobias", "all", "muon", "doc-mask"],
)
def test_loss_goes_down(data_dir, arch):
    history = train(small_config(data_dir, "learn", max_steps=30, **arch))
    losses = train_losses(history)
    assert losses[0] == pytest.approx(math.log(V), abs=0.3)
    assert losses[-1] < losses[0] - 3
    vals = [r["val_bpb"] for r in history if "val_bpb" in r]
    assert vals[-1] < vals[0]


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_resume_is_exact(data_dir, optimizer):
    full = train(small_config(data_dir, "full", optimizer=optimizer))
    first = train(small_config(data_dir, "cut", optimizer=optimizer), stop_at=4)
    second = train(small_config(data_dir, "cut", optimizer=optimizer))
    assert train_losses(first) + train_losses(second) == train_losses(full)

    a = GPT.from_checkpoint(data_dir / "ckpt" / "full" / "ckpt.pt")
    b = GPT.from_checkpoint(data_dir / "ckpt" / "cut" / "ckpt.pt")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


WSD = dict(schedule="wsd", decay_frac=0.25)


def test_branch_matches_a_planned_run(data_dir):
    planned = train(small_config(data_dir, "planned", **WSD))  # decays over steps 6 to 8
    train(small_config(data_dir, "plateau", max_steps=40, keep_every=4, **WSD), stop_at=8)
    assert (data_dir / "ckpt" / "plateau" / "ckpt_4.pt").exists()
    branch = train(small_config(data_dir, "branch", branch_from="plateau:4", **WSD))
    assert train_losses(branch) == train_losses(planned)[4:]

    a = GPT.from_checkpoint(data_dir / "ckpt" / "planned" / "ckpt.pt")
    b = GPT.from_checkpoint(data_dir / "ckpt" / "branch" / "ckpt.pt")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


@pytest.mark.parametrize(
    "change",
    [dict(), dict(branch_from="short:6"), dict(lr=1e-3), dict(max_steps=4)],
    ids=["valid", "source-was-decaying", "other-lr", "ends-before-source"],
)
def test_checks_branch(data_dir, change):
    # The source decays from step 4: its checkpoint at step 4 is the last one on the plateau.
    train(small_config(data_dir, "short", keep_every=2, schedule="wsd", decay_frac=0.5))
    cfg = small_config(data_dir, "branch", **{**WSD, "branch_from": "short:4", **change})
    if not change:
        assert train(cfg)[0]["step"] == 4
        return
    with pytest.raises(ValueError):
        train(cfg)


def test_train_tokens_sets_the_epoch(data_dir):
    train(small_config(data_dir, "short", train_tokens=512))  # 8 steps of 256 tokens
    ckpt = torch.load(data_dir / "ckpt" / "short" / "ckpt.pt", weights_only=True)
    assert ckpt["loader"] == {"pos": 512, "epoch": 3}


def test_stop_at_is_not_part_of_the_config(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train", "--run", "x", "--max-steps", "40", "--stop-at", "8"])
    cfg, stop_at = parse_args()
    assert stop_at == 8 and cfg == TrainConfig(run="x", max_steps=40)


def test_resume_past_stop_at_does_not_train(data_dir):
    train(small_config(data_dir, "run"), stop_at=4)
    history = train(small_config(data_dir, "run"), stop_at=2)
    assert history[0]["step"] == 4 and not train_losses(history)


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
