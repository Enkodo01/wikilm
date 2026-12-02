"""Train a GPT on the tokenized Wikipedia shards.

One device:   uv run python -m wikilm.train --run s-500m --preset s
Several GPUs: torchrun --nproc-per-node 2 -m wikilm.train --run s-500m --preset s

A run resumes from checkpoints/<run>/ckpt.pt when it exists.
"""

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from wikilm.data import DATA_DIR
from wikilm.data.loader import BatchLoader, TokenShards
from wikilm.data.tokenizer import WikiTokenizer
from wikilm.evaluate import evaluate
from wikilm.model import GPT
from wikilm.utils import get_device


@dataclass
class TrainConfig:
    run: str = "debug"
    preset: str = "s"
    pos: str = "learned"  # or "rope"
    norm: str = "layer"  # or "rms"
    bias: bool = True
    mlp: str = "gelu"  # or "swiglu"
    n_kv_head: int | None = None  # fewer than the preset's heads for GQA
    seq_len: int = 1024
    batch_size: int = 16  # sequences per device and micro step
    total_batch: int = 2**19  # tokens per optimizer step, all devices included
    max_steps: int = 2000
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_tokens: int = 2**20  # 0 for the whole split
    save_every: int = 500
    log_every: int = 10
    train_shards: int | None = None
    dtype: str = "auto"  # fp32, bf16 or fp16
    compile: bool = False
    device: str = "auto"
    seed: int = 0
    data_dir: str = str(DATA_DIR / "tokens")
    out_dir: str = "checkpoints"


def git_commit() -> str | None:
    """Commit of the code that runs, with a + suffix when there are local changes."""
    if commit := os.environ.get("WIKILM_COMMIT"):  # code copied without its .git folder
        return commit
    repo = Path(__file__).resolve().parent.parent
    try:
        git = ["git", "-C", str(repo)]
        sha = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
        )
    except OSError:
        return None
    if sha.returncode:
        return None
    return sha.stdout.strip() + ("+" if dirty.stdout.strip() else "")


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to min_lr_ratio * lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    min_lr = cfg.lr * cfg.min_lr_ratio
    return min_lr + 0.5 * (cfg.lr - min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, cfg: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    # Weight decay on matrices and embeddings only, not on biases and norm gains.
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, cfg.beta2), fused=fused)


def amp_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        if device.type != "cuda":
            name = "fp32"
        else:
            # Without the flag, GPUs older than Ampere (T4, V100) report bf16 as supported,
            # but it is emulated and several times slower than fp16.
            native = torch.cuda.is_bf16_supported(including_emulation=False)
            name = "bf16" if native else "fp16"
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def train(cfg: TrainConfig, stop_at: int | None = None) -> list[dict]:
    """Returns the logged records. stop_at ends the run early, as a timed out session would."""
    ddp = "RANK" in os.environ
    if ddp:
        cuda = torch.cuda.is_available()
        dist.init_process_group("nccl" if cuda else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device("cpu")
        if cuda:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, get_device(cfg.device)
    master = rank == 0
    dtype = amp_dtype(cfg.dtype, device)

    def amp():
        return torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)

    micro_tokens = cfg.batch_size * cfg.seq_len * world
    assert cfg.total_batch % micro_tokens == 0, "total_batch must be a multiple of B * T * world"
    accum = cfg.total_batch // micro_tokens

    data_dir = Path(cfg.data_dir)
    train_data = TokenShards(data_dir / "train", cfg.train_shards)
    val_data = TokenShards(data_dir / "val")
    loader = BatchLoader(train_data, cfg.batch_size, cfg.seq_len, rank, world, device)
    token_bytes = WikiTokenizer.from_file().token_bytes()

    torch.manual_seed(cfg.seed)
    arch = dict(
        seq_len=cfg.seq_len,
        pos=cfg.pos,
        norm=cfg.norm,
        bias=cfg.bias,
        mlp=cfg.mlp,
        n_kv_head=cfg.n_kv_head,
    )
    model = GPT.from_preset(cfg.preset, **arch).to(device)
    assert model.cfg.vocab_size == train_data.meta["vocab_size"]
    optimizer = make_optimizer(model, cfg, device)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    out = Path(cfg.out_dir) / cfg.run
    ckpt_path = out / "ckpt.pt"
    step = 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        # Fields added after the checkpoint was made take their default value.
        if {**asdict(TrainConfig()), **ckpt["train_config"]} != asdict(cfg):
            raise ValueError(f"{ckpt_path} was made with another config, pick a new --run")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        loader.load_state_dict(ckpt["loader"])
        step = ckpt["step"]

    raw = model
    if cfg.compile:
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    history = []

    def log(record: dict):
        history.append(record)
        if master:
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

    def save():
        state = {
            "model": raw.state_dict(),
            "config": asdict(raw.cfg),
            "train_config": asdict(cfg),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "loader": loader.state_dict(),
            "step": step,
        }
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(ckpt_path)  # never leave a half written checkpoint

    if master:
        out.mkdir(parents=True, exist_ok=True)
        n = raw.num_params()
        print(f"{cfg.run}: {n / 1e6:.1f}M params, {accum} micro steps of {micro_tokens} tokens")
        print(f"{device}, {dtype}, {cfg.max_steps * cfg.total_batch / 1e6:.0f}M tokens planned")
        if step:
            print(f"resumed at step {step}")
    # Runs made weeks apart are compared, so each (re)start records its code version.
    log({"step": step, "commit": git_commit()})

    t_last, step_last = time.perf_counter(), step
    while True:
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            with amp():
                res = evaluate(raw, val_data, token_bytes, cfg.batch_size, cfg.eval_tokens or None)
            raw.train()
            log({"step": step, "val_loss": res["loss"], "val_bpb": res["bpb"]})
            if master:
                print(f"step {step:5d} | val loss {res['loss']:.4f} | val bpb {res['bpb']:.4f}")
            t_last = time.perf_counter()  # do not count eval time in the throughput
        if step == cfg.max_steps or step == stop_at:
            break

        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = loader.next_batch()
            if ddp:
                # Gradients are averaged across devices only on the last micro step.
                model.require_backward_grad_sync = micro == accum - 1
            with amp():
                _, loss = model(x, y)
            loss = loss / accum
            loss_sum += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % cfg.log_every == 0 or step == cfg.max_steps:
            if ddp:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)
            loss_val = loss_sum.item()  # waits for the device
            now = time.perf_counter()
            tok_s = (step - step_last) * cfg.total_batch / (now - t_last)
            t_last, step_last = now, step
            norm = norm.item()
            log({"step": step, "loss": loss_val, "lr": lr, "grad_norm": norm, "tok_s": tok_s})
            if master:
                print(
                    f"step {step:5d} | loss {loss_val:.4f} | lr {lr:.2e} | "
                    f"norm {norm:.2f} | {tok_s / 1e3:.1f}k tok/s"
                )
        if master and (step % cfg.save_every == 0 or step == cfg.max_steps or step == stop_at):
            save()

    if ddp:
        dist.destroy_process_group()
    return history


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            kind = int if f.type == int | None else f.type
            parser.add_argument(flag, type=kind, default=f.default)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
