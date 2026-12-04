"""Bits-per-byte of a model on a held-out split.

Loss per token depends on the tokenizer, so models with different vocabularies
are compared on the total loss divided by the number of UTF-8 bytes it covers.
"""

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from wikilm.data import DATA_DIR
from wikilm.data.loader import TokenShards
from wikilm.data.tokenizer import WikiTokenizer
from wikilm.model import GPT
from wikilm.utils import get_device


def eval_windows(
    data: TokenShards, seq_len: int, batch_size: int, max_tokens: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Non-overlapping windows where every token is a target exactly once.

    The split is read as if it started with eos, so the first document is
    predicted the same way as all the others.
    """
    n = len(data) if max_tokens is None else min(max_tokens, len(data))
    eos = data.meta["eos_id"]
    full = n // seq_len
    for w in range(0, full, batch_size):
        b = min(batch_size, full - w)
        start = w * seq_len
        if start == 0:
            buf = np.concatenate([[eos], data.read(0, b * seq_len)])
        else:
            buf = data.read(start - 1, b * seq_len + 1)
        yield buf[:-1].reshape(b, seq_len), buf[1:].reshape(b, seq_len)
    tail = n - full * seq_len
    if tail:
        start = full * seq_len
        if start == 0:
            buf = np.concatenate([[eos], data.read(0, tail)])
        else:
            buf = data.read(start - 1, tail + 1)
        yield buf[None, :-1], buf[None, 1:]


def doc_positions(tokens: np.ndarray, eos: int) -> np.ndarray:
    """For each token, how many tokens of its document come before it. The stream is read
    as if it started with eos, and an eos belongs to the document it ends."""
    idx = np.arange(len(tokens))
    # Index of the last eos strictly before each token, -1 before the first one.
    last = np.maximum.accumulate(np.where(tokens == eos, idx, -1))
    before = np.concatenate([[-1], last[:-1]])
    return idx - before - 1


POSITION_EDGES = (0, 128, 256, 512, 1024, 1536, 2048, 3072, 4096)


@torch.no_grad()
def evaluate(
    model: GPT,
    data: TokenShards,
    token_bytes: np.ndarray,
    batch_size: int = 8,
    max_tokens: int | None = None,
    by_position: bool = False,
) -> dict:
    """Special tokens (0 bytes) are left out of both the loss and the byte count.

    by_position also splits the loss by the position of each token in its document,
    in the buckets of POSITION_EDGES, to see how much a longer context helps.
    Under torch.distributed each rank takes every world_size-th batch.
    """
    model.eval()
    device = model.tok_emb.weight.device
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    token_bytes = torch.as_tensor(token_bytes, device=device)
    nats, n_bytes, n_tokens = 0.0, 0, 0
    n = len(data) if max_tokens is None else min(max_tokens, len(data))
    if by_position:
        assert world == 1, "by_position runs on one device"
        positions = doc_positions(data.read(0, n), data.meta["eos_id"])
        bucket = np.searchsorted(POSITION_EDGES, positions, side="right") - 1
        # Summed on the CPU in float64, which MPS does not have.
        bucket_nats = np.zeros(len(POSITION_EDGES))
        bucket_tokens = np.zeros(len(POSITION_EDGES), dtype=np.int64)
    seen = 0  # targets are the split in order, starting at token 0
    for i, (x, y) in enumerate(eval_windows(data, model.cfg.seq_len, batch_size, max_tokens)):
        start, seen = seen, seen + y.size
        if i % world != rank:
            continue
        x = torch.from_numpy(x.astype(np.int64)).to(device)
        y = torch.from_numpy(y.astype(np.int64)).to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none")
        nb = token_bytes[y.flatten()]
        keep = nb > 0
        nats += loss[keep].sum().item()
        n_bytes += nb.sum().item()
        n_tokens += keep.sum().item()
        if by_position:
            kept = keep.cpu().numpy()
            b = bucket[start:seen][kept]
            np.add.at(bucket_nats, b, loss[keep].cpu().double().numpy())
            np.add.at(bucket_tokens, b, 1)
    if world > 1:
        totals = torch.tensor([nats, n_bytes, n_tokens], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        nats, n_bytes, n_tokens = totals[0].item(), int(totals[1]), int(totals[2])
    result = {
        "loss": nats / n_tokens,
        "bpb": nats / (math.log(2) * n_bytes),
        "tokens": n_tokens,
        "bytes": n_bytes,
    }
    if by_position:
        ends = [*POSITION_EDGES[1:], None]
        result["by_position"] = [
            {"from": lo, "to": hi, "loss": s / c if c else None, "tokens": int(c)}
            for lo, hi, s, c in zip(POSITION_EDGES, ends, bucket_nats, bucket_tokens, strict=True)
        ]
    return result


def gpt2_tokens(split: str) -> TokenShards:
    """The split tokenized with the GPT-2 vocabulary, built on first use."""
    from wikilm.data.clean import split_groups
    from wikilm.data.shard import run_split
    from wikilm.model.hf import load_gpt2_tokenizer

    out = DATA_DIR / "tokens_gpt2" / split
    if not (out / "meta.json").exists():
        groups = split_groups(DATA_DIR / "clean", split)
        run_split(groups, load_gpt2_tokenizer(), out, split)
    return TokenShards(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", type=Path, help="checkpoint written by wikilm.train")
    source.add_argument("--gpt2", action="store_true", help="the original OpenAI GPT-2")
    parser.add_argument("--split", default="val")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR / "tokens")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None, help="window length, rope models")
    parser.add_argument("--by-position", action="store_true", help="loss by position in document")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None, help="write the result as json")
    args = parser.parse_args()

    device = get_device(args.device)
    if args.gpt2:
        from wikilm.model.hf import load_gpt2, load_gpt2_tokenizer

        data = gpt2_tokens(args.split)
        model = load_gpt2().to(device)
        token_bytes = load_gpt2_tokenizer().token_bytes()
    else:
        data = TokenShards(args.data_dir / args.split)
        overrides = {"seq_len": args.seq_len} if args.seq_len else {}
        model = GPT.from_checkpoint(args.ckpt, device, **overrides)
        token_bytes = WikiTokenizer.from_file().token_bytes()

    start = time.perf_counter()
    result = evaluate(model, data, token_bytes, args.batch_size, args.max_tokens, args.by_position)
    name = "gpt2" if args.gpt2 else str(args.ckpt)
    result = {"model": name, "split": args.split, **result}
    elapsed = time.perf_counter() - start
    print(json.dumps(result, indent=2))
    print(f"{result['tokens'] / elapsed:,.0f} tokens/s")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
