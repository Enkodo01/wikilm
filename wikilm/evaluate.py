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


@torch.no_grad()
def evaluate(
    model: GPT,
    data: TokenShards,
    token_bytes: np.ndarray,
    batch_size: int = 8,
    max_tokens: int | None = None,
) -> dict:
    """Special tokens (0 bytes) are left out of both the loss and the byte count.

    Under torch.distributed each rank takes every world_size-th batch.
    """
    model.eval()
    device = model.tok_emb.weight.device
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    token_bytes = torch.as_tensor(token_bytes, device=device)
    nats, n_bytes, n_tokens = 0.0, 0, 0
    for i, (x, y) in enumerate(eval_windows(data, model.cfg.seq_len, batch_size, max_tokens)):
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
    if world > 1:
        totals = torch.tensor([nats, n_bytes, n_tokens], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        nats, n_bytes, n_tokens = totals[0].item(), int(totals[1]), int(totals[2])
    return {
        "loss": nats / n_tokens,
        "bpb": nats / (math.log(2) * n_bytes),
        "tokens": n_tokens,
        "bytes": n_bytes,
    }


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
        model = GPT.from_checkpoint(args.ckpt, device)
        token_bytes = WikiTokenizer.from_file().token_bytes()

    start = time.perf_counter()
    result = evaluate(model, data, token_bytes, args.batch_size, args.max_tokens)
    name = "gpt2" if args.gpt2 else str(args.ckpt)
    result = {"model": name, "split": args.split, **result}
    elapsed = time.perf_counter() - start
    print(json.dumps(result, indent=2))
    print(f"{result['tokens'] / elapsed:,.0f} tokens/s")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
