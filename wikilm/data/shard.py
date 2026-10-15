"""Tokenize the cleaned splits into flat uint16 shards.

Each document is followed by <|eos|>. Documents are shuffled within each train
bucket, and buckets are random, so any prefix of the train shards is a uniform sample.

Output layout:
    tokens/{split}/{split}_XXXX.bin  raw uint16 tokens
    tokens/{split}/meta.json         shard list, token, document and byte counts
    tokens/{split}/doc_lengths.npy   tokens per document (eos included)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from wikilm.data import DATA_DIR, TOKENIZER_PATH
from wikilm.data.clean import split_groups
from wikilm.data.tokenizer import WikiTokenizer

DTYPE = np.uint16


class ShardWriter:
    def __init__(self, out_dir: Path, split: str, shard_tokens: int):
        self.out_dir, self.split, self.shard_tokens = out_dir, split, shard_tokens
        out_dir.mkdir(parents=True, exist_ok=True)
        self.buffer: list[np.ndarray] = []
        self.buffered = 0
        self.shards: list[dict] = []

    def add(self, tokens: np.ndarray):
        self.buffer.append(tokens)
        self.buffered += len(tokens)
        while self.buffered >= self.shard_tokens:
            flat = np.concatenate(self.buffer)
            self._write(flat[: self.shard_tokens])
            rest = flat[self.shard_tokens :]
            self.buffer, self.buffered = [rest], len(rest)

    def _write(self, tokens: np.ndarray):
        name = f"{self.split}_{len(self.shards):04d}.bin"
        tokens.astype(DTYPE).tofile(self.out_dir / name)
        self.shards.append({"file": name, "tokens": int(len(tokens))})

    def close(self):
        if self.buffered:
            self._write(np.concatenate(self.buffer))
        self.buffer, self.buffered = [], 0


def run_split(
    groups: list[list[Path]],
    tokenizer: WikiTokenizer,
    out_dir: Path,
    split: str,
    shard_tokens: int = 100_000_000,
    seed: int = 0,
    batch_docs: int = 4096,
) -> dict:
    assert tokenizer.vocab_size <= np.iinfo(DTYPE).max + 1
    rng = np.random.default_rng(seed)
    writer = ShardWriter(out_dir, split, shard_tokens)
    doc_lengths, n_bytes = [], 0
    eos = np.array([tokenizer.eos_id], dtype=DTYPE)

    for files in tqdm(groups, desc=split):
        texts = []
        for f in files:
            texts += pq.read_table(f, columns=["text"]).column("text").to_pylist()
        texts = [texts[i] for i in rng.permutation(len(texts))]
        for i in range(0, len(texts), batch_docs):
            batch = texts[i : i + batch_docs]
            n_bytes += sum(len(t.encode("utf-8")) for t in batch)
            for ids in tokenizer.encode_batch(batch):
                doc = np.concatenate([np.asarray(ids, dtype=DTYPE), eos])
                writer.add(doc)
                doc_lengths.append(len(doc))
    writer.close()

    meta = {
        "dtype": "uint16",
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "n_docs": len(doc_lengths),
        "n_tokens": int(sum(doc_lengths)),
        "n_bytes": n_bytes,
        "shards": writer.shards,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    np.save(out_dir / "doc_lengths.npy", np.asarray(doc_lengths, dtype=np.int32))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, default=DATA_DIR / "clean")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "tokens")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"])
    args = parser.parse_args()

    tok = WikiTokenizer.from_file(args.tokenizer)
    for split in args.splits:
        groups = split_groups(args.clean_dir, split)
        meta = run_split(groups, tok, args.out / split, split, args.shard_tokens)
        n_shards = len(meta["shards"])
        print(f"{split}: {meta['n_docs']:,} docs, {meta['n_tokens']:,} tokens, {n_shards} shards")


if __name__ == "__main__":
    main()
