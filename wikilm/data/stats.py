"""Summarize the dataset after cleaning and tokenization."""

import argparse
import json
from pathlib import Path

import numpy as np

from wikilm.data import DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[2]


def compute(data_dir: Path) -> dict:
    stats = {"cleaning": json.loads((data_dir / "clean" / "stats.json").read_text())}
    for split in ("train", "val", "test"):
        split_dir = data_dir / "tokens" / split
        meta = json.loads((split_dir / "meta.json").read_text())
        lengths = np.load(split_dir / "doc_lengths.npy")
        text_tokens = meta["n_tokens"] - meta["n_docs"]  # without eos
        long_docs = lengths > 1024
        percentiles = np.percentile(lengths, [10, 50, 90, 99]).astype(int).tolist()
        stats[split] = {
            "docs": meta["n_docs"],
            "tokens": meta["n_tokens"],
            "bytes": meta["n_bytes"],
            "shards": len(meta["shards"]),
            "bytes_per_token": round(meta["n_bytes"] / text_tokens, 3),
            "doc_tokens_p10_p50_p90_p99": percentiles,
            "docs_over_1024_tokens": round(float(long_docs.mean()), 3),
            "tokens_in_docs_over_1024": round(float(lengths[long_docs].sum() / lengths.sum()), 3),
        }
    return stats


def to_markdown(stats: dict) -> str:
    c = stats["cleaning"]
    rows = [
        "| | Articles |",
        "|---|---:|",
        f"| Raw dump | {c['raw']:,} |",
        f"| Disambiguation pages | -{c.get('disambiguation', 0):,} |",
        f"| Shorter than 500 chars | -{c.get('too_short', 0):,} |",
        f"| Exact duplicates | -{c.get('duplicate', 0):,} |",
        "",
        "| Split | Articles | Tokens | Bytes/token | Median doc tokens |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        s = stats[split]
        rows.append(
            f"| {split} | {s['docs']:,} | {s['tokens']:,} | {s['bytes_per_token']} "
            f"| {s['doc_tokens_p10_p50_p90_p99'][1]} |"
        )
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "data_stats.json")
    args = parser.parse_args()
    stats = compute(args.data_dir)
    args.out.write_text(json.dumps(stats, indent=2))
    print(to_markdown(stats))


if __name__ == "__main__":
    main()
