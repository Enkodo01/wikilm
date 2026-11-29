"""Build a Kaggle dataset folder with a train subset, the val split and the tokenizer.

Files are hard links, so no extra disk space is used. Upload the folder through
the Kaggle website, or with the CLI when --user is given:
    kaggle datasets create -p data/kaggle/wikilm-1b
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from wikilm.data import DATA_DIR, TOKENIZER_PATH


def link_split(src: Path, dst: Path, max_shards: int | None = None):
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "meta.json").read_text())
    if max_shards is not None and max_shards < len(meta["shards"]):
        meta["shards"] = meta["shards"][:max_shards]
        meta["n_tokens"] = sum(s["tokens"] for s in meta["shards"])
        # Doc and byte counts are no longer exact for a partial split.
        meta["subset_of"] = {"n_docs": meta.pop("n_docs"), "n_bytes": meta.pop("n_bytes")}
    for s in meta["shards"]:
        target = dst / s["file"]
        if not target.exists():
            os.link(src / s["file"], target)
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", help="Kaggle username, only needed for the CLI upload")
    parser.add_argument("--train-shards", type=int, default=10)
    parser.add_argument("--tokens-dir", type=Path, default=DATA_DIR / "tokens")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "kaggle" / "wikilm-1b")
    args = parser.parse_args()

    link_split(args.tokens_dir / "train", args.out / "train", args.train_shards)
    link_split(args.tokens_dir / "val", args.out / "val")
    shutil.copy(TOKENIZER_PATH, args.out / TOKENIZER_PATH.name)
    if args.user:
        metadata = {
            "title": "wikilm English Wikipedia tokens (1B subset)",
            "id": f"{args.user}/wikilm-1b",
            "licenses": [{"name": "CC-BY-SA-4.0"}],
        }
        (args.out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"ready: {args.out}")


if __name__ == "__main__":
    main()
