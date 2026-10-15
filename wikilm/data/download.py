"""Download the English Wikipedia dump from the Hugging Face Hub."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from wikilm.data import DATA_DIR

REPO_ID = "wikimedia/wikipedia"
DUMP = "20231101.en"
NUM_FILES = 41


def download(out_dir: Path, max_files: int | None = None) -> list[Path]:
    n = NUM_FILES if max_files is None else min(max_files, NUM_FILES)
    patterns = [f"{DUMP}/train-{i:05d}-of-{NUM_FILES:05d}.parquet" for i in range(n)]
    snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=patterns, local_dir=out_dir)
    return sorted((out_dir / DUMP).glob("*.parquet"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "raw")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    files = download(args.out, args.max_files)
    print(f"{len(files)} files in {args.out / DUMP}")


if __name__ == "__main__":
    main()
