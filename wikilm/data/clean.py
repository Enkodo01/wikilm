"""Clean, filter, deduplicate and split the raw dump.

Each worker cleans one raw file and writes its own part files, so memory stays bounded.
Exact duplicates are then removed in a second pass that only reads hashes.

Output layout:
    clean/train/bucket_XXX/part_YYYYY.parquet  (articles assigned to random buckets)
    clean/val/part_YYYYY.parquet
    clean/test/part_YYYYY.parquet
    clean/stats.json
"""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from wikilm.data import DATA_DIR
from wikilm.data.download import DUMP

# Trailing sections with little prose. Everything after the first one is dropped,
# which also removes the category list at the end of each article.
TAIL_SECTIONS = {
    "See also", "Notes", "Footnotes", "References", "Citations", "Sources", "Bibliography",
    "Further reading", "External links", "Notes and references", "References and notes",
    "Works cited", "Sister projects",
}  # fmt: skip
MIN_CHARS = 500
SPLIT_MOD = 1000
VAL_SLOTS = 3  # 0.3%
TEST_SLOTS = 3  # 0.3%
NUM_BUCKETS = 64
ROWS_PER_FILE = 1_000_000  # src = file_index * ROWS_PER_FILE + row, gives a global order

# Leftovers of stripped pronunciation templates: "Aarau (, ) is", "(,; 19 January 1945".
EMPTY_PARENS = re.compile(r"\s*\([\s,;]*\)")
LEADING_PAREN_PUNCT = re.compile(r"\((?:\s*[,;])+\s*")
MULTI_SPACE = re.compile(r"[ \t]{2,}")
SPACE_BEFORE_PUNCT = re.compile(r" +([,.;:])")
MULTI_NEWLINE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line in TAIL_SECTIONS:
            break
        lines.append(line)
    text = "\n".join(lines)
    text = EMPTY_PARENS.sub("", text)
    text = LEADING_PAREN_PUNCT.sub("(", text)
    text = MULTI_SPACE.sub(" ", text)
    text = SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def is_disambiguation(title: str, text: str) -> bool:
    return "(disambiguation)" in title or "may refer to:" in text[:300]


def _hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def assign_split(article_id: str) -> str:
    slot = _hash(article_id) % SPLIT_MOD
    if slot < VAL_SLOTS:
        return "val"
    if slot < VAL_SLOTS + TEST_SLOTS:
        return "test"
    return "train"


def assign_bucket(article_id: str, num_buckets: int = NUM_BUCKETS) -> int:
    return (_hash(article_id) // SPLIT_MOD) % num_buckets


def target_dir(article_id: str, num_buckets: int) -> str:
    split = assign_split(article_id)
    if split != "train":
        return split
    return f"train/bucket_{assign_bucket(article_id, num_buckets):03d}"


def process_file(task: tuple[int, Path], out_dir: Path, num_buckets: int) -> Counter:
    file_index, path = task
    counts = Counter()
    rows: dict[str, list] = {}
    columns = ["id", "title", "text"]
    batches = pq.ParquetFile(path).iter_batches(columns=columns, batch_size=10_000)
    articles = (row for b in batches for row in zip(*b.to_pydict().values(), strict=True))
    for row, (id_, title, text) in enumerate(articles):
        counts["raw"] += 1
        if is_disambiguation(title, text):
            counts["disambiguation"] += 1
            continue
        text = clean_text(text)
        if len(text) < MIN_CHARS:
            counts["too_short"] += 1
            continue
        src = file_index * ROWS_PER_FILE + row
        rows.setdefault(target_dir(id_, num_buckets), []).append(
            (id_, title, text, _hash(text), src)
        )

    for target, kept in rows.items():
        ids, titles, texts, hashes, srcs = zip(*kept, strict=True)
        part = pa.table({
            "id": ids,
            "title": titles,
            "text": texts,
            "hash": pa.array(hashes, pa.uint64()),
            "src": pa.array(srcs, pa.int64()),
        })  # fmt: skip
        dest = out_dir / target / f"part_{file_index:05d}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(part, dest, compression="zstd")
    return counts


def deduplicate(out_dir: Path) -> int:
    """Drop exact duplicates, keeping the first occurrence in dump order."""
    parts = sorted(out_dir.glob("**/part_*.parquet"))
    hashes, srcs, part_ids = [], [], []
    for i, p in enumerate(parts):
        t = pq.read_table(p, columns=["hash", "src"])
        hashes.append(t.column("hash").to_numpy())
        srcs.append(t.column("src").to_numpy())
        part_ids.append(np.full(len(t), i, dtype=np.int32))
    hashes, srcs, part_ids = map(np.concatenate, (hashes, srcs, part_ids))

    order = np.argsort(srcs, kind="stable")
    _, first = np.unique(hashes[order], return_index=True)
    drop = np.ones(len(order), dtype=bool)
    drop[order[first]] = False

    for i in np.unique(part_ids[drop]):
        drop_src = pa.array(srcs[drop & (part_ids == i)])
        t = pq.read_table(parts[i])
        keep = pc.invert(pc.is_in(t["src"], drop_src))
        pq.write_table(t.filter(keep), parts[i], compression="zstd")
    return int(drop.sum())


def count_kept(out_dir: Path) -> Counter:
    counts = Counter()
    for p in out_dir.glob("**/part_*.parquet"):
        split = p.relative_to(out_dir).parts[0]
        counts[f"kept_{split}"] += pq.ParquetFile(p).metadata.num_rows
    return counts


def split_groups(clean_dir: Path, split: str) -> list[list[Path]]:
    """Files of a split, grouped by train bucket. Val and test are a single group."""
    if split == "train":
        buckets = sorted(p for p in (clean_dir / "train").iterdir() if p.is_dir())
        return [sorted(b.glob("part_*.parquet")) for b in buckets]
    return [sorted((clean_dir / split).glob("part_*.parquet"))]


def run(raw_files: list[Path], out_dir: Path, workers: int = 4, num_buckets: int = NUM_BUCKETS):
    worker = partial(process_file, out_dir=out_dir, num_buckets=num_buckets)
    counts = Counter()
    with Pool(workers, maxtasksperchild=4) as pool:
        tasks = list(enumerate(raw_files))
        for file_counts in tqdm(pool.imap_unordered(worker, tasks), total=len(tasks)):
            counts.update(file_counts)
    counts["duplicate"] = deduplicate(out_dir)
    counts.update(count_kept(out_dir))

    stats = dict(sorted(counts.items()))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw" / DUMP)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "clean")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    files = sorted(args.raw_dir.glob("*.parquet"))
    print(json.dumps(run(files, args.out, args.workers), indent=2))


if __name__ == "__main__":
    main()
