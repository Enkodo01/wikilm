"""End to end: fake raw dump -> clean -> tokenizer -> shards -> reader."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wikilm.data import clean, shard
from wikilm.data.loader import TokenShards
from wikilm.data.tokenizer import WikiTokenizer, iter_texts, train_tokenizer


def make_article(i: int) -> str:
    return f"Article {i} is about topic number {i}. " * 20 + "\n\nReferences\n\nCategory"


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    ids = [str(i) for i in range(3000)]
    texts = [make_article(i) for i in range(3000)]
    titles = [f"T{i}" for i in range(3000)]
    texts[10] = "Too short."
    texts[11] = "X may refer to:\n\n" + "y " * 300
    texts[12] = texts[13]  # duplicate
    raw = root / "raw.parquet"
    pq.write_table(pa.table({"id": ids, "title": titles, "text": texts}), raw)

    stats = clean.run([raw], root / "clean", workers=1, num_buckets=4)
    groups = clean.split_groups(root / "clean", "train")
    train_files = [f for g in groups for f in g]
    tok = WikiTokenizer(train_tokenizer(iter_texts(train_files, 10**9), vocab_size=500))
    metas = {}
    for split in ("train", "val"):
        groups = clean.split_groups(root / "clean", split)
        out = root / "tokens" / split
        metas[split] = shard.run_split(groups, tok, out, split, shard_tokens=50_000)
    return root, stats, tok, metas


def test_clean_counts(pipeline):
    _, stats, _, _ = pipeline
    assert stats["raw"] == 3000
    assert stats["too_short"] == 1
    assert stats["disambiguation"] == 1
    assert stats["duplicate"] == 1
    assert stats["kept_train"] + stats["kept_val"] + stats["kept_test"] == 2997


def test_splits_are_disjoint(pipeline):
    root, *_ = pipeline

    def ids(split):
        files = [f for g in clean.split_groups(root / "clean", split) for f in g]
        return {i for f in files for i in pq.read_table(f).column("id").to_pylist()}

    val, train = ids("val"), ids("train")
    assert val and train and not (val & train)


def test_shards_roundtrip(pipeline):
    root, _, tok, metas = pipeline
    meta = metas["train"]
    assert len(meta["shards"]) > 1
    data = TokenShards(root / "tokens" / "train")
    assert len(data) == meta["n_tokens"]
    tokens = data.read(0, len(data))
    assert (tokens == tok.eos_id).sum() == meta["n_docs"]

    docs = tok.decode(tokens.tolist()).split("<|eos|>")[:-1]
    assert len(docs) == meta["n_docs"]
    assert all(d.startswith("Article ") and "References" not in d for d in docs)
    assert sum(len(d.encode("utf-8")) for d in docs) == meta["n_bytes"]


def test_read_across_shard_boundary(pipeline):
    root, _, _, metas = pipeline
    data = TokenShards(root / "tokens" / "train")
    boundary = metas["train"]["shards"][0]["tokens"]
    window = data.read(boundary - 5, 10)
    assert np.array_equal(window, data.read(0, len(data))[boundary - 5 : boundary + 5])
    with pytest.raises(IndexError):
        data.read(len(data) - 1, 2)


def test_meta_written(pipeline):
    root, *_ = pipeline
    meta = json.loads((root / "tokens" / "val" / "meta.json").read_text())
    assert meta["dtype"] == "uint16" and meta["vocab_size"] == 500
