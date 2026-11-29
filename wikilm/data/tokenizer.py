"""Train and load the byte-level BPE tokenizer."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from wikilm.data import DATA_DIR, TOKENIZER_PATH
from wikilm.data.clean import split_groups

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|mask|>"]
# GPT-4 (cl100k) pre-tokenization pattern.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def train_tokenizer(texts: Iterator[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


class WikiTokenizer:
    def __init__(self, tok: Tokenizer, eos_token: str = "<|eos|>"):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        self.bos_id, self.mask_id = tok.token_to_id("<|bos|>"), tok.token_to_id("<|mask|>")
        self.eos_id = tok.token_to_id(eos_token)

    @classmethod
    def from_file(cls, path: Path = TOKENIZER_PATH) -> "WikiTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def token_bytes(self) -> np.ndarray:
        """UTF-8 byte length of each token, 0 for special tokens. Used for bits-per-byte."""
        lengths = np.zeros(self.vocab_size, dtype=np.int32)
        specials = {t.content for t in self.tok.get_added_tokens_decoder().values()}
        for i in range(self.vocab_size):
            t = self.tok.id_to_token(i)
            # Byte-level BPE maps each byte to one printable character.
            lengths[i] = 0 if t in specials else len(t)
        return lengths


def iter_texts(files: list[Path], max_bytes: int) -> Iterator[str]:
    total = 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=1024):
            for text in batch.column("text").to_pylist():
                yield text
                total += len(text.encode("utf-8"))
                if total >= max_bytes:
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, default=DATA_DIR / "clean")
    parser.add_argument("--out", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--max-gb", type=float, default=2.0)
    args = parser.parse_args()

    # Train buckets are already a random sample of articles, so take them in order.
    files = [f for group in split_groups(args.clean_dir, "train") for f in group]
    tok = train_tokenizer(iter_texts(files, int(args.max_gb * 1e9)), args.vocab_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out))
    print(f"saved {tok.get_vocab_size()} tokens to {args.out}")


if __name__ == "__main__":
    main()
