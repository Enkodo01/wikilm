"""Memory-mapped access to tokenized shards."""

import json
from pathlib import Path

import numpy as np


class TokenShards:
    """A split seen as one long token array, backed by memmapped shard files."""

    def __init__(self, split_dir: Path, max_shards: int | None = None):
        self.meta = json.loads((Path(split_dir) / "meta.json").read_text())
        dtype = self.meta["dtype"]
        shards = self.meta["shards"][:max_shards]
        self.arrays = [np.memmap(Path(split_dir) / s["file"], dtype, mode="r") for s in shards]
        self.offsets = np.cumsum([0] + [len(a) for a in self.arrays])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def read(self, start: int, length: int) -> np.ndarray:
        if start < 0 or start + length > len(self):
            raise IndexError(f"range [{start}, {start + length}) out of bounds for {len(self)}")
        out = []
        i = int(np.searchsorted(self.offsets, start, side="right")) - 1
        while length > 0:
            local = start - self.offsets[i]
            chunk = self.arrays[i][local : local + length]
            out.append(chunk)
            start += len(chunk)
            length -= len(chunk)
            i += 1
        return np.concatenate(out) if len(out) > 1 else np.array(out[0])
