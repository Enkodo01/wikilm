"""Memory-mapped access to tokenized shards."""

import json
from pathlib import Path

import numpy as np
import torch


class TokenShards:
    """A split seen as one long token array, backed by memmapped shard files.
    max_tokens keeps only the beginning of the split."""

    def __init__(
        self, split_dir: Path, max_shards: int | None = None, max_tokens: int | None = None
    ):
        self.meta = json.loads((Path(split_dir) / "meta.json").read_text())
        dtype = self.meta["dtype"]
        shards = self.meta["shards"][:max_shards]
        self.arrays = [np.memmap(Path(split_dir) / s["file"], dtype, mode="r") for s in shards]
        self.offsets = np.cumsum([0] + [len(a) for a in self.arrays])
        self.length = int(self.offsets[-1])
        if max_tokens is not None:
            self.length = min(self.length, max_tokens)

    def __len__(self) -> int:
        return self.length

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


class BatchLoader:
    """Contiguous (x, y) training batches, read in order and wrapped at the end of the split.

    At every step the ranks read adjacent slices, so together they cover the
    data once per epoch. The position is the only state needed to resume.
    """

    def __init__(
        self,
        data: TokenShards,
        batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ):
        self.data, self.B, self.T = data, batch_size, seq_len
        self.rank, self.world_size = rank, world_size
        self.device = torch.device(device)
        assert len(data) > batch_size * seq_len * world_size, "split smaller than one step"
        self.pos, self.epoch = 0, 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.B * self.T
        if self.pos + n * self.world_size + 1 > len(self.data):
            self.pos, self.epoch = 0, self.epoch + 1
        buf = self.data.read(self.pos + self.rank * n, n + 1)  # +1 for the last target
        self.pos += n * self.world_size
        buf = torch.from_numpy(buf.astype(np.int64))
        if self.device.type == "cuda":
            buf = buf.pin_memory()
        buf = buf.to(self.device, non_blocking=True)
        return buf[:-1].view(self.B, self.T), buf[1:].view(self.B, self.T)

    def state_dict(self) -> dict:
        return {"pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, state: dict):
        self.pos, self.epoch = state["pos"], state["epoch"]
