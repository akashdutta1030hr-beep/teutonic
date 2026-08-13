"""Packed uint32 .npy shard loader with CUDA prefetch.

Matches the Teutonic eval shard format (1-D or 2-D uint32 token streams).
Each GPU draws a disjoint, shuffled view so experts see different tokens
and the subsequent merge gets real diversity rather than eight copies of
the same basin.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

log = logging.getLogger("train.data")


def discover_shards(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        return []
    shards = sorted(p for p in root.rglob("*.npy") if p.is_file())
    return shards


def _mmap_tokens(path: Path) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if arr.dtype != np.uint32:
        log.warning("shard %s dtype=%s — casting (this copies)", path, arr.dtype)
        arr = np.asarray(arr, dtype=np.uint32)
    return arr.reshape(-1)


class ShardStream:
    """Infinite iterator of (batch, seq_len) int64 token windows."""

    def __init__(
        self,
        shards: list[Path],
        seq_len: int,
        batch_size: int,
        seed: int,
        rank: int,
        world: int,
        vocab_size: int = 0,
        synthetic_tokens: int = 1_000_000,
    ):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed + 1009 * rank)
        self.rank = rank
        self.world = max(1, world)
        self._buffers: list[np.ndarray] = []
        if shards:
            # Round-robin shards across ranks, then shuffle locally.
            mine = [s for i, s in enumerate(shards) if i % self.world == rank]
            if not mine:
                mine = shards  # tiny corpus: all ranks share, different offsets
            for path in mine:
                try:
                    tokens = _mmap_tokens(path)
                except Exception as exc:
                    log.warning("skip shard %s (%s)", path, exc)
                    continue
                if tokens.size >= seq_len:
                    self._buffers.append(tokens)
            log.info("rank %d mapped %d shards / %d total", rank, len(self._buffers), len(shards))
        if not self._buffers:
            log.warning("rank %d: no usable shards — synthetic tokens (smoke/debug)", rank)
            n = max(synthetic_tokens, seq_len * batch_size * 8)
            vocab = vocab_size or 32000
            self._buffers = [self.rng.integers(0, vocab, size=n, dtype=np.uint32)]

        self._n_windows = [max(1, buf.size // seq_len) for buf in self._buffers]
        self._cursor = 0
        self._shard_i = 0
        self._order = [self.rng.permutation(n) for n in self._n_windows]

    def _next_window(self) -> np.ndarray:
        for _ in range(len(self._buffers)):
            si = self._shard_i
            order = self._order[si]
            if self._cursor >= len(order):
                self._order[si] = self.rng.permutation(self._n_windows[si])
                self._cursor = 0
                order = self._order[si]
            idx = int(order[self._cursor])
            self._cursor += 1
            self._shard_i = (self._shard_i + 1) % len(self._buffers)
            start = idx * self.seq_len
            window = self._buffers[si][start:start + self.seq_len]
            if window.size == self.seq_len:
                return window
        raise RuntimeError("token stream exhausted unexpectedly")

    def next_batch(self) -> torch.Tensor:
        rows = [self._next_window() for _ in range(self.batch_size)]
        stacked = np.stack(rows, axis=0)
        return torch.from_numpy(stacked.astype(np.int64, copy=False))

    def __iter__(self) -> Iterator[torch.Tensor]:
        while True:
            yield self.next_batch()


class CUDAPrefetcher:
    """Overlap H2D copies with compute via a dedicated CUDA stream."""

    def __init__(self, stream_src: ShardStream, device: torch.device):
        self.src = stream_src
        self.device = device
        self._use_cuda = device.type == "cuda"
        self._stream = torch.cuda.Stream(device=device) if self._use_cuda else None
        self._next: torch.Tensor | None = None
        self._preload()

    def _preload(self) -> None:
        batch = self.src.next_batch()
        if self._use_cuda:
            with torch.cuda.stream(self._stream):
                self._next = batch.pin_memory().to(self.device, non_blocking=True)
        else:
            self._next = batch.to(self.device)

    def next(self) -> torch.Tensor:
        if self._use_cuda:
            torch.cuda.current_stream(self.device).wait_stream(self._stream)
        batch = self._next
        self._preload()
        return batch  # type: ignore[return-value]


def estimate_tokens_per_step(batch_size: int, seq_len: int, accum: int) -> int:
    return batch_size * seq_len * accum


def steps_for_tokens(target_tokens: int, batch_size: int, seq_len: int, accum: int) -> int:
    per = estimate_tokens_per_step(batch_size, seq_len, accum)
    return max(1, math.ceil(target_tokens / per))
