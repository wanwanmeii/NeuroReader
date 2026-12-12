from __future__ import annotations

import numpy as np


class TimeAwareRingBuffer:
    def __init__(self, max_seconds: float, expected_channels: int = 8, duplicate_policy: str = "last") -> None:
        self.max_seconds = float(max_seconds)
        self.expected_channels = int(expected_channels)
        if duplicate_policy not in {"first", "last"}:
            raise ValueError(f"unsupported duplicate policy: {duplicate_policy}")
        self.duplicate_policy = duplicate_policy
        self.times = np.empty((0,), dtype=np.float64)
        self.values = np.empty((0, self.expected_channels), dtype=np.float32)

    def append(self, chunk: np.ndarray, times: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32)
        times = np.asarray(times, dtype=np.float64).reshape(-1)
        if chunk.ndim != 2:
            raise ValueError(f"chunk must be 2D, got {chunk.shape}")
        if chunk.shape[0] == self.expected_channels and chunk.shape[1] == len(times):
            chunk = chunk.T
        elif chunk.shape[1] != self.expected_channels or chunk.shape[0] != len(times):
            raise ValueError(f"chunk/times shape mismatch: chunk={chunk.shape}, times={times.shape}")
        finite = np.isfinite(times) & np.all(np.isfinite(chunk), axis=1)
        if not finite.any():
            return
        times = times[finite]
        chunk = chunk[finite]
        order = np.argsort(times, kind="stable")
        times = times[order]
        chunk = chunk[order]
        self.times = np.concatenate([self.times, times])
        self.values = np.concatenate([self.values, chunk], axis=0)
        if self.duplicate_policy == "first":
            _, keep = np.unique(self.times, return_index=True)
        else:
            _, rev_idx = np.unique(self.times[::-1], return_index=True)
            keep = len(self.times) - 1 - rev_idx
            keep = np.sort(keep)
        self.times = self.times[keep]
        self.values = self.values[keep]
        self.trim()

    def trim(self) -> None:
        if len(self.times) == 0:
            return
        cutoff = self.times[-1] - self.max_seconds
        keep = self.times >= cutoff
        self.times = self.times[keep]
        self.values = self.values[keep]

    def latest_time(self) -> float | None:
        if len(self.times) == 0:
            return None
        return float(self.times[-1])

    def has_context(self, seconds: float) -> bool:
        if len(self.times) < 2:
            return False
        return (self.times[-1] - self.times[0]) >= float(seconds)

    def get_context(self, end_time: float, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        start = float(end_time) - float(seconds)
        mask = (self.times >= start) & (self.times <= float(end_time))
        return self.times[mask].copy(), self.values[mask].copy()
