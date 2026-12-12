"""Causal rolling normalization for stateful EEG window sequences."""

from __future__ import annotations

import numpy as np


def causal_rolling_robust_normalize(
    windows: np.ndarray,
    window_seconds: float,
    step_seconds: float,
    buffer_seconds: float = 30.0,
    quantile: float = 0.95,
    eps: float = 1e-6,
    clip: float | None = 20.0,
) -> np.ndarray:
    """Normalize each window using only past/current windows from the sequence.

    windows shape is [T, samples, channels]. Adjacent windows overlap, so this
    deliberately approximates a raw rolling buffer by flattening the causal
    window bank. It is deployment-causal and close to the previous epoch_robust
    behavior, but it may duplicate overlapping samples in the scale estimate.
    """

    if windows.ndim != 3:
        raise ValueError(f"Expected [T, samples, channels] windows, got {windows.shape}")
    if len(windows) == 0:
        return windows.astype(np.float32, copy=False)

    history_windows = int((float(buffer_seconds) - float(window_seconds)) / float(step_seconds)) + 1
    history_windows = max(1, history_windows)
    out = np.empty_like(windows, dtype=np.float32)
    for idx in range(len(windows)):
        start = max(0, idx - history_windows + 1)
        flat = windows[start : idx + 1].reshape(-1, windows.shape[-1])
        center = np.nanmedian(flat, axis=0)
        scale = np.nanquantile(np.abs(flat - center), quantile, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > eps), scale, 1.0)
        normalized = (windows[idx] - center) / scale
        if clip is not None and clip > 0:
            normalized = np.clip(normalized, -float(clip), float(clip))
        out[idx] = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    return out
