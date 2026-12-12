from __future__ import annotations

import numpy as np

from .config import SeizureRuntimeConfig
from .result_types import QualityResult


def summarize_gaps(times: np.ndarray, source_fs: float, cfg: SeizureRuntimeConfig) -> dict[str, float]:
    if len(times) < 2:
        return {"gap_count": 0, "max_gap_ms": 0.0, "missing_duration_ms": 0.0}
    expected = 1.0 / float(source_fs)
    diffs = np.diff(np.sort(times))
    gaps = diffs[diffs > expected * 1.5]
    missing = np.maximum(gaps - expected, 0.0).sum() if len(gaps) else 0.0
    return {
        "gap_count": int(len(gaps)),
        "max_gap_ms": float(gaps.max() * 1000.0) if len(gaps) else 0.0,
        "missing_duration_ms": float(missing * 1000.0),
    }


def compute_quality(values_8ch: np.ndarray, times: np.ndarray, cfg: SeizureRuntimeConfig, source_fs: float | None = None) -> QualityResult:
    values = np.asarray(values_8ch, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 8:
        return QualityResult("bad", list(range(8)), {"error": f"bad shape {values.shape}"})
    source_fs = float(source_fs or cfg.source_fs)
    gap_features = summarize_gaps(np.asarray(times, dtype=float), source_fs, cfg)
    centered = values - np.nanmedian(values, axis=0, keepdims=True)
    std = np.nanstd(centered, axis=0)
    diffs = np.abs(np.diff(centered, axis=0)) if len(centered) > 1 else np.zeros_like(centered)
    flatline_ratio = np.mean(diffs <= cfg.flatline_abs_diff_uv, axis=0) if len(centered) > 1 else np.ones(centered.shape[1])
    clipping_ratio = np.mean(np.abs(centered) >= cfg.clipping_abs_uv, axis=0)
    max_abs = np.nanmax(np.abs(centered), axis=0)
    bad_channels = []
    for ch in range(min(8, values.shape[1])):
        if std[ch] <= cfg.bad_channel_std_uv:
            bad_channels.append(ch)
        elif flatline_ratio[ch] >= cfg.flatline_ratio_bad:
            bad_channels.append(ch)
        elif clipping_ratio[ch] >= cfg.clipping_ratio_bad:
            bad_channels.append(ch)
    eeg_bad = [ch for ch in bad_channels if 1 <= ch <= 6]
    state = "good"
    if gap_features["max_gap_ms"] > cfg.max_warn_gap_ms or gap_features["missing_duration_ms"] > cfg.max_bad_missing_ms_30s:
        state = "bad"
    elif gap_features["max_gap_ms"] > cfg.max_good_gap_ms:
        state = "warn"
    if len(eeg_bad) >= 2:
        state = "bad"
    elif len(eeg_bad) == 1 and state == "good":
        state = "warn"
    features = {
        **gap_features,
        "channel_std": std.astype(float).tolist(),
        "flatline_ratio": flatline_ratio.astype(float).tolist(),
        "clipping_ratio": clipping_ratio.astype(float).tolist(),
        "max_abs": max_abs.astype(float).tolist(),
        "bad_channel_count": len(bad_channels),
    }
    return QualityResult(state, bad_channels, features)
