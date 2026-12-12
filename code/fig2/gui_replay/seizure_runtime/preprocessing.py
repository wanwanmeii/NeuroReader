from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from scipy import signal

from .config import SeizureRuntimeConfig
from .qc_gate import compute_quality


def notch_frequencies(fs: float, cfg: SeizureRuntimeConfig) -> list[float]:
    """Return notch frequencies for the configured runtime profile."""
    nyquist = float(fs) / 2.0
    mode = str(cfg.notch_mode).lower()
    if mode == "harmonics":
        return [float(freq) for freq in np.arange(cfg.notch_base_hz, nyquist, cfg.notch_base_hz)]
    if mode == "base50":
        return [float(cfg.notch_base_hz)] if float(cfg.notch_base_hz) < nyquist else []
    raise ValueError(f"unsupported seizure runtime notch_mode: {cfg.notch_mode}")


def regularize_to_grid(times: np.ndarray, values: np.ndarray, fs: float, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(times):
        raise ValueError(f"values/times mismatch: {values.shape}, {times.shape}")
    finite = np.isfinite(times) & np.all(np.isfinite(values), axis=1)
    times = times[finite]
    values = values[finite]
    if len(times) < 2:
        raise ValueError("not enough valid samples for regularization")
    order = np.argsort(times, kind="stable")
    times = times[order]
    values = values[order]
    unique_times, unique_idx = np.unique(times, return_index=True)
    values = values[unique_idx]
    grid = np.arange(float(start_s), float(end_s), 1.0 / float(fs), dtype=np.float64)
    if len(grid) == 0:
        raise ValueError("empty regularization grid")
    output = np.empty((len(grid), values.shape[1]), dtype=np.float32)
    for ch in range(values.shape[1]):
        output[:, ch] = np.interp(grid, unique_times, values[:, ch]).astype(np.float32)
    return grid, output


class IncrementalRegularizer:
    """Maintain a regular source-FS grid so realtime inference avoids rebuilding 30 s.

    The fallback ``full_context`` path calls ``regularize_to_grid`` on the full
    raw context at every inference step. This cache does one full rebuild at
    warm-up, then appends only the newly arrived time range. The scientific
    semantics stay the same: irregular raw samples are still mapped onto the
    same source-FS regular grid before filtering and model input construction.
    """

    def __init__(self, fs: float, context_seconds: float, expected_channels: int = 8) -> None:
        self.fs = float(fs)
        self.context_seconds = float(context_seconds)
        self.expected_channels = int(expected_channels)
        self.grid = np.empty((0,), dtype=np.float64)
        self.values = np.empty((0, self.expected_channels), dtype=np.float32)
        self.next_time: float | None = None

    def reset(self) -> None:
        self.grid = np.empty((0,), dtype=np.float64)
        self.values = np.empty((0, self.expected_channels), dtype=np.float32)
        self.next_time = None

    def _full_rebuild(self, raw_times: np.ndarray, raw_values: np.ndarray, start_s: float, end_s: float, reason: str) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        self.grid, self.values = regularize_to_grid(raw_times, raw_values, self.fs, start_s, end_s)
        self.next_time = float(start_s) + len(self.grid) / self.fs
        return self.grid, self.values, {
            "regularization_cache_action": "full_rebuild",
            "regularization_cache_reason": reason,
            "regularization_appended_samples": int(len(self.grid)),
            "regularization_cached_samples": int(len(self.grid)),
        }

    def _local_raw_slice(self, raw_times: np.ndarray, raw_values: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray]:
        raw_times = np.asarray(raw_times, dtype=np.float64).reshape(-1)
        raw_values = np.asarray(raw_values, dtype=np.float32)
        if raw_times.ndim != 1 or raw_values.ndim != 2 or len(raw_times) != raw_values.shape[0]:
            raise ValueError(f"raw time/value mismatch: {raw_times.shape}, {raw_values.shape}")
        left = int(np.searchsorted(raw_times, float(start_s), side="left")) - 1
        right = int(np.searchsorted(raw_times, float(end_s), side="right"))
        left = max(0, left)
        right = min(len(raw_times), max(right, left + 2))
        return raw_times[left:right], raw_values[left:right]

    def regularize(self, raw_times: np.ndarray, raw_values: np.ndarray, start_s: float, end_s: float) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        start_s = float(start_s)
        end_s = float(end_s)
        expected_len = int(round((end_s - start_s) * self.fs))
        if expected_len <= 0:
            raise ValueError(f"invalid regularization interval: {start_s}-{end_s}")

        step = 1.0 / self.fs
        if self.next_time is None or len(self.grid) == 0:
            return self._full_rebuild(raw_times, raw_values, start_s, end_s, "empty_cache")
        if end_s < self.next_time - step:
            return self._full_rebuild(raw_times, raw_values, start_s, end_s, "time_moved_backward")
        if start_s > self.next_time + step:
            return self._full_rebuild(raw_times, raw_values, start_s, end_s, "cache_does_not_overlap_requested_context")

        keep = self.grid >= (start_s - step * 0.25)
        self.grid = self.grid[keep]
        self.values = self.values[keep]

        append_start = max(float(self.next_time), start_s)
        appended = 0
        action = "cache_hit"
        if append_start < end_s - step * 0.5:
            local_times, local_values = self._local_raw_slice(raw_times, raw_values, append_start, end_s)
            if len(local_times) < 2:
                return self._full_rebuild(raw_times, raw_values, start_s, end_s, "not_enough_local_raw_samples")
            new_grid, new_values = regularize_to_grid(local_times, local_values, self.fs, append_start, end_s)
            appended = int(len(new_grid))
            if appended:
                self.grid = np.concatenate([self.grid, new_grid])
                self.values = np.concatenate([self.values, new_values], axis=0)
                self.next_time = float(append_start) + appended / self.fs
                action = "incremental_append"

        keep = (self.grid >= start_s - step * 0.25) & (self.grid < end_s - step * 0.25)
        self.grid = self.grid[keep]
        self.values = self.values[keep]

        if len(self.grid) != expected_len:
            return self._full_rebuild(raw_times, raw_values, start_s, end_s, f"cached_length_{len(self.grid)}_expected_{expected_len}")
        return self.grid, self.values, {
            "regularization_cache_action": action,
            "regularization_cache_reason": "",
            "regularization_appended_samples": appended,
            "regularization_cached_samples": int(len(self.grid)),
        }


def filter_raw_8ch_rolling_filtfilt(values: np.ndarray, fs: float, cfg: SeizureRuntimeConfig) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    if len(x) < max(32, int(fs * 2)):
        return x.astype(np.float32)
    sos = signal.butter(4, cfg.highpass_hz, btype="highpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=0)
    for freq in notch_frequencies(fs, cfg):
        b, a = signal.iirnotch(float(freq), cfg.notch_q, fs)
        y = signal.filtfilt(b, a, y, axis=0, method="gust")
    return y.astype(np.float32)


def filter_raw_8ch_causal_iir(values: np.ndarray, fs: float, cfg: SeizureRuntimeConfig) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    if len(x) < max(32, int(fs * 2)):
        return x.astype(np.float32)
    sos = signal.butter(4, cfg.highpass_hz, btype="highpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, x, axis=0)
    for freq in notch_frequencies(fs, cfg):
        b, a = signal.iirnotch(float(freq), cfg.notch_q, fs)
        y = signal.lfilter(b, a, y, axis=0)
    return y.astype(np.float32)


def filter_raw_8ch(values: np.ndarray, fs: float, cfg: SeizureRuntimeConfig) -> np.ndarray:
    mode = str(cfg.filter_mode).lower()
    if mode == "rolling_filtfilt":
        return filter_raw_8ch_rolling_filtfilt(values, fs, cfg)
    if mode == "causal_iir":
        return filter_raw_8ch_causal_iir(values, fs, cfg)
    raise ValueError(f"unsupported seizure runtime filter_mode: {cfg.filter_mode}")


def split_training_channels(raw_8ch: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_8ch, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 8:
        raise ValueError(f"expected raw shape [samples,8], got {raw.shape}")
    eeg = raw[:, 1:7]
    emg_diff = raw[:, [0]] - raw[:, [7]]
    return np.concatenate([eeg, emg_diff], axis=1).astype(np.float32)


def resample_training_channels(values_7ch: np.ndarray, source_fs: float, target_fs: float) -> np.ndarray:
    if math.isclose(float(source_fs), float(target_fs), rel_tol=0, abs_tol=1e-6):
        return values_7ch.astype(np.float32, copy=False)
    up = int(round(target_fs))
    down = int(round(source_fs))
    common = math.gcd(up, down)
    return signal.resample_poly(values_7ch, up // common, down // common, axis=0).astype(np.float32)


def make_windows(values_7ch: np.ndarray, cfg: SeizureRuntimeConfig) -> np.ndarray:
    samples = int(round(cfg.model_context_seconds * cfg.target_fs))
    x = np.asarray(values_7ch, dtype=np.float32)
    if len(x) < samples:
        raise ValueError(f"not enough target samples: {len(x)} < {samples}")
    x = x[-samples:]
    windows = np.empty((cfg.n_windows, cfg.target_window_samples, x.shape[1]), dtype=np.float32)
    for idx in range(cfg.n_windows):
        start = idx * cfg.target_step_samples
        windows[idx] = x[start : start + cfg.target_window_samples]
    return windows


def epoch_robust_normalize(windows: np.ndarray) -> np.ndarray:
    center = np.nanmedian(windows, axis=(0, 1), keepdims=True)
    scale = np.nanquantile(np.abs(windows - center), 0.95, axis=(0, 1), keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    out = (windows - center) / scale
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_model_input_from_training_channels(values_7ch: np.ndarray, source_fs: float, cfg: SeizureRuntimeConfig) -> tuple[np.ndarray, dict[str, float]]:
    t0 = perf_counter()
    target = resample_training_channels(values_7ch, source_fs, cfg.target_fs)
    t1 = perf_counter()
    windows = make_windows(target, cfg)
    t2 = perf_counter()
    windows = epoch_robust_normalize(windows)
    t3 = perf_counter()
    timings = {
        "t_resample_ms": (t1 - t0) * 1000.0,
        "t_window_ms": (t2 - t1) * 1000.0,
        "t_norm_ms": (t3 - t2) * 1000.0,
    }
    return windows[None, ...], timings


def build_model_input_from_regularized(
    grid: np.ndarray,
    regularized: np.ndarray,
    cfg: SeizureRuntimeConfig,
    end_time: float,
    regularize_ms: float,
    regularization_mode: str,
    cache_info: dict[str, object] | None = None,
) -> tuple[np.ndarray, object, dict[str, float], dict[str, np.ndarray]]:
    timings = {}
    t1 = perf_counter()
    n_model_source = int(round(cfg.model_context_seconds * cfg.source_fs))
    quality = compute_quality(regularized[-n_model_source:], grid[-n_model_source:], cfg, cfg.source_fs)
    n_recent_source = max(1, int(round(cfg.inference_period_seconds * cfg.source_fs)))
    recent_quality = compute_quality(regularized[-n_recent_source:], grid[-n_recent_source:], cfg, cfg.source_fs)
    quality.qc_features["recent_1s_quality_state"] = recent_quality.quality_state
    quality.qc_features["recent_1s_bad_channels"] = recent_quality.bad_channels
    filtered = filter_raw_8ch(regularized, cfg.source_fs, cfg)
    t2 = perf_counter()
    model_start = float(end_time) - float(cfg.model_context_seconds)
    model_mask = grid >= model_start
    training_7ch = split_training_channels(filtered[model_mask])
    windows, more = build_model_input_from_training_channels(training_7ch, cfg.source_fs, cfg)
    t3 = perf_counter()
    timings.update({
        "t_regularize_ms": float(regularize_ms),
        "t_filter_ms": (t2 - t1) * 1000.0,
        "filter_mode": cfg.filter_mode,
        "notch_mode": cfg.notch_mode,
        "regularization_mode": regularization_mode,
        **more,
        "t_preprocess_total_ms": float(regularize_ms) + (t3 - t1) * 1000.0,
    })
    if cache_info:
        timings.update(cache_info)
    debug = {
        "regularized_times": grid,
        "regularized_raw_8ch": regularized,
        "filtered_raw_8ch": filtered,
        "model_training_7ch": training_7ch,
        "model_windows": windows[0],
    }
    return windows, quality, timings, debug


def build_model_input_from_raw(times: np.ndarray, raw_8ch: np.ndarray, cfg: SeizureRuntimeConfig, end_time: float) -> tuple[np.ndarray, object, dict[str, float], dict[str, np.ndarray]]:
    t0 = perf_counter()
    filter_start = float(end_time) - float(cfg.filter_context_seconds)
    grid, regularized = regularize_to_grid(times, raw_8ch, cfg.source_fs, filter_start, float(end_time))
    t1 = perf_counter()
    return build_model_input_from_regularized(
        grid,
        regularized,
        cfg,
        end_time=end_time,
        regularize_ms=(t1 - t0) * 1000.0,
        regularization_mode="full_context",
        cache_info={
            "regularization_cache_action": "stateless_full_context",
            "regularization_cache_reason": "",
            "regularization_appended_samples": int(len(grid)),
            "regularization_cached_samples": int(len(grid)),
        },
    )


def build_model_input_per_window(
    times: np.ndarray, raw_8ch: np.ndarray, cfg: SeizureRuntimeConfig,
    end_time: float, recording_origin: float,
) -> tuple[np.ndarray, object, dict[str, float], dict[str, np.ndarray]]:
    """Reproduce the training transform using data available by the decision end.

    Each historic window has its own preceding filter context. Equal-length
    contexts are filtered together along axis 0; windows/channels stay independent.
    The model still receives 27 windows spanning 30 s, not a 56 s model input.
    """
    started = perf_counter()
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    values = np.asarray(raw_8ch, dtype=np.float32)
    finite = np.isfinite(times) & np.all(np.isfinite(values), axis=1) & (times <= float(end_time))
    times, values = times[finite], values[finite]
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    times, first = np.unique(times, return_index=True)
    values = values[first]
    times = times - float(recording_origin)
    model_end = float(end_time) - float(recording_origin)
    n_source = int(round(cfg.window_seconds * cfg.source_fs))
    contexts, grids = [], []
    groups: dict[int, list[int]] = {}
    for idx in range(cfg.n_windows):
        window_end = model_end - (cfg.n_windows - 1 - idx) * cfg.window_step_seconds
        start = max(0.0, window_end - cfg.filter_context_seconds)
        grid = np.arange(start, window_end, 1.0 / cfg.source_fs, dtype=np.float64)
        left = max(0, int(np.searchsorted(times, start, side="left")) - 1)
        # Match training's interpolation bracket for historical windows. All
        # arrivals after the current decision end were removed above.
        right = min(len(times), int(np.searchsorted(times, window_end, side="right")) + 1)
        t, x = times[left:right], values[left:right]
        if len(t) < 2 or len(grid) < n_source:
            raise ValueError(f"not enough raw samples for training-aligned window {start}-{window_end}")
        context = np.empty((len(grid), 8), dtype=np.float64)
        for channel in range(8):
            context[:, channel] = np.interp(grid, t, x[:, channel])
        groups.setdefault(len(grid), []).append(idx)
        contexts.append(context)
        grids.append(grid)
    regularize_end = perf_counter()
    quality = compute_quality(contexts[-1], grids[-1], cfg, cfg.source_fs)
    recent_n = max(1, int(round(cfg.inference_period_seconds * cfg.source_fs)))
    recent = compute_quality(contexts[-1][-recent_n:], grids[-1][-recent_n:], cfg, cfg.source_fs)
    quality.qc_features["recent_1s_quality_state"] = recent.quality_state
    quality.qc_features["recent_1s_bad_channels"] = recent.bad_channels
    quality_end = perf_counter()
    windows = np.empty((cfg.n_windows, cfg.target_window_samples, 7), dtype=np.float32)
    filter_seconds, resample_seconds = 0.0, 0.0
    for indices in groups.values():
        batch = np.stack([contexts[index] for index in indices], axis=1)
        t0 = perf_counter()
        filtered = filter_raw_8ch(batch, cfg.source_fs, cfg)
        filter_seconds += perf_counter() - t0
        raw_window = filtered[-n_source:]
        training = np.concatenate([
            raw_window[:, :, 1:7], raw_window[:, :, [0]] - raw_window[:, :, [7]],
        ], axis=2).astype(np.float32)
        t0 = perf_counter()
        at_500 = resample_training_channels(training, cfg.source_fs, 500.0)
        at_target = resample_training_channels(at_500, 500.0, cfg.target_fs)
        resample_seconds += perf_counter() - t0
        windows[indices] = at_target.transpose(1, 0, 2)
    normalize_start = perf_counter()
    unscaled = windows.copy()
    windows = epoch_robust_normalize(windows)
    finished = perf_counter()
    timings = {
        "t_regularize_ms": (regularize_end - started) * 1000.0,
        "t_filter_ms": (filter_seconds + quality_end - regularize_end) * 1000.0,
        "t_resample_ms": resample_seconds * 1000.0,
        "t_window_ms": max(0.0, normalize_start - quality_end - filter_seconds - resample_seconds) * 1000.0,
        "t_norm_ms": (finished - normalize_start) * 1000.0,
        "t_preprocess_total_ms": (finished - started) * 1000.0,
        "filter_mode": cfg.filter_mode, "notch_mode": cfg.notch_mode,
        "regularization_mode": "training_per_window",
        "regularization_cache_action": "per_window_rebuild",
        "raw_dependency_seconds": cfg.filter_context_seconds + cfg.model_context_seconds - cfg.window_seconds,
        "training_intermediate_fs": 500.0,
    }
    debug = {"model_windows": windows, "unscaled_model_windows": unscaled,
             "latest_regularized_times": grids[-1] + recording_origin,
             "latest_regularized_raw_8ch": contexts[-1]}
    return windows[None], quality, timings, debug
