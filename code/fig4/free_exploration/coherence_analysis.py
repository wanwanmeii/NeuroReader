"""Label pure behavior windows and estimate pooled multitaper coherence."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal.windows import dpss

from common import configured_path, data_path, read_manifest


CHANNELS = ["V1", "S1", "M1", "M2", "S2", "V2"]
STILL = "still_low_displacement"
MOVING = "moving_locomotor"


def create_state_windows(pose: pd.DataFrame, eeg_duration_s: float, mouse_id: str,
                         session_id: str, protocol: dict[str, Any]) -> pd.DataFrame:
    """Use speed threshold labels; retain windows only at the configured purity."""
    fps = float(protocol["fps"])
    duration = float(protocol["eeg_window_seconds"])
    step = float(protocol["eeg_window_step_seconds"])
    expected_frames = int(round(duration * fps))
    speed = pose["speed_savgol_cm_s"].to_numpy(float)
    x = pose["x_savgol_cm"].to_numpy(float)
    y = pose["y_savgol_cm"].to_numpy(float)
    valid = np.isfinite(speed) & np.isfinite(x) & np.isfinite(y)
    frame_state = np.full(len(pose), "invalid", dtype=object)
    threshold = float(protocol["moving_threshold_cm_s"])
    frame_state[valid & (speed < threshold)] = STILL
    frame_state[valid & (speed >= threshold)] = MOVING

    times = pose["time_s"].to_numpy(float)
    max_time = min(float(np.nanmax(times)), float(eeg_duration_s))
    rows = []
    start = 0.0
    while start + duration <= max_time + 1e-9:
        selected = (times >= start) & (times < start + duration)
        labels = frame_state[selected]
        if len(labels) >= expected_frames:
            still_fraction = float(np.mean(labels == STILL))
            moving_fraction = float(np.mean(labels == MOVING))
            purity = float(protocol["state_purity"])
            if still_fraction >= purity:
                rows.append((session_id, mouse_id, start, start + duration, STILL, still_fraction))
            elif moving_fraction >= purity:
                rows.append((session_id, mouse_id, start, start + duration, MOVING, moving_fraction))
        start += step
    return pd.DataFrame(rows, columns=["session_id", "mouse_id", "t_start", "t_end", "state", "state_purity"])


def load_eeg(path: Path) -> tuple[np.ndarray, float]:
    with np.load(path, allow_pickle=False) as archive:
        if "eeg" not in archive.files or "fs" not in archive.files:
            raise ValueError(f"{path} must contain 'eeg' and 'fs' arrays")
        eeg = np.asarray(archive["eeg"], dtype=np.float64)
        fs = float(np.asarray(archive["fs"]).reshape(-1)[0])
    if eeg.ndim != 2 or eeg.shape[1] < 6:
        raise ValueError(f"Expected (samples, at least 6 channels) EEG in {path}, got {eeg.shape}")
    if fs / 2 <= 200:
        raise ValueError(f"Nyquist frequency must exceed 200 Hz, got fs={fs} Hz in {path}")
    return eeg[:, :6], fs


def _labeled_eeg_windows(eeg: np.ndarray, fs: float, windows: pd.DataFrame,
                         protocol: dict[str, Any]) -> dict[str, np.ndarray]:
    n = int(round(float(protocol["eeg_window_seconds"]) * fs))
    min_finite = float(protocol["eeg_window_min_finite_fraction"])
    output: dict[str, list[np.ndarray]] = {STILL: [], MOVING: []}
    for row in windows.itertuples(index=False):
        start = int(round(float(row.t_start) * fs))
        stop = start + n
        if stop > len(eeg):
            continue
        segment = eeg[start:stop, :6].T
        if np.isfinite(segment).mean() < min_finite:
            continue
        output[row.state].append(segment)
    return {
        state: np.stack(items) if items else np.empty((0, 6, n), dtype=float)
        for state, items in output.items()
    }


def pooled_multitaper_coherence(windows: np.ndarray, fs: float,
                                protocol: dict[str, Any]) -> dict[tuple[str, str], dict[str, float]]:
    """Pool cross/auto spectra over every accepted window and DPSS taper."""
    if len(windows) == 0:
        return {}
    n = windows.shape[-1]
    nw = float(protocol["multitaper_time_bandwidth"])
    taper_count = int(protocol["multitaper_count"])
    tapers = dpss(n, NW=nw, Kmax=taper_count, sym=False).astype(float)
    centered = windows.astype(float) - np.nanmean(windows, axis=-1, keepdims=True)
    centered = np.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
    tapered = centered[:, None, :, :] * tapers[None, :, None, :]
    spectrum = np.fft.rfft(tapered, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    excluded = protocol["line_noise_exclusions_hz"]
    results: dict[tuple[str, str], dict[str, float]] = {}

    for band, bounds in protocol["frequency_bands_hz"].items():
        low, high = map(float, bounds)
        keep = (freqs >= low) & (freqs < high)
        for notch_low, notch_high in excluded:
            keep &= ~((freqs >= float(notch_low)) & (freqs <= float(notch_high)))
        if not keep.any():
            continue
        for i, j in itertools.combinations(range(6), 2):
            xi = spectrum[:, :, i, :][:, :, keep]
            xj = spectrum[:, :, j, :][:, :, keep]
            cross = xi * np.conj(xj)
            cross_mean = np.mean(cross, axis=(0, 1))
            auto_i = np.mean(np.abs(xi) ** 2, axis=(0, 1))
            auto_j = np.mean(np.abs(xj) ** 2, axis=(0, 1))
            coherence_by_frequency = np.abs(cross_mean) ** 2 / np.maximum(auto_i * auto_j, 1e-20)
            raw = float(np.nanmean(np.clip(coherence_by_frequency, 0.0, 1.0)))
            z_value = float(np.arctanh(np.sqrt(np.clip(raw, 0.0, 0.999999))))
            results[(f"{CHANNELS[i]}-{CHANNELS[j]}", band)] = {
                "coherence_raw": raw,
                "coherence_z": z_value,
                "n_frequency_bins": int(keep.sum()),
            }
    return results


def run_coherence(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = read_manifest(config)
    analysis_rows = manifest.loc[manifest["record_type"].eq("analysis")]
    tracks_root = configured_path(config, "derived_root") / "smoothed_tracks"
    all_windows = []
    estimates = []
    for row in analysis_rows.itertuples(index=False):
        pose_path = tracks_root / f"{row.session_id}.csv"
        eeg_path = data_path(row.eeg_path)
        if not pose_path.is_file():
            raise FileNotFoundError(f"Run smoothing first; missing {pose_path}")
        if not eeg_path.is_file():
            raise FileNotFoundError(f"Required EEG input is missing: {eeg_path}")
        pose = pd.read_csv(pose_path)
        eeg, fs = load_eeg(eeg_path)
        windows = create_state_windows(pose, len(eeg) / fs, row.mouse_id, row.session_id, config["protocol"])
        all_windows.append(windows)
        state_data = _labeled_eeg_windows(eeg, fs, windows, config["protocol"])
        for state, data in state_data.items():
            estimates_by_pair = pooled_multitaper_coherence(data, fs, config["protocol"])
            for (pair, band), metrics in estimates_by_pair.items():
                estimates.append({
                    "mouse_id": row.mouse_id,
                    "session_id": row.session_id,
                    "state": state,
                    "channel_pair": pair,
                    "band": band,
                    **metrics,
                    "n_windows": len(data),
                    "window_s": float(config["protocol"]["eeg_window_seconds"]),
                    "window_step_s": float(config["protocol"]["eeg_window_step_seconds"]),
                    "NW": float(config["protocol"]["multitaper_time_bandwidth"]),
                    "n_tapers": int(config["protocol"]["multitaper_count"]),
                })
        counts = windows["state"].value_counts().to_dict() if len(windows) else {}
        print(f"[coherence] {row.session_id}: {counts}", flush=True)

    windows_frame = pd.concat(all_windows, ignore_index=True) if all_windows else pd.DataFrame()
    estimates_frame = pd.DataFrame(estimates)
    output_root = configured_path(config, "derived_root")
    output_root.mkdir(parents=True, exist_ok=True)
    windows_frame.to_csv(output_root / "state_window_manifest.csv", index=False)
    estimates_frame.to_csv(output_root / "session_state_coherence.csv", index=False)
    return windows_frame, estimates_frame
