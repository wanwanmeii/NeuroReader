#!/usr/bin/env python3
"""Preprocess acquisition H5 files into offline 500 Hz NPZ arrays.

The NPZ contains:
    eeg: 6 brain EEG channels, shape (n_samples, 6), channels V1,S1,M1,M2,S2,V2
    emg_diff: one differential EMG channel, shape (n_samples, 1), ch1 - ch8
    emg_raw: two raw EMG channels, shape (n_samples, 2), channels ch1,ch8

No H5 metadata is stored. Processing steps:
    1. regularize timestamps onto the native sampling grid
    2. 0.5 Hz high-pass Butterworth filter
    3. notch 50 Hz and integer harmonics below native Nyquist
    4. resample to 500 Hz

This offline conversion is separate from the final Fig. 2 pseudo-online
preprocessing path, which targets 256 Hz and uses rolling filtering.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy import signal

TARGET_FS = 500.0
HIGHPASS_HZ = 0.5
NOTCH_BASE_HZ = 50.0
NOTCH_Q = 35.0
EEG_CHANNEL_NAMES = ["V1", "S1", "M1", "M2", "S2", "V2"]
EMG_RAW_CHANNEL_NAMES = ["EMG ch1", "EMG ch8"]
EEG_INDICES = [1, 2, 3, 4, 5, 6]
EMG_RAW_INDICES = [0, 7]


def discover_h5_files(input_path: Path) -> list[Path]:
    """Find H5 recordings in a file, mouse folder, or root of mouse folders."""
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in {".h5", ".hdf5"} else []
    if not input_path.is_dir():
        return []

    if input_path.name.lower().startswith("mouse"):
        mouse_dirs = [input_path]
    elif input_path.name.lower() == "data" and input_path.parent.name.lower().startswith("mouse"):
        return sorted([*input_path.glob("*.h5"), *input_path.glob("*.hdf5")])
    else:
        mouse_dirs = sorted(path for path in input_path.glob("mouse*") if path.is_dir())

    files: list[Path] = []
    for mouse_dir in mouse_dirs:
        for folder in (mouse_dir, mouse_dir / "data"):
            if folder.is_dir():
                files.extend(folder.glob("*.h5"))
                files.extend(folder.glob("*.hdf5"))
    if not mouse_dirs:
        files.extend(input_path.glob("*.h5"))
        files.extend(input_path.glob("*.hdf5"))
    return sorted(set(files))


def mouse_name_from_path(path: Path) -> str:
    for parent in path.parents:
        if parent.name.lower().startswith("mouse"):
            return parent.name
    return path.parent.name


def output_path_for(path: Path, output_root: Path) -> Path:
    return output_root / mouse_name_from_path(path) / f"{path.stem}.npz"


def split_eeg_emg(raw_channels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw_channels.ndim != 2 or raw_channels.shape[1] < 8:
        raise ValueError(f"Expected at least 8 channel columns, got shape {raw_channels.shape}")
    eeg = raw_channels[:, EEG_INDICES]
    emg_raw = raw_channels[:, EMG_RAW_INDICES]
    emg_diff = raw_channels[:, [0]] - raw_channels[:, [7]]
    return eeg.astype(np.float32), emg_diff.astype(np.float32), emg_raw.astype(np.float32)


def read_h5_eeg(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        if {"eeg_timestamps", "eeg_channels"}.issubset(h5.keys()):
            timestamps = np.asarray(h5["eeg_timestamps"], dtype=float)
            channels = np.asarray(h5["eeg_channels"], dtype=float)
            return timestamps, channels

        if "eeg" in h5:
            eeg = np.asarray(h5["eeg"], dtype=float)
            if eeg.ndim != 2 or eeg.shape[1] < 10:
                raise ValueError(f"merged eeg dataset should have at least 10 columns, got {eeg.shape}")
            return eeg[:, 1], eeg[:, 2:10]

    raise ValueError("Unrecognized H5 format: expected eeg_timestamps/eeg_channels or merged eeg dataset")


def estimate_fs(timestamps: np.ndarray) -> float:
    diffs = np.diff(timestamps)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(diffs) == 0:
        raise ValueError("Cannot estimate sampling rate from timestamps")
    return float(1.0 / np.median(diffs))


def regularize_samples(timestamps: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, float]:
    finite = np.isfinite(timestamps) & np.all(np.isfinite(values), axis=1)
    timestamps = timestamps[finite]
    values = values[finite]
    if len(timestamps) < 2:
        raise ValueError("Not enough valid samples")

    order = np.argsort(timestamps, kind="stable")
    timestamps = timestamps[order]
    values = values[order]
    unique_timestamps, unique_idx = np.unique(timestamps, return_index=True)
    values = values[unique_idx]

    native_fs = estimate_fs(unique_timestamps)
    uniform_timestamps = np.arange(unique_timestamps[0], unique_timestamps[-1], 1.0 / native_fs)
    regularized = np.empty((len(uniform_timestamps), values.shape[1]), dtype=np.float64)
    for channel_idx in range(values.shape[1]):
        regularized[:, channel_idx] = np.interp(uniform_timestamps, unique_timestamps, values[:, channel_idx])
    return regularized, native_fs


def highpass_filter(values: np.ndarray, fs: float) -> np.ndarray:
    sos = signal.butter(4, HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, values, axis=0)


def notch_harmonics(values: np.ndarray, fs: float) -> np.ndarray:
    filtered = values
    nyquist = fs / 2.0
    harmonics = np.arange(NOTCH_BASE_HZ, nyquist, NOTCH_BASE_HZ)
    for freq in harmonics:
        b, a = signal.iirnotch(float(freq), NOTCH_Q, fs)
        filtered = signal.filtfilt(b, a, filtered, axis=0, method="gust")
    return filtered


def resample_to_target(values: np.ndarray, native_fs: float) -> np.ndarray:
    up = int(TARGET_FS)
    down = int(round(native_fs))
    common = math.gcd(up, down)
    return signal.resample_poly(values, up // common, down // common, axis=0)


def preprocess_h5(path: Path, output_root: Path, overwrite: bool) -> Path:
    output_path = output_path_for(path, output_root)
    if output_path.exists() and not overwrite:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    timestamps, channels = read_h5_eeg(path)
    if channels.ndim != 2:
        raise ValueError(f"EEG data must be 2D, got shape {channels.shape}")

    regularized, native_fs = regularize_samples(timestamps, channels)
    centered = regularized - np.nanmean(regularized, axis=0, keepdims=True)
    filtered = highpass_filter(centered, native_fs)
    filtered = notch_harmonics(filtered, native_fs)
    resampled = resample_to_target(filtered, native_fs).astype(np.float32)
    eeg, emg_diff, emg_raw = split_eeg_emg(resampled)
    np.savez_compressed(
        output_path,
        eeg=eeg,
        emg_diff=emg_diff,
        emg_raw=emg_raw,
        fs=np.array(TARGET_FS, dtype=np.float32),
        eeg_channel_names=np.array(EEG_CHANNEL_NAMES),
        emg_raw_channel_names=np.array(EMG_RAW_CHANNEL_NAMES),
    )
    return output_path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Preprocess raw H5 EEG files into offline 500 Hz NPZ arrays.")
    parser.add_argument("--input", default="data/fig2/inputs/eeg", help="H5 file or root containing mouse folders.")
    parser.add_argument(
        "--output-root",
        default="data/fig2/derived_datasets/offline_500hz_npz",
        help="Output root; results are grouped into one subfolder per mouse.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing NPZ files.")
    args = parser.parse_args()

    def resolve_path(value: str) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (repo_root / path).resolve()

    input_path = resolve_path(args.input)
    output_root = resolve_path(args.output_root)

    files = discover_h5_files(input_path)
    if not files:
        raise FileNotFoundError(f"No .h5 files found under {input_path}")

    failures = 0
    for h5_path in files:
        try:
            output_path = preprocess_h5(h5_path, output_root, overwrite=args.overwrite)
            print(f"Wrote {output_path}")
        except Exception as exc:
            failures += 1
            warnings.warn(f"Skipping {h5_path}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
