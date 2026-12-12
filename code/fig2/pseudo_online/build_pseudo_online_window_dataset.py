#!/usr/bin/env python3
# Usage:
#   python pseudo_online/build_pseudo_online_window_dataset.py --source-dataset ../../data/fig2/derived_datasets/source/core_hard_future_source --raw-root ../../data/fig2/inputs/eeg --output ../../data/fig2/derived_datasets/core_hard_future --filter-mode rolling_filtfilt --notch-mode base50 --filter-context-seconds 30 --overwrite
#   python pseudo_online/build_pseudo_online_window_dataset.py --source-dataset ../../data/fig2/derived_datasets/source/all_recordings_source --raw-root ../../data/fig2/inputs/eeg --output ../../data/fig2/derived_datasets/all_recordings --filter-mode rolling_filtfilt --notch-mode base50 --filter-context-seconds 30 --splits test --overwrite
# change path but haven't run
"""Build per-window pseudo-online filtered datasets.

For every epoch in an existing sliced dataset manifest, this script rebuilds
the epoch as a 3D window tensor. Each 4 s window is filtered using only data up
to that window's own end time:

    available context = [window_end - filter_context_seconds, window_end]

The output windows are saved at 500 Hz, shape [n_windows, 2000, 7]. Existing
training code then downsamples to target_fs and applies the configured
normalization mode exactly as before.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
EEG_DIR = SCRIPT_DIR.parent
SCRIPTS_DIR = EEG_DIR.parent
for path in (EEG_DIR, SCRIPTS_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
ROOT = EEG_DIR
PACKAGE_ROOT = ROOT.parent.parent

from eeg_io import load_training_channels, split_eeg_emg  # noqa: E402


OUTPUT_FS = 500.0
HIGHPASS_HZ = 0.1
NOTCH_BASE_HZ = 50.0
NOTCH_Q = 35.0


def notch_frequencies(fs: float, mode: str) -> list[float]:
    """Return notch frequencies for pseudo-online filtering.

    The historical pipeline removes 50 Hz and all harmonics below Nyquist.
    The 50 Hz-only branch is kept explicit so dataset metadata and GUI runtime
    settings can be compared without ambiguity.
    """
    nyquist = float(fs) / 2.0
    if mode == "harmonics":
        return [float(freq) for freq in np.arange(NOTCH_BASE_HZ, nyquist, NOTCH_BASE_HZ)]
    if mode == "base50":
        return [NOTCH_BASE_HZ] if NOTCH_BASE_HZ < nyquist else []
    raise ValueError(f"unsupported notch_mode={mode}")


def read_h5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        values = np.asarray(h5["eeg_channels"], dtype=np.float32)
    finite = np.isfinite(times) & np.all(np.isfinite(values), axis=1)
    times = times[finite]
    values = values[finite]
    if len(times) < 2:
        raise ValueError(f"not enough valid H5 samples: {path}")
    order = np.argsort(times, kind="stable")
    times = times[order]
    values = values[order]
    unique_times, unique_idx = np.unique(times, return_index=True)
    values = values[unique_idx]
    return unique_times - float(unique_times[0]), values


def read_training_npz(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Read a 7-channel preprocessed NPZ when no raw H5 source exists.

    This fallback is intentionally narrow. It supports special curated files
    such as ASR-cleaned negative controls while keeping ordinary recordings on
    the raw-H5 pseudo-online path.
    """
    values = load_training_channels(path).astype(np.float32, copy=False)
    with np.load(path) as loaded:
        fs = float(loaded["fs"]) if "fs" in loaded.files else OUTPUT_FS
    times = np.arange(len(values), dtype=np.float64) / fs
    return times, values, fs


def regularize_context(times: np.ndarray, values: np.ndarray, source_fs: float, start_s: float, end_s: float) -> np.ndarray:
    start_s = max(0.0, float(start_s))
    end_s = float(end_s)
    grid = np.arange(start_s, end_s, 1.0 / source_fs, dtype=np.float64)
    if len(grid) < 2:
        raise ValueError(f"empty context grid {start_s}-{end_s}")
    left = max(0, np.searchsorted(times, start_s, side="left") - 1)
    right = min(len(times), np.searchsorted(times, end_s, side="right") + 1)
    t = times[left:right]
    x = values[left:right]
    if len(t) < 2:
        raise ValueError(f"not enough context samples {start_s}-{end_s}")
    out = np.empty((len(grid), values.shape[1]), dtype=np.float64)
    for ch in range(values.shape[1]):
        out[:, ch] = np.interp(grid, t, x[:, ch])
    return out


def filter_context(x: np.ndarray, fs: float, mode: str, notch_mode: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    if len(x) < max(32, int(fs * 2)):
        return x.astype(np.float32)
    sos = signal.butter(4, HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    if mode == "rolling_filtfilt":
        y = signal.sosfiltfilt(sos, x, axis=0)
    elif mode == "causal_iir":
        y = signal.sosfilt(sos, x, axis=0)
    else:
        raise ValueError(f"unsupported filter_mode={mode}")
    for freq in notch_frequencies(fs, notch_mode):
        b, a = signal.iirnotch(float(freq), NOTCH_Q, fs)
        if mode == "rolling_filtfilt":
            y = signal.filtfilt(b, a, y, axis=0, method="gust")
        else:
            y = signal.lfilter(b, a, y, axis=0)
    return y.astype(np.float32)


def resample_to_output(x: np.ndarray, source_fs: float) -> np.ndarray:
    if math.isclose(source_fs, OUTPUT_FS, rel_tol=0, abs_tol=1e-6):
        return x.astype(np.float32, copy=False)
    up = int(round(OUTPUT_FS))
    down = int(round(source_fs))
    common = math.gcd(up, down)
    return signal.resample_poly(x, up // common, down // common, axis=0).astype(np.float32)


def build_one_window(
    times: np.ndarray,
    values: np.ndarray,
    source_fs: float,
    filter_mode: str,
    notch_mode: str,
    context_seconds: float,
    window_seconds: float,
    window_end_s: float,
) -> np.ndarray:
    context = regularize_context(times, values, source_fs, window_end_s - context_seconds, window_end_s)
    filtered = filter_context(context, source_fs, filter_mode, notch_mode)
    n_window_source = int(round(window_seconds * source_fs))
    window_raw = filtered[-n_window_source:]
    if window_raw.shape[1] >= 8:
        eeg, emg_diff, _ = split_eeg_emg(window_raw)
        training = np.concatenate([eeg, emg_diff[:, :1]], axis=1)
    elif window_raw.shape[1] == 7:
        training = window_raw.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Expected raw 8-channel or training 7-channel context, got {window_raw.shape}")
    return resample_to_output(training, source_fs)


def raw_h5_path(raw_root: Path, mouse: str, recording: str) -> Path:
    return raw_root / mouse / f"{recording}.h5"


def path_from_manifest_value(value: object) -> Path | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value)
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    project_candidate = SCRIPTS_DIR.parent / path
    if project_candidate.exists():
        return project_candidate
    eeg_candidate = EEG_DIR / path
    if eeg_candidate.exists():
        return eeg_candidate
    return project_candidate


def source_paths_for_row(row: pd.Series, raw_root: Path) -> tuple[Path | None, Path | None]:
    mouse = str(row["mouse"])
    recording = str(row["recording"])
    candidates: list[Path] = []
    for col in ("source_h5", "source_h5_path", "raw_h5_path"):
        if col in row:
            value = path_from_manifest_value(row[col])
            if value is not None:
                candidates.append(value)
    source_npy = path_from_manifest_value(row.get("source_npy")) if "source_npy" in row else None
    if source_npy is not None:
        candidates.append(source_npy.parent / f"{recording}.h5")
        if source_npy.parent.name == "data_npz":
            candidates.append(source_npy.parent.parent / "data" / f"{recording}.h5")
    candidates.append(raw_h5_path(raw_root, mouse, recording))

    h5_path = next((path for path in candidates if path.exists()), None)
    npz_path = source_npy if source_npy is not None and source_npy.exists() else None
    return h5_path, npz_path


def process_split(
    split: str,
    source_dataset: Path,
    output_dataset: Path,
    raw_root: Path,
    filter_mode: str,
    notch_mode: str,
    context_seconds: float,
    source_fs: float | None,
    cache: dict[Path, tuple[np.ndarray, np.ndarray, float, str]],
) -> pd.DataFrame:
    src_manifest = pd.read_csv(source_dataset / f"manifest_{split}.csv")
    out_rows = []
    for idx, row in src_manifest.iterrows():
        h5_path, npz_path = source_paths_for_row(row, raw_root)
        if h5_path is not None:
            source_key = h5_path
            if source_key not in cache:
                times_tmp, values_tmp = read_h5(h5_path)
                cache[source_key] = (times_tmp, values_tmp, float(source_fs or args_source_fs_from_row(row)), "h5")
        elif npz_path is not None:
            source_key = npz_path
            if source_key not in cache:
                times_tmp, values_tmp, fs_tmp = read_training_npz(npz_path)
                cache[source_key] = (times_tmp, values_tmp, fs_tmp, "preprocessed_npz")
        else:
            raise FileNotFoundError(
                f"Could not locate raw H5 or source NPZ for mouse={row.get('mouse')} recording={row.get('recording')}"
            )
        times, values, row_source_fs, row_source_type = cache[source_key]
        n_windows = int(row["n_windows"])
        window_seconds = float(row["window_seconds"])
        step_seconds = float(row["window_step_seconds"])
        epoch_start = float(row["epoch_start_s"])
        windows = []
        for widx in range(n_windows):
            window_end = epoch_start + widx * step_seconds + window_seconds
            windows.append(
                build_one_window(
                    times,
                    values,
                    source_fs=row_source_fs,
                    filter_mode=filter_mode,
                    notch_mode=notch_mode,
                    context_seconds=context_seconds,
                    window_seconds=window_seconds,
                    window_end_s=window_end,
                )
            )
        windows_array = np.stack(windows).astype(np.float32)

        src_label = source_dataset / str(row["label_path"])
        labels = np.load(src_label).astype(np.int64)
        split_dir = output_dataset / "slices" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(str(row["slice_path"])).stem
        slice_path = split_dir / f"{stem}.npy"
        label_path = split_dir / f"{stem}_labels.npy"
        np.save(slice_path, windows_array)
        np.save(label_path, labels)
        out = dict(row)
        out.update({
            "protocol": output_dataset.name,
            "slice_path": str(slice_path.relative_to(output_dataset)),
            "label_path": str(label_path.relative_to(output_dataset)),
            "fs": int(OUTPUT_FS),
            "window_samples": int(round(window_seconds * OUTPUT_FS)),
            "window_step_samples": int(round(step_seconds * OUTPUT_FS)),
            "pseudo_online_filter_mode": filter_mode,
            "pseudo_online_notch_mode": notch_mode,
            "pseudo_online_notch_frequencies_hz": json.dumps(notch_frequencies(row_source_fs, notch_mode)),
            "pseudo_online_filter_context_seconds": float(context_seconds),
            "pseudo_online_source_fs": float(row_source_fs),
            "pseudo_online_source_type": row_source_type,
            "pseudo_online_source_path": _portable_source_path(source_key),
            "pseudo_online_per_window": 1,
        })
        out_rows.append(out)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(src_manifest):
            print(f"[{output_dataset.name}] {split}: {idx + 1}/{len(src_manifest)} epochs")
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(output_dataset / f"manifest_{split}.csv", index=False)
    return out_df


def _portable_source_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PACKAGE_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def args_source_fs_from_row(row: pd.Series) -> float:
    if "raw_source_fs" in row and pd.notna(row["raw_source_fs"]):
        return float(row["raw_source_fs"])
    if "source_fs" in row and pd.notna(row["source_fs"]):
        return float(row["source_fs"])
    if "pseudo_online_source_fs" in row and pd.notna(row["pseudo_online_source_fs"]):
        return float(row["pseudo_online_source_fs"])
    return 1000.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build per-window pseudo-online filtered dataset from an existing dataset.")
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--raw-root", default="data/fig2/inputs/eeg")
    parser.add_argument("--output", required=True)
    parser.add_argument("--filter-mode", choices=["rolling_filtfilt", "causal_iir"], required=True)
    parser.add_argument(
        "--notch-mode",
        choices=["harmonics", "base50"],
        default="harmonics",
        help="harmonics keeps the original 50/100/150... Hz notch chain; base50 notches only 50 Hz.",
    )
    parser.add_argument("--filter-context-seconds", type=float, required=True)
    parser.add_argument("--source-fs", type=float, default=None, help="Raw H5 sampling rate. If omitted, use manifest raw_source_fs/source_fs or 1000 Hz.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Dataset splits to rebuild. Use '--splits test' for evaluation-only datasets.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_dataset = (PACKAGE_ROOT / args.source_dataset).resolve() if not Path(args.source_dataset).is_absolute() else Path(args.source_dataset)
    raw_root = (PACKAGE_ROOT / args.raw_root).resolve() if not Path(args.raw_root).is_absolute() else Path(args.raw_root)
    output_dataset = (PACKAGE_ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    if output_dataset.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists: {output_dataset}")
        shutil.rmtree(output_dataset)
    output_dataset.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    cache: dict[Path, tuple[np.ndarray, np.ndarray, float, str]] = {}
    all_rows = []
    for split in args.splits:
        all_rows.append(
            process_split(
                split,
                source_dataset=source_dataset,
                output_dataset=output_dataset,
                raw_root=raw_root,
                filter_mode=args.filter_mode,
                notch_mode=args.notch_mode,
                context_seconds=float(args.filter_context_seconds),
                source_fs=float(args.source_fs) if args.source_fs is not None else None,
                cache=cache,
            )
        )
    manifest_all = pd.concat(all_rows, ignore_index=True)
    manifest_all.to_csv(output_dataset / "manifest_all.csv", index=False)
    if (source_dataset / "dataset_summary.csv").exists():
        shutil.copy2(source_dataset / "dataset_summary.csv", output_dataset / "dataset_summary_source.csv")
    metadata = {
        "source_dataset": _portable_source_path(source_dataset),
        "raw_root": _portable_source_path(raw_root),
        "output_dataset": _portable_source_path(output_dataset),
        "filter_mode": args.filter_mode,
        "notch_mode": args.notch_mode,
        "notch_frequencies_hz": "per-source; see manifest pseudo_online_notch_frequencies_hz",
        "filter_context_seconds": float(args.filter_context_seconds),
        "source_fs": "per-source",
        "output_fs": OUTPUT_FS,
        "n_epochs": int(len(manifest_all)),
        "n_recordings": int(manifest_all["recording"].nunique()),
        "splits": list(args.splits),
        "elapsed_seconds": time.perf_counter() - start,
        "note": "Each 4 s window was filtered with context ending at that window's own end time.",
    }
    (output_dataset / "pseudo_online_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
