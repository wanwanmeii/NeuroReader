
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compare raw wireless ECoG H5 recordings with commercial EEG/EMG EDF files.

The paths and analysis parameters are already filled in for this project.
Run directly:

    python compare_wireless_vs_edf_all_records.py            # registered NPZs
    python compare_wireless_vs_edf_all_records.py --raw-only # complete H5/EDF audit

Outputs:
    quality_comparison_results/
        input_file_check.csv
        window_metrics.csv
        balanced_window_metrics.csv
        channel_recording_metrics.csv
        recording_level_metrics.csv
        balanced_recording_level_metrics.csv
        wireless_capability_metrics.csv
        group_descriptive_summary.csv
        psd_per_recording.csv
        figures/*.png
        figures/*.pdf
        analysis_notes.txt

Important:
- The recordings are NOT simultaneous. The script therefore compares
  distributions and recording-level summaries, and does not compute waveform
  correlation, coherence, or Bland-Altman agreement.
- Wireless H5 signals are assumed to already use microvolts by default.
  Change WIRELESS_SCALE_TO_UV below if the H5 stores volts, millivolts,
  or ADC counts converted by another scale factor.
"""

from __future__ import annotations

import gc
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
import pandas as pd
from scipy import integrate, signal, stats

try:
    import mne
except ImportError as exc:
    raise SystemExit(
        "MNE is required for EDF reading. Install dependencies with:\n"
        "pip install numpy scipy pandas matplotlib h5py mne"
    ) from exc


# =============================================================================
# 1. PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
HARDWARE_ROOT = DATA_ROOT / "fig1" / "reference"
WIRELESS_DIR = HARDWARE_ROOT / "wireless_EEG"
COMMERCIAL_DIR = HARDWARE_ROOT / "commercial_EEG"

# Every H5 whose full path contains "before" is a candidate.
#
# Hard exclusions are only for files that cannot be read at all. Recordings with
# quality concerns are retained below with QC notes so usable windows/channels
# can still contribute to the analysis.
EXCLUDED_WIRELESS_RECORDING_IDS: Dict[str, str] = {
    "20260512_175947_4_before1": (
        "Unreadable HDF5 structure: bad local heap signature."
    ),
}

RETAINED_WIRELESS_QC_NOTES: Dict[str, str] = {
    "20260511_210626_3_0_before": (
        "Retained for window-level salvage despite severe 50-Hz contamination "
        "in candidate QC: line/background ratio 21.90 dB, more than 5 robust "
        "MAD above the wireless median."
    ),
    "20260512_181625_4_before2": (
        "Retained despite short duration: 68 seconds (6 complete windows), "
        "below the previous 100-second minimum."
    ),
    "20260520_172341_6_before_social": (
        "Retained for window-level salvage despite low raw sample coverage "
        "(63.8%) with a 372-ms maximum timestamp gap."
    ),
    "20260601_221827_10_before": (
        "Retained for channel-level salvage despite candidate QC showing only "
        "5/6 EEG channels analyzable and no usable EMG windows."
    ),
}

WIRELESS_QC_NOTES: Dict[str, str] = {
    **EXCLUDED_WIRELESS_RECORDING_IDS,
    **RETAINED_WIRELESS_QC_NOTES,
}

COMMERCIAL_EDF_INPUTS = [
    {"path": COMMERCIAL_DIR / "1119-full-18min(1).edf"},
    {"path": COMMERCIAL_DIR / "1118-5h.edf"},
    {"path": COMMERCIAL_DIR / "1119-full-18min(2).edf"},
    {"path": COMMERCIAL_DIR / "1121-full(5).edf"},
    {"path": COMMERCIAL_DIR / "1127-full.edf"},
    {"path": COMMERCIAL_DIR / "1201-full.edf"},
    {"path": COMMERCIAL_DIR / "1222.edf"},
    {"path": COMMERCIAL_DIR / "0112.edf"},
]

# Strict wireless comparison set. Keeping this list explicit prevents duplicate
# backup files and video-analysis H5 files from entering the comparison, and
# keeps the wireless group balanced with the eight commercial EDF recordings.
WIRELESS_H5_INPUTS = [
    PROJECT_ROOT / "data/fig2/inputs/eeg/mouse2/0511_2_before.h5",
    PROJECT_ROOT / "data/fig2/inputs/eeg/mouse4/0512_4_before_1.h5",
    WIRELESS_DIR / "20260520_172341_6_before_social.h5",
    WIRELESS_DIR / "20260601_221827_10_before.h5",
    PROJECT_ROOT / "data/fig2/inputs/eeg/mouse7/20260601_7_before.h5",
    PROJECT_ROOT / "data/fig2/inputs/eeg/mouse5/20260601_5_before.h5",
    WIRELESS_DIR / "20260624_12_before1.h5",
    DATA_ROOT / "fig2/inputs/eeg/mouse6/0511_6_before_2.h5",
]

OUTPUT_DIR = PROJECT_ROOT / "result/fig1/from_raw"

# =============================================================================
# 2. DATA FORMAT AND ANALYSIS SETTINGS
# =============================================================================

RAW_CHANNEL_NAMES = ["ch1", "V1", "S1", "M1", "M2", "S2", "V2", "ch8"]
EEG_CHANNEL_NAMES = ["V1", "S1", "M1", "M2", "S2", "V2"]
EEG_INDICES = [1, 2, 3, 4, 5, 6]
EMG_RAW_INDICES = [0, 7]

# H5 scale factor used to convert wireless values to microvolts.
# Keep 1.0 if the H5 signal values are already in µV.
# Use 1e6 if H5 values are in volts, or 1e3 if values are in millivolts.
WIRELESS_SCALE_TO_UV = 1.0

# The commercial EDF is expected to contain one EEG and one EMG channel.
# Leave as None for automatic channel-name detection.
COMMERCIAL_EEG_CHANNEL: Optional[str] = None
COMMERCIAL_EMG_CHANNEL: Optional[str] = None

TARGET_FS = 500.0
WINDOW_SECONDS = 10.0
STEP_SECONDS = 10.0
QUIET_FRACTION = 0.20
LINE_NOISE_ARTIFACT_DB = 15.0
NARROWBAND_ARTIFACT_FREQUENCIES_HZ = [16.67, 33.33]
NARROWBAND_ARTIFACT_RATIO_DB = 6.0

# Balanced windows are retained as a sensitivity analysis. Main recording-level
# summaries use all valid windows, then give every recording equal weight.
BALANCE_WINDOWS_ACROSS_RECORDINGS = True
MAX_BALANCED_WINDOWS_PER_RECORDING = 30
TARGET_WIRELESS_RECORDINGS: Optional[int] = 8

MAINS_HZ = 50.0
NOTCH_HARMONICS = True
NOTCH_Q = 35.0

EEG_ANALYSIS_BAND = (0.5, 40.0)
EMG_ANALYSIS_BAND = (10.0, 100.0)

EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}

# Representative waveform plot settings.
REPRESENTATIVE_EEG_INDEX = 0  # 0=V1, 1=S1, 2=M1, 3=M2, 4=S2, 5=V2
REPRESENTATIVE_START_SECONDS = 0.0
REPRESENTATIVE_DURATION_SECONDS = 30.0

# Set to a positive number to analyze only the first N seconds of every wireless
# file. This keeps long wireless recordings comparable to the default commercial
# EDF cap and prevents a few long files from dominating runtime.
MAX_ANALYSIS_SECONDS: Optional[float] = 600.0

# Do not load very long commercial EDF files in full. When an EDF entry does
# not provide an explicit end_s, only this many seconds are read from disk.
# 600 s provides 60 non-overlapping 10-s windows and is sufficient for stable
# recording-level QC while keeping memory use manageable.
COMMERCIAL_MAX_ANALYSIS_SECONDS: Optional[float] = 600.0

WIRELESS_RECORDING_ALIASES = {
    "0511_2_before": "20260511_215259_2_before",
    "0511_3_before_2": "20260511_210626_3_0_before",
    "0512_4_before_1": "20260512_175528_4_before",
    "0512_4_before_3": "20260512_181625_4_before2",
    "20260520_6_before_social": "20260520_172341_6_before_social",
    "20260601_7_before": "20260601_224624_7_before",
}

# Soft dream-like SCI palette used for all generated figures.
SCI_PALETTE = [
    "#a1a9d0",  # blue lavender
    "#f0988c",  # coral
    "#b883d3",  # purple
    "#9e9e9e",  # gray
    "#cfeaf1",  # pale cyan
    "#c4a5de",  # light purple
    "#f6cae5",  # pink
    "#96cccc",  # teal
]
SYSTEM_COLORS = {
    "wireless": SCI_PALETTE[0],
    "commercial": SCI_PALETTE[1],
    "commercial_wired": SCI_PALETTE[1],
}
SYSTEM_DISPLAY_NAMES = {
    "wireless": "Wireless",
    "commercial": "Commercial_wired",
}
CHANNEL_COLORS = SCI_PALETTE
MEDIAN_COLOR = "#6f7397"
GRID_COLOR = "#d9deea"
SCI_CMAP = LinearSegmentedColormap.from_list(
    "soft_dream_sci",
    [SCI_PALETTE[4], SCI_PALETTE[0], SCI_PALETTE[5], SCI_PALETTE[6], SCI_PALETTE[1]],
)


# =============================================================================
# 3. DATA STRUCTURES
# =============================================================================

@dataclass
class SourceMeta:
    source_file: str
    recording_id: str
    system: str
    original_fs_hz: float
    duration_s: float
    source_valid_sample_ratio: float
    timestamp_duplicate_fraction: float
    timestamp_gap_fraction: float
    sample_coverage_ratio: float
    max_gap_ms: float


@dataclass
class LoadedRecording:
    source_file: str
    recording_id: str
    system: str
    fs: float
    eeg_uv: np.ndarray       # shape: samples x channels
    eeg_names: List[str]
    emg_uv: np.ndarray       # shape: samples
    emg_name: str
    meta: SourceMeta


# =============================================================================
# 4. PATH AND H5 HELPERS
# =============================================================================

def resolve_h5_path(path_text: str) -> Path:
    """Resolve a supplied H5 file or a directory containing an H5 file."""
    path = Path(path_text)

    if path.is_file():
        if path.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError(f"Not an H5 file: {path}")
        return path

    if path.is_dir():
        preferred = path / "data.h5"
        if preferred.exists():
            return preferred

        direct = sorted(
            p for p in path.glob("*")
            if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"}
        )
        if len(direct) == 1:
            return direct[0]
        if len(direct) > 1:
            data_named = [p for p in direct if p.name.lower() == "data.h5"]
            return data_named[0] if data_named else direct[0]

        recursive = sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"}
        )
        if recursive:
            data_named = [p for p in recursive if p.name.lower() == "data.h5"]
            return data_named[0] if data_named else recursive[0]

        raise FileNotFoundError(f"No H5 file found inside directory: {path}")

    # A common case is that the user supplied a directory-like path without
    # the final data.h5 component.
    candidate = Path(str(path) + r"\data.h5")
    if candidate.exists():
        return candidate

    raise FileNotFoundError(f"Path does not exist: {path}")


def discover_before_h5_files(data_root: Path) -> List[Path]:
    if WIRELESS_H5_INPUTS is not None:
        return [resolve_h5_path(str(path)).resolve() for path in WIRELESS_H5_INPUTS]

    return sorted(
        path.resolve()
        for path in data_root.rglob("*.h5")
        if "before" in str(path).lower()
        and not path.name.lower().endswith(".analysis.h5")
        and "video" not in {part.lower() for part in path.parts}
        and "videos" not in {part.lower() for part in path.parts}
    )


def list_h5_datasets(handle: h5py.File) -> Dict[str, h5py.Dataset]:
    datasets: Dict[str, h5py.Dataset] = {}

    def visitor(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    handle.visititems(visitor)
    return datasets


def find_dataset_by_basename(
    datasets: Dict[str, h5py.Dataset],
    candidates: Sequence[str],
) -> Optional[h5py.Dataset]:
    candidate_lower = {name.lower() for name in candidates}

    for full_name, ds in datasets.items():
        if Path(full_name).name.lower() in candidate_lower:
            return ds
    return None


def orient_channel_matrix(data: np.ndarray, expected_samples: Optional[int] = None) -> np.ndarray:
    """Return a samples x channels matrix."""
    arr = np.asarray(data)

    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D signal matrix, got shape {arr.shape}")

    if expected_samples is not None:
        if arr.shape[0] == expected_samples:
            return arr
        if arr.shape[1] == expected_samples:
            return arr.T

    # For neural data, samples are normally much more numerous than channels.
    if arr.shape[0] <= 32 and arr.shape[1] > arr.shape[0]:
        return arr.T
    return arr


def clean_and_uniformize_timestamps(
    timestamps: np.ndarray,
    channels: np.ndarray,
) -> Tuple[np.ndarray, float, float, float, float, float, float]:
    """
    Match the user's preprocessing logic:
    - remove nonfinite samples
    - stable sort timestamps
    - remove duplicate timestamps
    - estimate native fs from median positive timestamp difference
    - linearly interpolate every channel onto a uniform time axis

    Returns:
        uniform_channels,
        estimated_fs,
        valid_sample_ratio,
        duplicate_fraction,
        gap_fraction,
        sample_coverage_ratio,
        max_gap_ms
    """
    t_original = np.asarray(timestamps, dtype=np.float64).squeeze()
    if t_original.ndim != 1:
        raise ValueError(f"Expected 1D timestamps, got {t_original.shape}")

    x = orient_channel_matrix(np.asarray(channels), expected_samples=len(t_original))
    if len(x) != len(t_original):
        raise ValueError(
            f"Timestamp/signal length mismatch: {len(t_original)} vs {len(x)}"
        )

    finite_mask = np.isfinite(t_original) & np.all(np.isfinite(x), axis=1)
    valid_sample_ratio = float(np.mean(finite_mask))
    t = t_original[finite_mask]
    x = np.asarray(x[finite_mask], dtype=np.float64)

    if len(t) < 3:
        raise ValueError("Fewer than three valid timestamped samples remain.")

    order = np.argsort(t, kind="stable")
    t = t[order]
    x = x[order]

    n_before_unique = len(t)
    t_unique, unique_indices = np.unique(t, return_index=True)
    x = x[unique_indices]
    t = t_unique
    duplicate_fraction = 1.0 - len(t) / n_before_unique

    dt = np.diff(t)
    positive_dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(positive_dt) == 0:
        raise ValueError("Cannot estimate sampling rate from timestamps.")

    median_dt = float(np.median(positive_dt))
    estimated_fs = 1.0 / median_dt

    if not (10.0 <= estimated_fs <= 100_000.0):
        warnings.warn(
            f"Estimated sampling rate is unusual: {estimated_fs:.6g} Hz. "
            "Check the H5 timestamp units."
        )

    gap_fraction = float(np.mean(positive_dt > 1.5 * median_dt))
    # Match preprocessing_and_visualizing/preprocessing.py: use a left-closed,
    # right-open native sampling grid and linearly interpolate each channel.
    uniform_t = np.arange(t[0], t[-1], 1.0 / estimated_fs)
    uniform_x = np.column_stack(
        [np.interp(uniform_t, t, x[:, ch]) for ch in range(x.shape[1])]
    )
    sample_coverage_ratio = min(1.0, len(t) / max(len(uniform_t), 1))
    max_gap_ms = float(np.max(positive_dt) * 1000.0)

    return (
        uniform_x,
        estimated_fs,
        valid_sample_ratio,
        float(duplicate_fraction),
        gap_fraction,
        sample_coverage_ratio,
        max_gap_ms,
    )


def load_wireless_h5(path: Path) -> LoadedRecording:
    """
    Support both H5 structures described in the user's preprocessing:
    1) eeg_timestamps + eeg_channels
    2) merged eeg dataset, with timestamp at column 1 and channels at 2:10
    """
    with h5py.File(path, "r") as handle:
        datasets = list_h5_datasets(handle)

        timestamp_ds = find_dataset_by_basename(
            datasets, ["eeg_timestamps", "timestamps", "timestamp"]
        )
        channel_ds = find_dataset_by_basename(
            datasets, ["eeg_channels", "channels"]
        )

        if timestamp_ds is not None and channel_ds is not None:
            timestamps = np.asarray(timestamp_ds)
            raw_channels = np.asarray(channel_ds)
            raw_channels = orient_channel_matrix(
                raw_channels, expected_samples=len(np.asarray(timestamps).squeeze())
            )
        else:
            eeg_ds = find_dataset_by_basename(datasets, ["eeg"])
            if eeg_ds is None:
                available = "\n".join(f"  - {name}: {ds.shape}" for name, ds in datasets.items())
                raise KeyError(
                    f"No supported EEG dataset found in {path}.\n"
                    f"Available datasets:\n{available}"
                )

            merged = orient_channel_matrix(np.asarray(eeg_ds))
            if merged.shape[1] < 10:
                raise ValueError(
                    f"Merged 'eeg' dataset needs at least 10 columns, got {merged.shape}"
                )
            timestamps = merged[:, 1]
            raw_channels = merged[:, 2:10]

    (
        uniform_raw,
        native_fs,
        valid_ratio,
        duplicate_fraction,
        gap_fraction,
        sample_coverage_ratio,
        max_gap_ms,
    ) = clean_and_uniformize_timestamps(timestamps, raw_channels)

    if uniform_raw.shape[1] < 8:
        raise ValueError(
            f"Expected at least 8 raw channels {RAW_CHANNEL_NAMES}, got {uniform_raw.shape}"
        )

    uniform_raw = uniform_raw[:, :8] * WIRELESS_SCALE_TO_UV
    eeg = uniform_raw[:, EEG_INDICES]
    emg = uniform_raw[:, EMG_RAW_INDICES[0]] - uniform_raw[:, EMG_RAW_INDICES[1]]

    if MAX_ANALYSIS_SECONDS is not None:
        n_keep = min(len(eeg), int(round(MAX_ANALYSIS_SECONDS * native_fs)))
        eeg = eeg[:n_keep]
        emg = emg[:n_keep]

    duration_s = len(eeg) / native_fs
    recording_id = path.parent.name if path.name.lower() == "data.h5" else path.stem

    meta = SourceMeta(
        source_file=str(path),
        recording_id=recording_id,
        system="wireless",
        original_fs_hz=float(native_fs),
        duration_s=float(duration_s),
        source_valid_sample_ratio=valid_ratio,
        timestamp_duplicate_fraction=duplicate_fraction,
        timestamp_gap_fraction=gap_fraction,
        sample_coverage_ratio=sample_coverage_ratio,
        max_gap_ms=max_gap_ms,
    )

    return LoadedRecording(
        source_file=str(path),
        recording_id=recording_id,
        system="wireless",
        fs=float(native_fs),
        eeg_uv=np.asarray(eeg, dtype=np.float64),
        eeg_names=EEG_CHANNEL_NAMES.copy(),
        emg_uv=np.asarray(emg, dtype=np.float64),
        emg_name="EMG ch1-ch8",
        meta=meta,
    )


# =============================================================================
# 5. EDF HELPERS
# =============================================================================

def choose_edf_channels(
    channel_names: Sequence[str],
    requested_eeg: Optional[str],
    requested_emg: Optional[str],
) -> Tuple[str, str]:
    names = list(channel_names)
    lower_names = [name.lower() for name in names]

    if requested_eeg is not None:
        if requested_eeg not in names:
            raise ValueError(
                f"Requested EDF EEG channel '{requested_eeg}' not found. "
                f"Available channels: {names}"
            )
        eeg_name = requested_eeg
    else:
        eeg_candidates = [
            names[i]
            for i, lowered in enumerate(lower_names)
            if ("eeg" in lowered or "ecog" in lowered) and "emg" not in lowered
        ]
        if eeg_candidates:
            eeg_name = eeg_candidates[0]
        else:
            non_emg = [
                names[i] for i, lowered in enumerate(lower_names)
                if "emg" not in lowered
            ]
            eeg_name = non_emg[0] if non_emg else names[0]

    if requested_emg is not None:
        if requested_emg not in names:
            raise ValueError(
                f"Requested EDF EMG channel '{requested_emg}' not found. "
                f"Available channels: {names}"
            )
        emg_name = requested_emg
    else:
        emg_candidates = [
            names[i] for i, lowered in enumerate(lower_names) if "emg" in lowered
        ]
        if emg_candidates:
            emg_name = emg_candidates[0]
        elif len(names) == 2:
            emg_name = names[1] if names[0] == eeg_name else names[0]
        else:
            raise ValueError(
                "Could not automatically identify an EMG channel. "
                f"Available EDF channels: {names}. "
                "Set COMMERCIAL_EMG_CHANNEL near the top of the script."
            )

    if eeg_name == emg_name:
        raise ValueError(
            f"EEG and EMG both resolved to '{eeg_name}'. "
            "Set COMMERCIAL_EEG_CHANNEL and COMMERCIAL_EMG_CHANNEL explicitly."
        )
    return eeg_name, emg_name


def load_commercial_edf(
    path: Path,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
) -> LoadedRecording:
    if not path.exists():
        raise FileNotFoundError(f"Commercial EDF does not exist: {path}")

    # Read only the required interval and channels. Very long EDF recordings
    # can contain hundreds of millions of samples; preload=True would allocate
    # several gigabytes before any cropping occurs.
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    eeg_name, emg_name = choose_edf_channels(
        raw.ch_names, COMMERCIAL_EEG_CHANNEL, COMMERCIAL_EMG_CHANNEL
    )

    # Integer picks avoid ambiguity when EDF channel names resemble MNE channel
    # types, for example "EEG", "EMG", "-0", or "-1".
    try:
        eeg_index = raw.ch_names.index(eeg_name)
        emg_index = raw.ch_names.index(emg_name)
    except ValueError as exc:
        raw.close()
        raise ValueError(
            f"Selected EDF channels not found in {path.name}: "
            f"EEG={eeg_name!r}, EMG={emg_name!r}, "
            f"available={raw.ch_names}"
        ) from exc

    fs = float(raw.info["sfreq"])
    total_samples = int(raw.n_times)
    total_duration_s = total_samples / fs

    requested_start_s = max(0.0, float(start_s))
    requested_end_s = (
        total_duration_s
        if end_s is None
        else min(float(end_s), total_duration_s)
    )

    duration_caps: List[float] = []
    if MAX_ANALYSIS_SECONDS is not None:
        duration_caps.append(float(MAX_ANALYSIS_SECONDS))
    if COMMERCIAL_MAX_ANALYSIS_SECONDS is not None and end_s is None:
        duration_caps.append(float(COMMERCIAL_MAX_ANALYSIS_SECONDS))
    if duration_caps:
        requested_end_s = min(
            requested_end_s,
            requested_start_s + min(duration_caps),
        )

    start_sample = max(0, int(round(requested_start_s * fs)))
    end_sample = min(total_samples, int(round(requested_end_s * fs)))
    if end_sample <= start_sample:
        raw.close()
        raise ValueError(
            f"Invalid EDF interval {requested_start_s}-{requested_end_s} s "
            f"for {path.name}; total duration={total_duration_s:.3f} s"
        )

    selected_samples = end_sample - start_sample
    estimated_mib = selected_samples * 2 * 8 / (1024 ** 2)
    print(
        f"  EDF header: fs={fs:g} Hz, total={total_duration_s/60:.2f} min; "
        f"reading {requested_start_s:.1f}-{requested_end_s:.1f} s "
        f"({selected_samples:,} samples/channel, ~{estimated_mib:.1f} MiB)"
    )

    try:
        data_uv = raw.get_data(
            picks=[eeg_index, emg_index],
            start=start_sample,
            stop=end_sample,
        ) * 1e6
    finally:
        raw.close()

    eeg = data_uv[0, :, None]
    emg = data_uv[1]

    interval_suffix = (
        ""
        if start_s == 0.0 and end_s is None
        else f"_{start_s:g}-{end_s:g}s"
    )
    recording_id = f"{path.stem}{interval_suffix}"
    meta = SourceMeta(
        source_file=str(path),
        recording_id=recording_id,
        system="commercial",
        original_fs_hz=fs,
        duration_s=len(emg) / fs,
        source_valid_sample_ratio=float(np.mean(np.isfinite(data_uv))),
        timestamp_duplicate_fraction=0.0,
        timestamp_gap_fraction=0.0,
        sample_coverage_ratio=1.0,
        max_gap_ms=0.0,
    )

    print(
        f"Commercial EDF: {recording_id} | EEG='{eeg_name}', EMG='{emg_name}'"
    )

    return LoadedRecording(
        source_file=str(path),
        recording_id=recording_id,
        system="commercial",
        fs=fs,
        eeg_uv=np.asarray(eeg, dtype=np.float64),
        eeg_names=[eeg_name],
        emg_uv=np.asarray(emg, dtype=np.float64),
        emg_name=emg_name,
        meta=meta,
    )


# =============================================================================
# 6. COMMON SIGNAL PROCESSING
# =============================================================================

def interpolate_nonfinite_1d(x: np.ndarray) -> Tuple[np.ndarray, float]:
    arr = np.asarray(x, dtype=np.float64).squeeze()
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D signal, got {arr.shape}")

    finite = np.isfinite(arr)
    ratio = float(np.mean(finite))
    if finite.all():
        return arr, ratio
    if finite.sum() < 2:
        raise ValueError("Signal contains fewer than two finite samples.")

    index = np.arange(len(arr))
    filled = arr.copy()
    filled[~finite] = np.interp(index[~finite], index[finite], arr[finite])
    return filled, ratio


def resample_to_target(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if math.isclose(fs_in, fs_out, rel_tol=0.0, abs_tol=1e-9):
        return np.asarray(x, dtype=np.float64)

    # This follows the project's assumption that native fs is close to an
    # integer frequency while avoiding a huge resampling denominator.
    fs_in_int = max(1, int(round(fs_in)))
    fs_out_int = max(1, int(round(fs_out)))
    divisor = math.gcd(fs_in_int, fs_out_int)
    up = fs_out_int // divisor
    down = fs_in_int // divisor
    return signal.resample_poly(x, up, down)


def sos_zero_phase(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    try:
        return signal.sosfiltfilt(sos, x)
    except ValueError:
        warnings.warn("Signal too short for zero-phase SOS filtering; using one-way filtering.")
        return signal.sosfilt(sos, x)


def ba_zero_phase(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    try:
        return signal.filtfilt(b, a, x, method="gust")
    except ValueError:
        warnings.warn("Signal too short for zero-phase notch filtering; using one-way filtering.")
        return signal.lfilter(b, a, x)


def highpass(x: np.ndarray, fs: float, cutoff: float = 0.1) -> np.ndarray:
    sos = signal.butter(4, cutoff, btype="highpass", fs=fs, output="sos")
    return sos_zero_phase(x, sos)


def bandpass(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    nyquist = fs / 2.0
    high_effective = min(high, 0.95 * nyquist)
    if low >= high_effective:
        raise ValueError(
            f"Invalid bandpass {low}-{high_effective} Hz for fs={fs} Hz"
        )
    sos = signal.butter(
        4, [low, high_effective], btype="bandpass", fs=fs, output="sos"
    )
    return sos_zero_phase(x, sos)


def notch_filter(
    x: np.ndarray,
    fs: float,
    mains_hz: float = MAINS_HZ,
    harmonics: bool = NOTCH_HARMONICS,
) -> np.ndarray:
    output = np.asarray(x, dtype=np.float64).copy()
    frequencies = np.arange(mains_hz, fs / 2.0, mains_hz)
    if not harmonics:
        frequencies = frequencies[:1]

    for frequency in frequencies:
        b, a = signal.iirnotch(float(frequency), NOTCH_Q, fs)
        output = ba_zero_phase(output, b, a)

    return output


def preprocess_one_signal(
    x_uv: np.ndarray,
    fs_in: float,
    signal_type: str,
) -> Dict[str, np.ndarray | float]:
    """
    Apply the same preprocessing to both systems.

    pre_notch:
        demean -> native-rate 0.1-Hz high-pass -> resample -> analysis band-pass

    post_notch:
        demean -> native-rate 0.1-Hz high-pass -> native-rate 50-Hz harmonic
        notch filtering -> resample -> analysis band-pass

    The preprocessing order matches preprocessing_and_visualizing/preprocessing.py.
    The pre-notch branch is retained only for measuring line-noise contamination.
    """
    x_filled, finite_ratio = interpolate_nonfinite_1d(x_uv)
    x_centered = signal.detrend(x_filled, type="constant")
    x_highpass_native = highpass(x_centered, fs_in, 0.1)
    x_notched_native = notch_filter(x_highpass_native, fs_in)
    x_pre_notch_resampled = resample_to_target(
        x_highpass_native, fs_in, TARGET_FS
    )
    x_post_notch_resampled = resample_to_target(
        x_notched_native, fs_in, TARGET_FS
    )

    if signal_type == "eeg":
        low, high = EEG_ANALYSIS_BAND
    elif signal_type == "emg":
        low, high = EMG_ANALYSIS_BAND
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")

    pre_notch = bandpass(x_pre_notch_resampled, TARGET_FS, low, high)
    post_notch = bandpass(x_post_notch_resampled, TARGET_FS, low, high)

    return {
        "pre_notch": pre_notch,
        "post_notch": post_notch,
        "finite_ratio": finite_ratio,
    }


# =============================================================================
# 7. METRICS
# =============================================================================

def welch_psd(x: np.ndarray, fs: float = TARGET_FS) -> Tuple[np.ndarray, np.ndarray]:
    nperseg = min(len(x), int(round(8.0 * fs)))
    nperseg = max(256, nperseg)
    nperseg = min(nperseg, len(x))
    if nperseg < 16:
        raise ValueError("Signal window is too short for PSD calculation.")

    f, pxx = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )
    return f, pxx


def integrate_band(
    frequency: np.ndarray,
    psd: np.ndarray,
    low: float,
    high: float,
) -> float:
    mask = (frequency >= low) & (frequency < high)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(integrate.trapezoid(psd[mask], frequency[mask]))


def median_psd_db(
    frequency: np.ndarray,
    psd: np.ndarray,
    low: float,
    high: float,
) -> float:
    mask = (
        (frequency >= low)
        & (frequency < high)
        & np.isfinite(psd)
        & (psd > 0)
    )
    if not np.any(mask):
        return float("nan")
    return float(10.0 * np.log10(np.median(psd[mask])))


def line_noise_ratio_db(
    frequency: np.ndarray,
    psd: np.ndarray,
    line_frequency: float = MAINS_HZ,
) -> float:
    line_power = integrate_band(
        frequency, psd, line_frequency - 1.0, line_frequency + 1.0
    )
    left_background = integrate_band(
        frequency, psd, line_frequency - 4.0, line_frequency - 2.0
    )
    right_background = integrate_band(
        frequency, psd, line_frequency + 2.0, line_frequency + 4.0
    )
    background = np.nanmean([left_background, right_background])

    if (
        not np.isfinite(line_power)
        or not np.isfinite(background)
        or line_power <= 0
        or background <= 0
    ):
        return float("nan")

    return float(10.0 * np.log10(line_power / background))


def narrowband_peak_ratio_db(
    frequency: np.ndarray,
    psd: np.ndarray,
    center_frequency: float,
) -> float:
    """Power around a narrow peak relative to nearby local background."""
    peak_power = integrate_band(
        frequency,
        psd,
        center_frequency - 0.25,
        center_frequency + 0.25,
    )
    left_background = integrate_band(
        frequency,
        psd,
        center_frequency - 2.0,
        center_frequency - 0.75,
    )
    right_background = integrate_band(
        frequency,
        psd,
        center_frequency + 0.75,
        center_frequency + 2.0,
    )
    background = np.nanmean([left_background, right_background])

    if (
        not np.isfinite(peak_power)
        or not np.isfinite(background)
        or peak_power <= 0
        or background <= 0
    ):
        return float("nan")

    return float(10.0 * np.log10(peak_power / background))


def normalized_spectral_entropy(psd: np.ndarray) -> float:
    values = np.asarray(psd, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 2:
        return float("nan")
    probabilities = values / np.sum(values)
    return float(
        -np.sum(probabilities * np.log(probabilities)) / np.log(len(probabilities))
    )


def one_over_f_slope(
    frequency: np.ndarray,
    psd: np.ndarray,
    low: float = 2.0,
    high: float = 40.0,
) -> float:
    mask = (
        (frequency >= low)
        & (frequency <= high)
        & np.isfinite(psd)
        & (psd > 0)
        & (np.abs(frequency - MAINS_HZ) > 2.0)
    )
    if np.count_nonzero(mask) < 5:
        return float("nan")

    result = stats.linregress(
        np.log10(frequency[mask]),
        np.log10(psd[mask]),
    )
    return float(result.slope)


def robust_standard_deviation(x: np.ndarray) -> float:
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    return float(1.4826 * mad)


def iter_windows(
    n_samples: int,
    fs: float = TARGET_FS,
) -> Iterable[Tuple[int, int, int]]:
    window_samples = int(round(WINDOW_SECONDS * fs))
    step_samples = int(round(STEP_SECONDS * fs))
    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("WINDOW_SECONDS and STEP_SECONDS must be positive.")

    window_index = 0
    for start in range(0, n_samples - window_samples + 1, step_samples):
        yield window_index, start, start + window_samples
        window_index += 1


def compute_window_metrics(
    pre_notch: np.ndarray,
    post_notch: np.ndarray,
    signal_type: str,
) -> Dict[str, float]:
    f_pre, p_pre = welch_psd(pre_notch)
    f_post, p_post = welch_psd(post_notch)

    low = EEG_ANALYSIS_BAND[0] if signal_type == "eeg" else EMG_ANALYSIS_BAND[0]
    high = min(
        EEG_ANALYSIS_BAND[1] if signal_type == "eeg" else EMG_ANALYSIS_BAND[1],
        0.95 * TARGET_FS / 2.0,
    )

    total_pre = integrate_band(f_pre, p_pre, low, high)
    total_post = integrate_band(f_post, p_post, low, high)

    output: Dict[str, float] = {
        "rms_pre_notch_uv": float(np.sqrt(np.mean(pre_notch ** 2))),
        "rms_post_notch_uv": float(np.sqrt(np.mean(post_notch ** 2))),
        "robust_sd_post_notch_uv": robust_standard_deviation(post_notch),
        "peak_to_peak_post_notch_uv": float(np.ptp(post_notch)),
        "derivative_rms_uv_per_sample": float(
            np.sqrt(np.mean(np.diff(post_notch) ** 2))
        ),
        "total_power_pre_notch_uv2": total_pre,
        "total_power_post_notch_uv2": total_post,
        "line_noise_ratio_db": line_noise_ratio_db(f_pre, p_pre),
        "spectral_entropy": normalized_spectral_entropy(p_post),
    }

    if signal_type == "eeg":
        denominator = integrate_band(
            f_post, p_post, EEG_ANALYSIS_BAND[0], EEG_ANALYSIS_BAND[1]
        )
        output["one_over_f_slope_2_40hz"] = one_over_f_slope(f_post, p_post)
        for artifact_frequency in NARROWBAND_ARTIFACT_FREQUENCIES_HZ:
            frequency_label = str(artifact_frequency).replace(".", "_")
            output[f"narrowband_{frequency_label}hz_ratio_db"] = (
                narrowband_peak_ratio_db(f_post, p_post, artifact_frequency)
            )

        for band_name, (band_low, band_high) in EEG_BANDS.items():
            absolute_power = integrate_band(f_post, p_post, band_low, band_high)
            output[f"{band_name}_power_uv2"] = absolute_power
            output[f"{band_name}_relative_power"] = (
                float(absolute_power / denominator)
                if np.isfinite(absolute_power)
                and np.isfinite(denominator)
                and denominator > 0
                else float("nan")
            )
    else:
        emg_low = 20.0
        emg_high = min(100.0, 0.95 * TARGET_FS / 2.0)
        emg_power = integrate_band(f_post, p_post, emg_low, emg_high)
        output["emg_20_100_power_uv2"] = emg_power

        mask = (
            (f_post >= emg_low)
            & (f_post <= emg_high)
            & np.isfinite(p_post)
            & (p_post >= 0)
        )
        if np.count_nonzero(mask) >= 2 and np.sum(p_post[mask]) > 0:
            f_emg = f_post[mask]
            p_emg = p_post[mask]
            output["emg_mean_frequency_hz"] = float(
                np.sum(f_emg * p_emg) / np.sum(p_emg)
            )
            cumulative = np.cumsum(p_emg)
            output["emg_median_frequency_hz"] = float(
                f_emg[np.searchsorted(cumulative, cumulative[-1] / 2.0)]
            )
        else:
            output["emg_mean_frequency_hz"] = float("nan")
            output["emg_median_frequency_hz"] = float("nan")

    return output


def robust_artifact_flags(group: pd.DataFrame) -> np.ndarray:
    flags = np.zeros(len(group), dtype=bool)

    for column in ["rms_post_notch_uv", "derivative_rms_uv_per_sample"]:
        values = group[column].to_numpy(dtype=float)
        median = np.nanmedian(values)
        mad = np.nanmedian(np.abs(values - median))
        if np.isfinite(mad) and mad > 0:
            robust_threshold = median + 6.0 * 1.4826 * mad
            flags |= values > robust_threshold

    flags |= group["robust_sd_post_notch_uv"].to_numpy(dtype=float) < 1e-12

    line_noise = group["line_noise_ratio_db"].to_numpy(dtype=float)
    flags |= np.isfinite(line_noise) & (line_noise > LINE_NOISE_ARTIFACT_DB)

    finite_line_noise = line_noise[np.isfinite(line_noise)]
    if len(finite_line_noise):
        line_median = np.nanmedian(finite_line_noise)
        line_mad = np.nanmedian(np.abs(finite_line_noise - line_median))
        if np.isfinite(line_mad) and line_mad > 0:
            line_threshold = line_median + 6.0 * 1.4826 * line_mad
            flags |= line_noise > line_threshold

    if str(group["signal_type"].iloc[0]) == "eeg":
        for artifact_frequency in NARROWBAND_ARTIFACT_FREQUENCIES_HZ:
            frequency_label = str(artifact_frequency).replace(".", "_")
            column = f"narrowband_{frequency_label}hz_ratio_db"
            if column not in group.columns:
                continue
            ratio = group[column].to_numpy(dtype=float)
            flags |= (
                np.isfinite(ratio)
                & (ratio > NARROWBAND_ARTIFACT_RATIO_DB)
            )

    return flags


# =============================================================================
# 8. ANALYZE RECORDINGS
# =============================================================================

def preprocess_recording(
    recording: LoadedRecording,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, np.ndarray]]:
    """
    Return:
        window rows,
        PSD rows,
        representative signals
    """
    window_rows: List[Dict[str, object]] = []
    psd_rows: List[Dict[str, object]] = []
    representative: Dict[str, np.ndarray] = {}

    channels: List[Tuple[str, str, np.ndarray]] = []
    for channel_index, channel_name in enumerate(recording.eeg_names):
        channels.append(("eeg", channel_name, recording.eeg_uv[:, channel_index]))
    channels.append(("emg", recording.emg_name, recording.emg_uv))

    for signal_type, channel_name, raw_signal in channels:
        print(
            f"  Processing {recording.system} | {recording.recording_id} | "
            f"{signal_type.upper()} | {channel_name}"
        )

        processed = preprocess_one_signal(raw_signal, recording.fs, signal_type)
        pre_notch = np.asarray(processed["pre_notch"], dtype=np.float64)
        post_notch = np.asarray(processed["post_notch"], dtype=np.float64)

        for window_index, start, end in iter_windows(len(post_notch)):
            metrics = compute_window_metrics(
                pre_notch[start:end],
                post_notch[start:end],
                signal_type,
            )
            row: Dict[str, object] = {
                "system": recording.system,
                "recording_id": recording.recording_id,
                "source_file": recording.source_file,
                "recording_qc_status": (
                    "retained_with_qc_note"
                    if recording.recording_id in RETAINED_WIRELESS_QC_NOTES
                    else "standard"
                ),
                "recording_qc_note": RETAINED_WIRELESS_QC_NOTES.get(
                    recording.recording_id,
                    "",
                ),
                "signal_type": signal_type,
                "channel_name": channel_name,
                "window_index": window_index,
                "window_start_s": start / TARGET_FS,
                "window_end_s": end / TARGET_FS,
                "original_fs_hz": recording.fs,
                "analysis_fs_hz": TARGET_FS,
                "source_valid_sample_ratio": recording.meta.source_valid_sample_ratio,
                "timestamp_duplicate_fraction": recording.meta.timestamp_duplicate_fraction,
                "timestamp_gap_fraction": recording.meta.timestamp_gap_fraction,
                "sample_coverage_ratio": recording.meta.sample_coverage_ratio,
                "max_gap_ms": recording.meta.max_gap_ms,
            }
            row.update(metrics)
            window_rows.append(row)

            # Store window PSD so artifact windows can be removed before
            # recording-level PSD curves are exported or plotted.
            f, pxx = welch_psd(pre_notch[start:end])
            keep = (f >= 0.1) & (f <= min(120.0, TARGET_FS / 2.0))
            for frequency, power in zip(f[keep], pxx[keep]):
                psd_rows.append(
                    {
                        "system": recording.system,
                        "recording_id": recording.recording_id,
                        "source_file": recording.source_file,
                        "recording_qc_status": row["recording_qc_status"],
                        "recording_qc_note": row["recording_qc_note"],
                        "signal_type": signal_type,
                        "channel_name": channel_name,
                        "window_index": window_index,
                        "window_start_s": start / TARGET_FS,
                        "window_end_s": end / TARGET_FS,
                        "frequency_hz": float(frequency),
                        "psd_uv2_per_hz": float(power),
                    }
                )

        representative_key = f"{signal_type}::{channel_name}"
        representative_samples = int(
            round(
                (
                    REPRESENTATIVE_START_SECONDS
                    + REPRESENTATIVE_DURATION_SECONDS
                )
                * TARGET_FS
            )
        )
        representative[representative_key] = post_notch[:representative_samples].copy()

        # Release per-channel temporary arrays before moving to the next channel.
        del pre_notch, post_notch, processed
        gc.collect()

    return window_rows, psd_rows, representative


def add_artifact_and_quiet_labels(window_df: pd.DataFrame) -> pd.DataFrame:
    output = window_df.copy()
    output["artifact_flag"] = False
    output["quiet_window"] = False
    output["activity_to_quiet_db"] = np.nan

    group_columns = ["system", "recording_id", "signal_type", "channel_name"]

    for _, indices in output.groupby(group_columns).groups.items():
        group = output.loc[indices]
        flags = robust_artifact_flags(group)
        output.loc[indices, "artifact_flag"] = flags

        clean = output.loc[indices]
        clean = clean[
            (~clean["artifact_flag"])
            & np.isfinite(clean["rms_post_notch_uv"])
        ]
        if clean.empty:
            continue

        quiet_cutoff = clean["rms_post_notch_uv"].quantile(QUIET_FRACTION)
        quiet_indices = clean.index[
            clean["rms_post_notch_uv"] <= quiet_cutoff
        ]
        output.loc[quiet_indices, "quiet_window"] = True

        quiet_rms = float(
            output.loc[quiet_indices, "rms_post_notch_uv"].median()
        )
        if quiet_rms > 0:
            output.loc[indices, "activity_to_quiet_db"] = (
                20.0
                * np.log10(
                    output.loc[indices, "rms_post_notch_uv"] / quiet_rms
                )
            )

    return output


def select_balanced_windows(window_df: pd.DataFrame) -> pd.DataFrame:
    """Select identical, uniformly distributed window counts per recording."""
    if not BALANCE_WINDOWS_ACROSS_RECORDINGS or window_df.empty:
        return window_df.copy()

    counts = (
        window_df[["system", "recording_id", "window_index"]]
        .drop_duplicates()
        .groupby(["system", "recording_id"])["window_index"]
        .nunique()
    )
    if counts.empty or int(counts.min()) < 1:
        raise ValueError("Cannot create a balanced window set.")

    common_count = min(int(counts.min()), MAX_BALANCED_WINDOWS_PER_RECORDING)
    selected_parts: List[pd.DataFrame] = []
    for _, group in window_df.groupby(["system", "recording_id"], sort=False):
        available = np.sort(group["window_index"].unique())
        positions = np.linspace(0, len(available) - 1, common_count)
        selected_indices = available[np.round(positions).astype(int)]
        selected_parts.append(group[group["window_index"].isin(selected_indices)])

    output = pd.concat(selected_parts, ignore_index=True)
    output["balanced_window_count_per_recording"] = common_count
    return output


def aggregate_clean_window_psd(
    window_psd_df: pd.DataFrame,
    labeled_window_df: pd.DataFrame,
) -> pd.DataFrame:
    """Average PSD only across windows that passed artifact rejection."""
    if window_psd_df.empty:
        return window_psd_df.copy()

    key_columns = [
        "system",
        "recording_id",
        "source_file",
        "signal_type",
        "channel_name",
        "window_index",
    ]
    label_columns = key_columns + ["artifact_flag"]
    labels = labeled_window_df[label_columns].drop_duplicates()
    merged = window_psd_df.merge(labels, on=key_columns, how="left")
    clean = merged[merged["artifact_flag"].fillna(False) == False].copy()

    group_columns = [
        "system",
        "recording_id",
        "source_file",
        "recording_qc_status",
        "recording_qc_note",
        "signal_type",
        "channel_name",
        "frequency_hz",
    ]
    if clean.empty:
        return pd.DataFrame(columns=group_columns + [
            "psd_uv2_per_hz",
            "psd_db_uv2_per_hz",
            "n_clean_psd_windows",
        ])

    output = (
        clean.groupby(group_columns, dropna=False)
        .agg(
            psd_uv2_per_hz=("psd_uv2_per_hz", "mean"),
            n_clean_psd_windows=("window_index", "nunique"),
        )
        .reset_index()
    )
    output["psd_db_uv2_per_hz"] = np.where(
        output["psd_uv2_per_hz"] > 0,
        10.0 * np.log10(output["psd_uv2_per_hz"]),
        np.nan,
    )
    return output


def summarize_channel_recordings(window_df: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "system",
        "recording_id",
        "source_file",
        "recording_qc_status",
        "recording_qc_note",
        "signal_type",
        "channel_name",
    ]

    metric_columns = [
        column
        for column in window_df.select_dtypes(include=[np.number]).columns
        if column
        not in {
            "window_index",
            "window_start_s",
            "window_end_s",
            "artifact_flag",
            "quiet_window",
        }
    ]

    rows: List[Dict[str, object]] = []

    for keys, group in window_df.groupby(group_columns, dropna=False):
        row: Dict[str, object] = dict(zip(group_columns, keys))
        row["n_windows"] = int(len(group))
        row["artifact_rate"] = float(group["artifact_flag"].mean())
        row["usable_window_fraction"] = float((~group["artifact_flag"]).mean())
        row["quiet_window_fraction"] = float(group["quiet_window"].mean())

        clean = group[~group["artifact_flag"]]
        if clean.empty:
            clean = group

        for column in metric_columns:
            values = pd.to_numeric(clean[column], errors="coerce")
            row[f"{column}_median"] = (
                float(values.median()) if values.notna().any() else float("nan")
            )
            row[f"{column}_q25"] = (
                float(values.quantile(0.25))
                if values.notna().any()
                else float("nan")
            )
            row[f"{column}_q75"] = (
                float(values.quantile(0.75))
                if values.notna().any()
                else float("nan")
            )

        quiet = group[group["quiet_window"] & ~group["artifact_flag"]]
        row["quiet_rms_uv"] = (
            float(quiet["rms_post_notch_uv"].median())
            if not quiet.empty
            else float("nan")
        )
        rms_values_all = pd.to_numeric(
            clean["rms_post_notch_uv"], errors="coerce"
        ).dropna()
        row["rms_robust_cv"] = (
            float(
                (rms_values_all.quantile(0.75) - rms_values_all.quantile(0.25))
                / rms_values_all.median()
            )
            if len(rms_values_all) and rms_values_all.median() > 0
            else float("nan")
        )
        entropy_values = pd.to_numeric(
            clean["spectral_entropy"], errors="coerce"
        ).dropna()
        row["spectral_entropy_iqr"] = (
            float(entropy_values.quantile(0.75) - entropy_values.quantile(0.25))
            if len(entropy_values)
            else float("nan")
        )

        if row["signal_type"] == "emg":
            rms_values = pd.to_numeric(
                clean["rms_post_notch_uv"], errors="coerce"
            ).dropna()
            if len(rms_values) and row["quiet_rms_uv"] > 0:
                p90 = float(rms_values.quantile(0.90))
                row["emg_p90_to_quiet_db"] = float(
                    20.0 * np.log10(p90 / row["quiet_rms_uv"])
                )
            else:
                row["emg_p90_to_quiet_db"] = float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


def collapse_to_recording_level(channel_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create one EEG row and one EMG row per recording.

    Wireless EEG has six channels, so its recording-level value is the median
    across the six channel summaries. Commercial EEG has one channel and is
    retained directly. This prevents the six wireless channels from being
    treated as six independent animals.
    """
    id_columns = [
        "system",
        "recording_id",
        "source_file",
        "recording_qc_status",
        "recording_qc_note",
        "signal_type",
    ]
    numeric_columns = list(
        channel_df.select_dtypes(include=[np.number]).columns
    )

    rows: List[Dict[str, object]] = []
    for keys, group in channel_df.groupby(id_columns, dropna=False):
        row: Dict[str, object] = dict(zip(id_columns, keys))
        row["n_channels_aggregated"] = int(len(group))
        row["channel_names"] = ",".join(group["channel_name"].astype(str))
        for column in numeric_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            row[column] = (
                float(values.median()) if values.notna().any() else float("nan")
            )
        rows.append(row)

    return pd.DataFrame(rows)


def make_group_summary(recording_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "quiet_rms_uv",
        "usable_window_fraction",
        "rms_robust_cv",
        "spectral_entropy_iqr",
        "spectral_entropy_median",
        "one_over_f_slope_2_40hz_median",
        "delta_relative_power_median",
        "theta_relative_power_median",
        "alpha_relative_power_median",
        "beta_relative_power_median",
        "emg_20_100_power_uv2_median",
        "emg_mean_frequency_hz_median",
        "emg_median_frequency_hz_median",
        "emg_p90_to_quiet_db",
    ]

    rows: List[Dict[str, object]] = []
    for (system_name, signal_type), group in recording_df.groupby(
        ["system", "signal_type"]
    ):
        for metric in metrics:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue

            rows.append(
                {
                    "system": system_name,
                    "signal_type": signal_type,
                    "metric": metric,
                    "n_recordings": int(len(values)),
                    "median": float(values.median()),
                    "q25": float(values.quantile(0.25)),
                    "q75": float(values.quantile(0.75)),
                    "mean": float(values.mean()),
                    "std": (
                        float(values.std(ddof=1))
                        if len(values) > 1
                        else float("nan")
                    ),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )

    return pd.DataFrame(rows)


def make_wireless_capability_metrics(
    recordings: Sequence[LoadedRecording],
    channel_df: pd.DataFrame,
    psd_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize capabilities unique to the six-channel wireless recordings."""
    rows: List[Dict[str, object]] = []
    for recording in recordings:
        if recording.system != "wireless":
            continue

        channels = channel_df[
            (channel_df["system"] == "wireless")
            & (channel_df["recording_id"] == recording.recording_id)
            & (channel_df["signal_type"] == "eeg")
        ]
        required = [
            "quiet_rms_uv",
            "spectral_entropy_median",
            "one_over_f_slope_2_40hz_median",
        ]
        analyzable = channels[required].apply(
            lambda column: pd.to_numeric(column, errors="coerce")
        ).notna().all(axis=1)

        psd = psd_df[
            (psd_df["system"] == "wireless")
            & (psd_df["recording_id"] == recording.recording_id)
            & (psd_df["signal_type"] == "eeg")
            & (psd_df["frequency_hz"] >= 1.0)
            & (psd_df["frequency_hz"] <= EEG_ANALYSIS_BAND[1])
        ]
        pivot = psd.pivot_table(
            index="frequency_hz",
            columns="channel_name",
            values="psd_uv2_per_hz",
            aggfunc="mean",
        )
        median_pairwise_correlation = float("nan")
        if pivot.shape[1] >= 2:
            log_psd = np.log10(pivot.clip(lower=np.finfo(float).tiny))
            correlation = log_psd.corr().to_numpy(dtype=float)
            upper = correlation[np.triu_indices_from(correlation, k=1)]
            median_pairwise_correlation = float(np.nanmedian(upper))

        rows.append(
            {
                "recording_id": recording.recording_id,
                "duration_min": recording.meta.duration_s / 60.0,
                "eeg_channel_count": int(len(channels)),
                "analyzable_eeg_channel_count": int(analyzable.sum()),
                "analyzable_eeg_channel_fraction": float(analyzable.mean()),
                "median_pairwise_log_psd_correlation_1_40hz": median_pairwise_correlation,
                "sample_coverage_ratio": recording.meta.sample_coverage_ratio,
                "finite_sample_ratio": recording.meta.source_valid_sample_ratio,
                "unique_timestamp_ratio": 1.0
                - recording.meta.timestamp_duplicate_fraction,
                "timestamp_duplicate_fraction": recording.meta.timestamp_duplicate_fraction,
                "timestamp_gap_fraction": recording.meta.timestamp_gap_fraction,
                "max_gap_ms": recording.meta.max_gap_ms,
                "channel_minutes": len(channels) * recording.meta.duration_s / 60.0,
            }
        )
    return pd.DataFrame(rows)


def canonical_wireless_recording_id(recording_id: str) -> str:
    return WIRELESS_RECORDING_ALIASES.get(str(recording_id), str(recording_id))


def wireless_source_priority(source_file: str) -> int:
    text = str(source_file).replace("\\", "/").lower()
    if "/data_exploration/" in text:
        return 2
    if "/fig4/social/" in text or "/data_social/" in text:
        return 1
    return 0


def filter_to_selected_wireless_sources(
    df: pd.DataFrame,
    selected_sources: Sequence[str],
) -> pd.DataFrame:
    if df.empty or "system" not in df.columns or "source_file" not in df.columns:
        return df.copy()
    selected = set(selected_sources)
    keep = (df["system"] != "wireless") | df["source_file"].astype(str).isin(selected)
    return df.loc[keep].copy()


def select_wireless_recording_sources(
    recording_df: pd.DataFrame,
    target_count: Optional[int],
    output_path: Path,
) -> List[str]:
    """Keep the best wireless recordings while avoiding known duplicate aliases."""
    wireless_eeg = recording_df[
        (recording_df["system"] == "wireless")
        & (recording_df["signal_type"] == "eeg")
    ].copy()
    if wireless_eeg.empty:
        pd.DataFrame().to_csv(output_path, index=False, encoding="utf-8-sig")
        return []

    wireless_eeg["canonical_recording_id"] = wireless_eeg["recording_id"].map(
        canonical_wireless_recording_id
    )
    wireless_eeg["source_priority"] = wireless_eeg["source_file"].map(
        wireless_source_priority
    )

    n_windows = pd.to_numeric(wireless_eeg["n_windows"], errors="coerce").fillna(0.0)
    usable = pd.to_numeric(
        wireless_eeg["usable_window_fraction"], errors="coerce"
    ).fillna(0.0)
    coverage = pd.to_numeric(
        wireless_eeg.get("sample_coverage_ratio_median", 1.0),
        errors="coerce",
    ).fillna(1.0)
    max_gap_ms = pd.to_numeric(
        wireless_eeg.get("max_gap_ms_median", 0.0),
        errors="coerce",
    ).fillna(0.0)
    clean_windows = n_windows * usable

    qc_penalty = (
        wireless_eeg["recording_qc_status"]
        .eq("retained_with_qc_note")
        .astype(float)
        * 0.10
    )
    source_penalty = wireless_eeg["source_priority"].astype(float) * 0.20
    wireless_eeg["selection_clean_windows"] = clean_windows
    wireless_eeg["selection_score"] = (
        usable * 3.0
        + np.log1p(clean_windows) * 0.35
        + coverage * 0.70
        - np.minimum(max_gap_ms / 1000.0, 1.0) * 0.40
        - qc_penalty
        - source_penalty
    )

    deduped_parts: List[pd.DataFrame] = []
    for _, group in wireless_eeg.groupby("canonical_recording_id", sort=False):
        best = group.sort_values(
            [
                "selection_score",
                "selection_clean_windows",
                "usable_window_fraction",
                "source_priority",
            ],
            ascending=[False, False, False, True],
        ).head(1)
        deduped_parts.append(best)
    deduped = pd.concat(deduped_parts, ignore_index=True)
    deduped = deduped.sort_values(
        ["selection_score", "selection_clean_windows", "recording_id"],
        ascending=[False, False, True],
    )

    selected = deduped if target_count is None else deduped.head(int(target_count))
    selected_sources = selected["source_file"].astype(str).tolist()
    selected_set = set(selected_sources)

    audit = wireless_eeg.copy()
    audit["selection_status"] = np.where(
        audit["source_file"].astype(str).isin(selected_set),
        "selected",
        "not_selected",
    )
    selected_canonical = set(selected["canonical_recording_id"].astype(str))
    audit["selection_reason"] = ""
    audit.loc[
        (audit["selection_status"] == "not_selected")
        & audit["canonical_recording_id"].astype(str).isin(selected_canonical),
        "selection_reason",
    ] = "duplicate_or_lower_priority_alias"
    audit.loc[
        (audit["selection_status"] == "not_selected")
        & (audit["selection_reason"] == ""),
        "selection_reason",
    ] = "ranked_below_target_wireless_count"
    audit.loc[audit["selection_status"] == "selected", "selection_reason"] = (
        f"top_{len(selected_sources)}_wireless_recordings_by_qc_score"
    )
    audit = audit.sort_values(
        ["selection_status", "selection_score"],
        ascending=[False, False],
    )
    audit.to_csv(output_path, index=False, encoding="utf-8-sig")
    return selected_sources



def safe_filename(value: str) -> str:
    """Return a Windows-safe filename component."""
    text = str(value)
    for char in '<>:"/\\|?*':
        text = text.replace(char, "_")
    return text.strip().strip(".") or "recording"


def save_per_recording_outputs(
    window_df: pd.DataFrame,
    channel_df: pd.DataFrame,
    recording_df: pd.DataFrame,
    psd_df: pd.DataFrame,
    output_root: Path,
) -> None:
    """Save complete tables for every successfully analyzed recording."""
    output_root.mkdir(parents=True, exist_ok=True)

    recording_keys = (
        recording_df[["system", "recording_id"]]
        .drop_duplicates()
        .sort_values(["system", "recording_id"])
    )

    index_rows: List[Dict[str, object]] = []

    for _, key_row in recording_keys.iterrows():
        system_name = str(key_row["system"])
        recording_id = str(key_row["recording_id"])
        folder_name = f"{safe_filename(system_name)}__{safe_filename(recording_id)}"
        folder = output_root / folder_name
        folder.mkdir(parents=True, exist_ok=True)

        window_subset = window_df[
            (window_df["system"] == system_name)
            & (window_df["recording_id"] == recording_id)
        ].copy()
        channel_subset = channel_df[
            (channel_df["system"] == system_name)
            & (channel_df["recording_id"] == recording_id)
        ].copy()
        recording_subset = recording_df[
            (recording_df["system"] == system_name)
            & (recording_df["recording_id"] == recording_id)
        ].copy()
        psd_subset = psd_df[
            (psd_df["system"] == system_name)
            & (psd_df["recording_id"] == recording_id)
        ].copy()

        window_subset.to_csv(
            folder / "window_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        channel_subset.to_csv(
            folder / "channel_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        recording_subset.to_csv(
            folder / "recording_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        psd_subset.to_csv(
            folder / "psd.csv",
            index=False,
            encoding="utf-8-sig",
        )

        index_rows.append(
            {
                "system": system_name,
                "recording_id": recording_id,
                "output_folder": str(folder),
                "n_window_rows": int(len(window_subset)),
                "n_channel_summary_rows": int(len(channel_subset)),
                "n_recording_summary_rows": int(len(recording_subset)),
                "n_psd_rows": int(len(psd_subset)),
            }
        )

    pd.DataFrame(index_rows).to_csv(
        output_root / "per_recording_index.csv",
        index=False,
        encoding="utf-8-sig",
    )


def plot_per_recording_psd_files(
    psd_df: pd.DataFrame,
    output_root: Path,
) -> None:
    """Create one EEG/EMG PSD figure for every recording."""
    output_root.mkdir(parents=True, exist_ok=True)

    for (system_name, recording_id), group in psd_df.groupby(
        ["system", "recording_id"], sort=True
    ):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

        for axis, signal_type, x_limits in [
            (axes[0], "eeg", EEG_ANALYSIS_BAND),
            (axes[1], "emg", EMG_ANALYSIS_BAND),
        ]:
            subset = group[group["signal_type"] == signal_type]
            if subset.empty:
                axis.set_axis_off()
                continue

            channel_names = list(subset["channel_name"].drop_duplicates())
            for channel_name, channel_group in subset.groupby("channel_name"):
                color_index = channel_names.index(channel_name)
                curve = (
                    channel_group.groupby("frequency_hz")[
                        "psd_db_uv2_per_hz"
                    ]
                    .mean()
                    .sort_index()
                )
                axis.plot(
                    curve.index,
                    curve.values,
                    color=CHANNEL_COLORS[color_index % len(CHANNEL_COLORS)],
                    linewidth=1.1,
                    label=str(channel_name),
                )

            axis.set_xlim(x_limits[0], x_limits[1])
            axis.set_xlabel("Frequency (Hz)")
            axis.set_ylabel("PSD (dB µV²/Hz)")
            axis.set_title(signal_type.upper())
            axis.grid(True, color=GRID_COLOR, alpha=0.55)
            axis.legend(fontsize=7, frameon=False)

        fig.suptitle(f"{system_name} | {recording_id}", y=1.02)
        fig.tight_layout()

        filename = (
            f"{safe_filename(system_name)}__"
            f"{safe_filename(recording_id)}__PSD"
        )
        fig.savefig(
            (output_root / filename).with_suffix(".png"),
            dpi=300,
            bbox_inches="tight",
        )
        fig.savefig(
            (output_root / filename).with_suffix(".pdf"),
            bbox_inches="tight",
        )
        plt.close(fig)

# =============================================================================
# 9. PLOTTING
# =============================================================================

def save_current_figure(base_path: Path) -> None:
    plt.tight_layout()
    plt.savefig(base_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def display_system_name(system_name: str) -> str:
    return SYSTEM_DISPLAY_NAMES.get(str(system_name), str(system_name))


def darker_color(color: str, factor: float = 0.72) -> Tuple[float, float, float]:
    rgb = np.asarray(to_rgb(color), dtype=float)
    return tuple(np.clip(rgb * factor, 0.0, 1.0))


def _plot_recording_psd_legacy(
    psd_df: pd.DataFrame,
    signal_type: str,
    output_base: Path,
) -> None:
    subset = psd_df[psd_df["signal_type"] == signal_type].copy()
    if subset.empty:
        return

    plt.figure(figsize=(8.2, 5.5))

    # Wireless: first aggregate six channels within each recording in linear
    # power, then display each recording plus the across-recording median.
    wireless = subset[subset["system"] == "wireless"]
    wireless_recording_curves: List[pd.Series] = []

    for recording_index, (recording_id, group) in enumerate(
        wireless.groupby("recording_id")
    ):
        pivot = group.pivot_table(
            index="frequency_hz",
            columns="channel_name",
            values="psd_uv2_per_hz",
            aggfunc="mean",
        ).sort_index()
        if pivot.empty:
            continue
        linear_median = pivot.median(axis=1)
        db_curve = 10.0 * np.log10(linear_median.clip(lower=np.finfo(float).tiny))
        wireless_recording_curves.append(db_curve.rename(recording_id))
        plt.plot(
            db_curve.index,
            db_curve.values,
            color=SCI_PALETTE[recording_index % len(SCI_PALETTE)],
            alpha=0.35,
            linewidth=1.0,
            label=f"Wireless {recording_id}",
        )

    if wireless_recording_curves:
        wireless_matrix = pd.concat(wireless_recording_curves, axis=1)
        wireless_median = wireless_matrix.median(axis=1)
        plt.plot(
            wireless_median.index,
            wireless_median.values,
            color=MEDIAN_COLOR,
            linewidth=2.8,
            label="Wireless median",
        )

    commercial = subset[subset["system"] == "commercial"]
    for recording_index, (recording_id, group) in enumerate(
        commercial.groupby("recording_id")
    ):
        curve = group.groupby("frequency_hz")["psd_db_uv2_per_hz"].mean().sort_index()
        plt.plot(
            curve.index,
            curve.values,
            color=SCI_PALETTE[(recording_index + 1) % len(SCI_PALETTE)],
            linewidth=2.3,
            linestyle="--",
            label=f"Commercial_wired {recording_id}",
        )

    x_low = EEG_ANALYSIS_BAND[0] if signal_type == "eeg" else EMG_ANALYSIS_BAND[0]
    x_high = EEG_ANALYSIS_BAND[1] if signal_type == "eeg" else EMG_ANALYSIS_BAND[1]
    plt.xlim(x_low, x_high)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (dB µV²/Hz)")
    plt.title(f"{signal_type.upper()} power spectral density")
    plt.grid(True, color=GRID_COLOR, alpha=0.55)
    plt.legend(fontsize=7, ncol=2, frameon=False)
    save_current_figure(output_base)


def plot_recording_psd(
    psd_df: pd.DataFrame,
    signal_type: str,
    output_base: Path,
    *,
    png_only: bool = False,
    panel_letter: str | None = None,
) -> None:
    """Plot wireless and commercial_wired PSD distributions on one flat panel."""
    subset = psd_df[psd_df["signal_type"] == signal_type].copy()
    if subset.empty:
        return

    x_low = EEG_ANALYSIS_BAND[0] if signal_type == "eeg" else EMG_ANALYSIS_BAND[0]
    x_high = EEG_ANALYSIS_BAND[1] if signal_type == "eeg" else EMG_ANALYSIS_BAND[1]
    figure, axis = plt.subplots(1, 1, figsize=(3.75, 1.65))
    figure.patch.set_facecolor("white")
    axis.set_facecolor("white")
    visible_values: List[np.ndarray] = []
    psd_colors = {"wireless": "#A1A9D0", "commercial": "#F0988C"}
    band_quantiles = (0.25, 0.75)
    band_label = "25-75% range"
    individual_alpha = 0.13 if signal_type == "eeg" else 0.025
    individual_linewidth = 0.38 if signal_type == "eeg" else 0.20
    band_alpha = 0.18 if signal_type == "eeg" else 0.075

    for system_name in ["wireless", "commercial"]:
        recording_curves: List[pd.Series] = []
        system_subset = subset[subset["system"] == system_name]
        system_color = psd_colors.get(system_name, SYSTEM_COLORS[system_name])
        display_name = display_system_name(system_name)

        for recording_id, group in system_subset.groupby("recording_id", sort=True):
            if system_name == "wireless":
                pivot = group.pivot_table(
                    index="frequency_hz",
                    columns="channel_name",
                    values="psd_uv2_per_hz",
                    aggfunc="mean",
                ).sort_index()
                if pivot.empty:
                    continue
                linear_median = pivot.median(axis=1)
                curve = 10.0 * np.log10(
                    linear_median.clip(lower=np.finfo(float).tiny)
                )
            else:
                curve = (
                    group.groupby("frequency_hz")["psd_db_uv2_per_hz"]
                    .mean()
                    .sort_index()
                )

            curve = smooth_psd_curve(curve, signal_type)

            curve = curve.rename(str(recording_id))
            recording_curves.append(curve)
            visible = curve[(curve.index >= x_low) & (curve.index <= x_high)]
            visible_values.append(visible.to_numpy(dtype=float))
            axis.plot(
                curve.index,
                curve.values,
                color=system_color,
                linewidth=individual_linewidth,
                alpha=individual_alpha,
                zorder=1,
            )

        if recording_curves:
            recording_matrix = pd.concat(recording_curves, axis=1)
            median_curve = recording_matrix.median(axis=1)
            q25_curve = recording_matrix.quantile(band_quantiles[0], axis=1)
            q75_curve = recording_matrix.quantile(band_quantiles[1], axis=1)
            visible = median_curve[
                (median_curve.index >= x_low) & (median_curve.index <= x_high)
            ]
            visible_values.append(visible.to_numpy(dtype=float))
            axis.fill_between(
                median_curve.index.to_numpy(dtype=float),
                q25_curve.to_numpy(dtype=float),
                q75_curve.to_numpy(dtype=float),
                color=system_color,
                alpha=band_alpha,
                linewidth=0,
                label=f"{display_name} {band_label}",
                zorder=2,
            )
            axis.plot(
                median_curve.index,
                median_curve.values,
                color=system_color,
                linewidth=1.15,
                label=f"{display_name} median",
                zorder=10,
            )

    if panel_letter is None:
        panel_letter = {"eeg": "e", "emg": "b"}.get(signal_type, "")
    if panel_letter:
        axis.text(
            -0.13,
            1.03,
            panel_letter,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )
    axis.set_xlim(x_low, x_high)
    axis.set_xlabel("Frequency (Hz)", fontsize=6.5)
    axis.set_ylabel(r"PSD (dB $\mu$V$^2$/Hz)", fontsize=6.5)
    axis.grid(False)
    axis.tick_params(axis="both", labelsize=6.2, width=0.7, length=2.5)
    for spine in axis.spines.values():
        spine.set_linewidth(0.7)
    axis.legend(
        loc="upper right",
        fontsize=4.6,
        frameon=False,
        ncol=2,
        handlelength=1.35,
        columnspacing=0.75,
        handletextpad=0.35,
        borderaxespad=0.25,
        labelspacing=0.25,
    )

    finite_groups = [
        values[np.isfinite(values)] for values in visible_values if values.size
    ]
    if signal_type == "emg":
        axis.set_ylim(-8.0, 40.5)
        axis.set_yticks([0, 10, 20, 30, 40])
    elif finite_groups:
        finite_values = np.concatenate(finite_groups)
        y_low, y_high = np.nanpercentile(finite_values, [1.0, 99.0])
        padding = max(3.0, 0.08 * (y_high - y_low))
        axis.set_ylim(y_low - padding, y_high + padding)

    figure.tight_layout(pad=0.45)
    figure.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    if not png_only:
        figure.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def box_scatter(
    ax: plt.Axes,
    recording_df: pd.DataFrame,
    signal_type: str,
    metric: str,
    ylabel: str,
) -> None:
    groups: List[np.ndarray] = []
    labels: List[str] = []

    for system_name in ["wireless", "commercial"]:
        values = pd.to_numeric(
            recording_df.loc[
                (recording_df["signal_type"] == signal_type)
                & (recording_df["system"] == system_name),
                metric,
            ],
            errors="coerce",
        ).dropna().to_numpy()

        if len(values):
            groups.append(values)
            labels.append(display_system_name(system_name))

    if not groups:
        ax.set_axis_off()
        return

    draw_compact_raincloud(ax, groups, labels, ylabel, signal_type.upper())


def draw_compact_raincloud(
    ax: plt.Axes,
    groups: Sequence[np.ndarray],
    labels: Sequence[str],
    ylabel: str,
    title: Optional[str] = None,
) -> None:
    """Draw compact dots + box/whisker + half-density raincloud plot."""
    positions = np.linspace(1.0, 1.7, len(groups))
    colors = [
        SYSTEM_COLORS.get(str(label).lower(), SCI_PALETTE[index % len(SCI_PALETTE)])
        for index, label in enumerate(labels)
    ]

    for position, values, color in zip(positions, groups, colors):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) >= 3 and np.nanmax(values) > np.nanmin(values):
            y_grid = np.linspace(np.nanmin(values), np.nanmax(values), 160)
            density = stats.gaussian_kde(values)(y_grid)
            density = density / max(np.nanmax(density), np.finfo(float).tiny)
            width = 0.20 * density
            ax.fill_betweenx(
                y_grid,
                position + 0.04,
                position + 0.04 + width,
                color=color,
                alpha=0.28,
                linewidth=0,
                zorder=1,
            )

    box = ax.boxplot(
        groups,
        positions=positions,
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#000000", "linewidth": 1.6, "linestyle": "--"},
        whiskerprops={"color": "#000000", "linewidth": 1.4},
        capprops={"color": "#000000", "linewidth": 1.4},
        boxprops={"color": "#000000", "linewidth": 1.4},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.22)
        patch.set_edgecolor("#000000")
        patch.set_linewidth(1.4)

    for position, values, color in zip(positions, groups, colors):
        if len(values) == 1:
            jitter = np.array([0.0])
        else:
            jitter = np.linspace(-0.055, 0.055, len(values))
        ax.scatter(
            np.full(len(values), position - 0.15) + jitter,
            values,
            s=30,
            color=darker_color(color, 0.75),
            edgecolor="white",
            linewidth=0.45,
            alpha=0.90,
            zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.set_xlim(positions[0] - 0.45, positions[-1] + 0.55)
    ax.grid(True, axis="y", color=GRID_COLOR, alpha=0.55)


def short_recording_label(recording_id: str) -> str:
    text = str(recording_id)
    if text.startswith("20260511_215259_2"):
        return "Mouse 2"
    if text.startswith("20260512_175528_4"):
        return "Mouse 4"
    if text.startswith("20260601_224624_7"):
        return "Mouse 7"
    return text.replace("1119-full-", "").replace("1119-", "")


def labeled_recording_comparison(
    ax: plt.Axes,
    recording_df: pd.DataFrame,
    metric: str,
    ylabel: str,
) -> None:
    eeg = recording_df[recording_df["signal_type"] == "eeg"]
    groups: List[np.ndarray] = []
    labels: List[str] = []
    for system_name in ["wireless", "commercial"]:
        group = eeg[eeg["system"] == system_name].copy()
        group[metric] = pd.to_numeric(group[metric], errors="coerce")
        group = group.dropna(subset=[metric])
        values = group[metric].to_numpy(dtype=float)
        if len(values):
            groups.append(values)
            labels.append(display_system_name(system_name))

    if not groups:
        ax.set_axis_off()
        return

    draw_compact_raincloud(ax, groups, labels, ylabel)


def plot_selected_advantages(
    recording_df: pd.DataFrame,
    output_base: Path,
) -> None:
    metric_specs = [
        ("quiet_rms_uv", "Quiet-window RMS (µV)"),
        ("n_channels_aggregated", "Analyzable EEG channels"),
    ]

    fig, axes = plt.subplots(1, len(metric_specs), figsize=(7.2, 4.2))
    axes = np.atleast_1d(axes)
    labeled_recording_comparison(
        axes[0], recording_df, "quiet_rms_uv", "Quiet-window RMS (µV)"
    )
    box_scatter(
        axes[1], recording_df, "eeg", "n_channels_aggregated", "Analyzable EEG channels"
    )

    fig.suptitle(
        "Selected wireless EEG advantages\n"
        "Quiet RMS is lower-is-better only as a conditional signal-quality proxy",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_comparability_metrics(
    recording_df: pd.DataFrame,
    output_base: Path,
) -> None:
    eeg = recording_df[recording_df["signal_type"] == "eeg"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.2))
    labeled_recording_comparison(
        axes[0, 0], eeg, "usable_window_fraction", "Usable window fraction"
    )
    axes[0, 0].set_ylim(0.85, 1.01)
    labeled_recording_comparison(
        axes[0, 1], eeg, "spectral_entropy_median", "Spectral entropy"
    )
    labeled_recording_comparison(
        axes[1, 0], eeg, "spectral_entropy_iqr", "Spectral entropy IQR"
    )

    band_names = ["Delta", "Theta", "Alpha", "Beta"]
    band_columns = [
        "delta_relative_power_median",
        "theta_relative_power_median",
        "alpha_relative_power_median",
        "beta_relative_power_median",
    ]
    colors = SYSTEM_COLORS
    x = np.arange(len(band_names))
    for system_name in ["wireless", "commercial"]:
        group = eeg[eeg["system"] == system_name]
        for _, row in group.iterrows():
            values = [float(row[column]) for column in band_columns]
            axes[1, 1].plot(
                x,
                values,
                color=colors[system_name],
                alpha=0.24,
                linewidth=1,
            )
        medians = [pd.to_numeric(group[column], errors="coerce").median() for column in band_columns]
        axes[1, 1].plot(
            x,
            medians,
            color=colors[system_name],
            marker="o",
            linewidth=2.5,
            label=f"{display_system_name(system_name)} median",
        )
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(band_names)
    axes[1, 1].set_ylabel("Relative power within 0.5–40 Hz")
    axes[1, 1].set_title("EEG relative spectral composition")
    axes[1, 1].grid(True, axis="y", color=GRID_COLOR, alpha=0.55)
    axes[1, 1].legend(fontsize=8, frameon=False)

    fig.suptitle(
        "EEG comparability metrics\nPoints/lines are recording-level values; similarity is descriptive, not an equivalence test",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def symmetric_offsets(count: int, step: float) -> np.ndarray:
    """Return deterministic left/right-balanced offsets around zero."""
    if count <= 0:
        return np.array([], dtype=float)
    if count == 1:
        return np.array([0.0], dtype=float)
    order = []
    for index in range(1, count + 1):
        distance = (index + 1) // 2
        sign = -1 if index % 2 else 1
        order.append(sign * distance * step)
    offsets = np.asarray(order, dtype=float)
    return offsets - float(np.mean(offsets))


def balanced_cloud_offsets(values: Sequence[float], step: float) -> np.ndarray:
    """Spread nearby points across left/right columns without monotonic diagonals."""
    count = len(values)
    if count <= 0:
        return np.array([], dtype=float)
    if count == 1:
        return np.array([0.0], dtype=float)
    sorted_indices = np.argsort(np.asarray(values, dtype=float))
    base_pattern = np.asarray([-2, 1, -1, 2, 0, -3, 3, -0.5, 0.5], dtype=float)
    offsets = np.zeros(count, dtype=float)
    for rank, index in enumerate(sorted_indices):
        row = rank // len(base_pattern)
        sign = -1.0 if row % 2 else 1.0
        offsets[index] = sign * base_pattern[rank % len(base_pattern)] * step
    return offsets - float(np.mean(offsets))


def smooth_psd_curve(curve: pd.Series, signal_type: str) -> pd.Series:
    """Smooth only the displayed PSD curves; CSV values remain untouched."""
    if curve.empty:
        return curve
    window = 3 if signal_type == "eeg" else 41
    return curve.rolling(window=window, center=True, min_periods=1).median()


def plot_eeg_band_power(
    recording_df: pd.DataFrame,
    output_base: Path,
) -> None:
    eeg = recording_df[recording_df["signal_type"] == "eeg"].copy()
    bands = list(EEG_BANDS.keys())
    metrics = [f"{band}_relative_power_median" for band in bands]

    x = np.arange(len(bands), dtype=float) * 0.36
    band_offsets = {"wireless": -0.095, "commercial": 0.095}
    bar_width = 0.105
    band_colors = {"wireless": "#A1A9D0", "commercial": "#F0988C"}

    fig, ax = plt.subplots(figsize=(1.85, 1.55))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for system_name in ["wireless", "commercial"]:
        group = eeg[eeg["system"] == system_name]
        system_color = band_colors[system_name]
        point_color = darker_color(system_color, 0.72)
        offset = band_offsets[system_name]

        for band_index, metric in enumerate(metrics):
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if len(values):
                position = x[band_index] + offset
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                ax.bar(
                    position,
                    mean,
                    width=bar_width,
                    color=system_color,
                    alpha=0.28,
                    edgecolor=system_color,
                    linewidth=0.45,
                    zorder=2,
                )
                ax.errorbar(
                    position,
                    mean,
                    yerr=sd,
                    fmt="none",
                    ecolor="#333333",
                    elinewidth=0.95,
                    capsize=2.6,
                    capthick=0.95,
                    zorder=4,
                )
                jitter = balanced_cloud_offsets(values, step=0.013)
                ax.scatter(
                    np.full(len(values), position) + jitter,
                    values,
                    s=5.0,
                    color=point_color,
                    edgecolor="white",
                    linewidth=0.12,
                    alpha=0.94,
                    zorder=3,
                )

    ax.text(
        -0.14,
        1.03,
        "f",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
        clip_on=False,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [band.capitalize() for band in bands],
        fontsize=5.8,
        rotation=32,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylabel("Relative power", fontsize=6.0, labelpad=1.2)
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=5.8, width=0.6, length=2.0, pad=1.0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=darker_color(band_colors["wireless"], 0.72),
            markeredgecolor="white",
            markersize=3.3,
            label=display_system_name("wireless"),
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=darker_color(band_colors["commercial"], 0.72),
            markeredgecolor="white",
            markersize=3.3,
            label=display_system_name("commercial"),
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper right",
        fontsize=5.2,
        handletextpad=0.25,
        labelspacing=0.25,
        borderaxespad=0.12,
    )
    ax.set_ylim(0.0, 0.9)
    ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax.set_xlim(x[0] - 0.22, x[-1] + 0.22)
    fig.tight_layout(pad=0.35)
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _beeswarm_offsets(
    values: np.ndarray,
    max_width: float = 0.045,
    step: float = 0.012,
    y_radius: float = 0.035,
) -> np.ndarray:
    """Deterministic compact beeswarm offsets for small publication panels."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    offsets = np.zeros(len(values), dtype=float)
    candidate_offsets = [0.0]
    for level in range(1, int(max_width / step) + 2):
        candidate_offsets.extend([-level * step, level * step])

    placed: List[Tuple[float, float]] = []
    for index in order:
        y = values[index]
        chosen = 0.0
        for candidate in candidate_offsets:
            if abs(candidate) > max_width:
                continue
            overlaps = [
                abs(y - previous_y) < y_radius
                and abs(candidate - previous_offset) < step * 1.05
                for previous_y, previous_offset in placed
            ]
            if not any(overlaps):
                chosen = candidate
                break
        offsets[index] = chosen
        placed.append((y, chosen))
    return offsets


def plot_relative_band_power_panel_f(
    ax: plt.Axes,
    recording_df: pd.DataFrame,
    panel_label: str = "f",
) -> None:
    """Small panel f: relative EEG band power with collision-aware swarms."""
    eeg = recording_df[recording_df["signal_type"] == "eeg"].copy()
    bands = list(EEG_BANDS.keys())
    metrics = [f"{band}_relative_power_median" for band in bands]
    x = np.arange(len(bands), dtype=float) * 0.29
    offsets = {"wireless": -0.050, "commercial": 0.050}
    bar_width = 0.052
    colors = {
        "wireless": "#A1A9D0",
        "commercial": "#F0988C",
    }

    for system_name in ["wireless", "commercial"]:
        group = eeg[eeg["system"] == system_name]
        color = colors[system_name]
        point_color = darker_color(color, 0.72)
        for band_index, metric in enumerate(metrics):
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            center = x[band_index] + offsets[system_name]
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            ax.bar(
                center,
                mean,
                width=bar_width,
                color=color,
                alpha=0.28,
                edgecolor=color,
                linewidth=0.35,
                zorder=2,
            )
            ax.errorbar(
                center,
                mean,
                yerr=sd,
                fmt="none",
                ecolor="#333333",
                elinewidth=0.72,
                capsize=2.0,
                capthick=0.72,
                zorder=4,
            )
            swarm_offsets = balanced_cloud_offsets(values, step=0.008)
            ax.scatter(
                center + swarm_offsets,
                values,
                s=3.6,
                color=point_color,
                edgecolor="white",
                linewidth=0.10,
                alpha=0.94,
                zorder=3,
            )

    ax.text(
        -0.18,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
        ha="left",
    )
    ax.set_title("Relative band power", fontsize=6.2, pad=1.0)
    ax.set_ylabel("Relative power", fontsize=5.9, labelpad=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [band.capitalize() for band in bands],
        fontsize=5.0,
        rotation=32,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylim(0.0, 0.9)
    ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax.tick_params(axis="both", labelsize=5.3, width=0.5, length=1.8, pad=0.9)
    ax.set_xlim(x[0] - 0.15, x[-1] + 0.15)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color("#333333")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=darker_color(colors["wireless"], 0.72),
            markeredgecolor="white",
            markeredgewidth=0.35,
            markersize=3.8,
            label="Wireless",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=darker_color(colors["commercial"], 0.72),
            markeredgecolor="white",
            markeredgewidth=0.35,
            markersize=3.8,
            label="Commercial wired",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=4.8,
        frameon=False,
        handletextpad=0.2,
        borderaxespad=0.1,
    )


def create_main_figure_with_panel_f(
    recording_df: pd.DataFrame,
    figure_dir: Path,
) -> None:
    """Compose existing a-e panels with a compact new relative-power panel f."""
    panel_files = [
        ("a", "01_all_recordings_eeg_psd.png", [0.045, 0.685, 0.43, 0.25]),
        ("b", "02_all_recordings_emg_psd.png", [0.535, 0.685, 0.43, 0.25]),
        ("c", "03_selected_advantages_all_recordings.png", [0.045, 0.365, 0.30, 0.24]),
        ("d", "04_comparability_metrics_all_recordings.png", [0.395, 0.345, 0.36, 0.27]),
        ("e", "06_emg_metrics_all_recordings.png", [0.045, 0.070, 0.58, 0.22]),
    ]

    fig = plt.figure(figsize=(11.2, 8.2), facecolor="white")
    for panel_label, filename, rect in panel_files:
        path = figure_dir / filename
        if not path.exists():
            continue
        ax = fig.add_axes(rect)
        image = plt.imread(path)
        ax.imshow(image)
        ax.set_axis_off()
        ax.text(
            -0.035,
            1.025,
            panel_label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )

    panel_f_ax = fig.add_axes([0.685, 0.088, 0.185, 0.155], facecolor="white")
    plot_relative_band_power_panel_f(panel_f_ax, recording_df, panel_label="f")

    output_base = figure_dir / "main_figure_with_panel_f"
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_emg_metrics(
    recording_df: pd.DataFrame,
    output_base: Path,
) -> None:
    metrics = [
        ("quiet_rms_uv", "Quiet RMS (µV)"),
        ("emg_p90_to_quiet_db", "P90 / quiet contrast (dB)"),
        ("emg_mean_frequency_hz_median", "Mean frequency (Hz)"),
        ("emg_median_frequency_hz_median", "Median frequency (Hz)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.8))
    for ax, (metric, ylabel) in zip(axes, metrics):
        box_scatter(ax, recording_df, "emg", metric, ylabel)

    fig.suptitle("EMG recording-level comparison", y=1.02)
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_representative_waveforms(
    recordings: Sequence[LoadedRecording],
    representative_signals: Dict[Tuple[str, str], Dict[str, np.ndarray]],
    output_base: Path,
) -> None:
    # A recording can load successfully but fail later during filtering. Plot
    # only recordings for which representative signals were actually created.
    available_recordings = [
        recording
        for recording in recordings
        if (recording.system, recording.recording_id) in representative_signals
    ]
    if not available_recordings:
        warnings.warn("No representative waveforms were available for plotting.")
        return

    n_rows = len(available_recordings)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(13, max(3.0 * n_rows, 6.0)),
        squeeze=False,
    )

    start = int(round(REPRESENTATIVE_START_SECONDS * TARGET_FS))
    length = int(round(REPRESENTATIVE_DURATION_SECONDS * TARGET_FS))

    for row_index, recording in enumerate(available_recordings):
        key = (recording.system, recording.recording_id)
        signals = representative_signals[key]

        if recording.system == "wireless":
            eeg_name = EEG_CHANNEL_NAMES[REPRESENTATIVE_EEG_INDEX]
        else:
            eeg_name = recording.eeg_names[0]

        eeg = signals[f"eeg::{eeg_name}"]
        emg = signals[f"emg::{recording.emg_name}"]

        for column_index, (signal_values, signal_label) in enumerate(
            [(eeg, f"EEG {eeg_name}"), (emg, f"EMG {recording.emg_name}")]
        ):
            ax = axes[row_index, column_index]
            local_start = min(start, max(0, len(signal_values) - length))
            local_end = min(len(signal_values), local_start + length)
            segment = signal_values[local_start:local_end]
            time = np.arange(len(segment)) / TARGET_FS

            line_color = (
                SYSTEM_COLORS[recording.system]
                if signal_label.startswith("EEG")
                else SCI_PALETTE[2 if recording.system == "wireless" else 7]
            )
            ax.plot(time, segment, linewidth=0.75, color=line_color)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude (µV)")
            ax.set_title(
                f"{recording.system.capitalize()} | "
                f"{recording.recording_id} | {signal_label}"
            )

            if len(segment):
                limit = np.nanpercentile(np.abs(segment), 99.0)
                if np.isfinite(limit) and limit > 0:
                    ax.set_ylim(-1.1 * limit, 1.1 * limit)

    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_wireless_channel_heatmap(
    channel_df: pd.DataFrame,
    output_base: Path,
) -> None:
    subset = channel_df[
        (channel_df["system"] == "wireless")
        & (channel_df["signal_type"] == "eeg")
    ].copy()

    metrics = [
        "quiet_rms_uv",
        "rms_robust_cv",
        "spectral_entropy_median",
        "one_over_f_slope_2_40hz_median",
    ]

    if subset.empty:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 5.5))

    for ax, metric in zip(axes, metrics):
        pivot = subset.pivot_table(
            index="recording_id",
            columns="channel_name",
            values=metric,
            aggfunc="median",
        )
        pivot = pivot.reindex(columns=EEG_CHANNEL_NAMES)
        image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap=SCI_CMAP)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(metric)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Wireless six-channel EEG quality map", y=1.02)
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_wireless_capabilities(
    capability_df: pd.DataFrame,
    output_base: Path,
) -> None:
    if capability_df.empty:
        return
    labels = capability_df["recording_id"].str.replace(
        r"^.*_(\d+)_before.*$", r"Mouse \1", regex=True
    )
    metrics = [
        ("analyzable_eeg_channel_fraction", "Analyzable EEG channels", 100.0),
        (
            "median_pairwise_log_psd_correlation_1_40hz",
            "Median inter-channel PSD correlation",
            1.0,
        ),
        ("finite_sample_ratio", "Finite stored samples", 100.0),
        ("unique_timestamp_ratio", "Unique timestamps", 100.0),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    for ax, (metric, title, scale) in zip(axes, metrics):
        values = pd.to_numeric(capability_df[metric], errors="coerce") * scale
        ax.bar(
            np.arange(len(values)),
            values,
            color=[SCI_PALETTE[i % len(SCI_PALETTE)] for i in range(len(values))],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.8,
        )
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
        if scale == 100.0:
            ax.set_ylabel("Percent")
            ax.set_ylim(0, 105)
        ax.grid(True, axis="y", color=GRID_COLOR, alpha=0.55)
    fig.suptitle("Wireless system: multichannel yield and acquisition integrity", y=1.03)
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 10. REPORTING AND MAIN
# =============================================================================

def amplitude_sanity_warning(
    recordings: Sequence[LoadedRecording],
    representative_signals: Dict[Tuple[str, str], Dict[str, np.ndarray]],
) -> str:
    """Compare amplitudes after shared detrending and filtering, not raw offsets."""
    wireless_abs = []
    commercial_abs = []

    for recording in recordings:
        signals = representative_signals.get(
            (recording.system, recording.recording_id), {}
        )
        channel_values = []
        for channel_name in recording.eeg_names:
            values = np.asarray(
                signals.get(f"eeg::{channel_name}", []), dtype=float
            )
            values = values[np.isfinite(values)]
            if len(values):
                channel_values.append(float(np.sqrt(np.mean(values ** 2))))
        if not channel_values:
            continue

        recording_rms = float(np.median(channel_values))
        if recording.system == "wireless":
            wireless_abs.append(recording_rms)
        else:
            commercial_abs.append(recording_rms)

    if not wireless_abs or not commercial_abs:
        return "Amplitude unit sanity check could not be completed."

    wireless_median = float(np.median(wireless_abs))
    commercial_median = float(np.median(commercial_abs))
    ratio = max(wireless_median, commercial_median) / max(
        min(wireless_median, commercial_median),
        np.finfo(float).tiny,
    )

    message = (
        f"Post-filter EEG RMS check: wireless={wireless_median:.6g} uV, "
        f"commercial={commercial_median:.6g} uV, ratio={ratio:.3g}."
    )
    if ratio > 100:
        message += (
            " WARNING: the systems differ by more than 100-fold. "
            "Check WIRELESS_SCALE_TO_UV and the EDF physical units before "
            "interpreting absolute RMS or power."
        )
    return message


def write_analysis_notes(
    path: Path,
    recordings: Sequence[LoadedRecording],
    failures: Sequence[str],
    unit_message: str,
) -> None:
    lines = [
        "WIRELESS VS COMMERCIAL EEG/EMG QUALITY COMPARISON",
        "=" * 58,
        "",
        "Design",
        "------",
        "The recordings were not acquired simultaneously. Therefore, this analysis",
        "uses fixed-window metrics, channel/recording summaries, and descriptive",
        "plots. It does not use waveform correlation, coherence, or Bland-Altman",
        "agreement.",
        "",
        "Processing shared by both systems",
        "---------------------------------",
        f"Target sampling rate: {TARGET_FS} Hz",
        "Order: demean -> native-rate 0.1-Hz high-pass -> native-rate notch",
        "-> resample to target rate -> signal-specific analysis band-pass",
        "High-pass: 0.1 Hz, fourth-order Butterworth, zero-phase",
        f"EEG analysis band: {EEG_ANALYSIS_BAND[0]}-{EEG_ANALYSIS_BAND[1]} Hz",
        f"EMG analysis band: {EMG_ANALYSIS_BAND[0]}-{EMG_ANALYSIS_BAND[1]} Hz",
        f"Notch: {MAINS_HZ} Hz and harmonics={NOTCH_HARMONICS}, Q={NOTCH_Q}",
        f"Window/step: {WINDOW_SECONDS}/{STEP_SECONDS} s",
        "Main summaries: all valid windows -> one value per recording",
        (
            "Sensitivity analysis: identical uniformly spaced window counts per "
            f"recording, capped at {MAX_BALANCED_WINDOWS_PER_RECORDING}"
        ),
        f"Quiet windows: lowest {QUIET_FRACTION:.0%} clean RMS windows",
        (
            "Window-level artifact rejection also flags windows with "
            f"line/background noise ratio > {LINE_NOISE_ARTIFACT_DB:g} dB."
        ),
        (
            "Wireless narrowband windows around "
            f"{', '.join(f'{value:g}' for value in NARROWBAND_ARTIFACT_FREQUENCIES_HZ)} Hz "
            f"are removed when peak/background ratio exceeds "
            f"{NARROWBAND_ARTIFACT_RATIO_DB:g} dB; exported PSD curves are "
            "averaged only across non-artifact windows."
        ),
        "",
        "Interpretation",
        "--------------",
        "The main comparison is restricted to the shared 0.5-40 Hz EEG band",
        "because the commercial EDF is strongly attenuated above about 50 Hz.",
        "Clipping and 80-90 Hz noise-floor comparisons are intentionally excluded.",
        "EEG band power, spectral entropy, and 1/f slope depend strongly on brain",
        "region, animal state, electrode montage, and behavior. They should be",
        "treated as physiological comparability metrics, not pure hardware scores.",
        "The commercial EDF files provide multiple reference recordings, but they",
        "are not matched simultaneous acquisitions and may not be independent",
        "animals. Treat system-level results as descriptive rather than causal.",
        "",
        "Wireless EEG aggregation",
        "------------------------",
        "The six wireless EEG channels are first summarized separately. For the",
        "main system comparison, the median across six channels is used to create",
        "one EEG value per wireless recording.",
        "All valid windows contribute to each recording summary. Recording-level",
        "values are then weighted equally; windows are not independent animals.",
        "Balanced-window outputs are retained only as a sensitivity analysis.",
        "Wireless-only capability metrics report six-channel yield, inter-channel",
        "spectral consistency, received-sample coverage, and timestamp gaps.",
        "",
        "Amplitude unit check",
        "--------------------",
        unit_message,
        "",
        "Input recordings",
        "----------------",
    ]

    for recording in recordings:
        lines.append(
            f"- {recording.system}: {recording.recording_id}, "
            f"fs={recording.fs:.6g} Hz, duration={recording.meta.duration_s:.1f} s, "
            f"file={recording.source_file}"
        )

    lines.extend(["", "Wireless hard exclusions", "------------------------"])
    for recording_id, reason in EXCLUDED_WIRELESS_RECORDING_IDS.items():
        lines.append(f"- {recording_id}: {reason}")

    lines.extend(["", "Wireless records retained with QC notes", "--------------------------------------"])
    if RETAINED_WIRELESS_QC_NOTES:
        for recording_id, reason in RETAINED_WIRELESS_QC_NOTES.items():
            lines.append(f"- {recording_id}: {reason}")
    else:
        lines.append("- None")

    lines.extend(["", "Failures", "--------"])
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- None")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the acquisition-container audit, requested with --raw-only."""
    required = WIRELESS_H5_INPUTS + [item["path"] for item in COMMERCIAL_EDF_INPUTS]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Original acquisition containers missing:\n" + "\n".join(missing))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure_dir = OUTPUT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for stale_figure in [*figure_dir.glob("*.png"), *figure_dir.glob("*.pdf")]:
        stale_figure.unlink()

    failures: List[str] = []
    recordings: List[LoadedRecording] = []
    input_check_rows: List[Dict[str, object]] = []

    print("Resolving wireless H5 paths...")
    wireless_candidates = discover_before_h5_files(DATA_ROOT)
    print(f"  Discovered {len(wireless_candidates)} H5 files containing 'before'.")
    for resolved in wireless_candidates:
        candidate_id = (
            resolved.parent.name
            if resolved.name.lower() == "data.h5"
            else resolved.stem
        )
        if candidate_id in EXCLUDED_WIRELESS_RECORDING_IDS:
            reason = EXCLUDED_WIRELESS_RECORDING_IDS[candidate_id]
            print(f"  Hard-excluded by QC: {candidate_id} | {reason}")
            input_check_rows.append(
                {
                    "requested_path": str(resolved),
                    "resolved_path": str(resolved),
                    "status": "hard_excluded_by_qc",
                    "system": "wireless",
                    "recording_id": candidate_id,
                    "estimated_fs_hz": np.nan,
                    "duration_s": np.nan,
                    "qc_note": reason,
                    "error": "",
                }
            )
            continue
        try:
            retained_note = RETAINED_WIRELESS_QC_NOTES.get(candidate_id, "")
            if retained_note:
                print(f"  Retained with QC note: {candidate_id} | {retained_note}")
            print(f"  Found: {resolved}")
            recording = load_wireless_h5(resolved)
            recordings.append(recording)
            input_check_rows.append(
                {
                    "requested_path": str(resolved),
                    "resolved_path": str(resolved),
                    "status": (
                        "loaded_with_qc_note" if retained_note else "loaded"
                    ),
                    "system": "wireless",
                    "recording_id": recording.recording_id,
                    "estimated_fs_hz": recording.fs,
                    "duration_s": recording.meta.duration_s,
                    "qc_note": retained_note,
                    "error": "",
                }
            )
        except Exception as exc:
            failure = f"{resolved}: {type(exc).__name__}: {exc}"
            failures.append(failure)
            input_check_rows.append(
                {
                    "requested_path": str(resolved),
                    "resolved_path": "",
                    "status": "failed",
                    "system": "wireless",
                    "recording_id": "",
                    "estimated_fs_hz": np.nan,
                    "duration_s": np.nan,
                    "qc_note": "",
                    "error": str(exc),
                }
            )
            warnings.warn(failure)

    print("Loading commercial EDF files...")
    for spec in COMMERCIAL_EDF_INPUTS:
        commercial_path = Path(spec["path"])
        try:
            commercial = load_commercial_edf(
                commercial_path,
                start_s=float(spec.get("start_s", 0.0)),
                end_s=spec.get("end_s"),
            )
            recordings.append(commercial)
            input_check_rows.append(
                {
                    "requested_path": str(commercial_path),
                    "resolved_path": str(commercial_path),
                    "status": "loaded",
                    "system": "commercial",
                    "recording_id": commercial.recording_id,
                    "estimated_fs_hz": commercial.fs,
                    "duration_s": commercial.meta.duration_s,
                    "qc_note": "",
                    "error": "",
                }
            )
        except Exception as exc:
            failure = f"{commercial_path}: {type(exc).__name__}: {exc}"
            failures.append(failure)
            input_check_rows.append(
                {
                    "requested_path": str(commercial_path),
                    "resolved_path": "",
                    "status": "failed",
                    "system": "commercial",
                    "recording_id": "",
                    "estimated_fs_hz": np.nan,
                    "duration_s": np.nan,
                    "qc_note": "",
                    "error": str(exc),
                }
            )
            warnings.warn(failure)

    pd.DataFrame(input_check_rows).to_csv(
        OUTPUT_DIR / "input_file_check.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        [
            {
                "recording_id": recording_id,
                "qc_action": "hard_excluded",
                "qc_note": reason,
            }
            for recording_id, reason in EXCLUDED_WIRELESS_RECORDING_IDS.items()
        ]
        + [
            {
                "recording_id": recording_id,
                "qc_action": "retained_for_window_or_channel_salvage",
                "qc_note": reason,
            }
            for recording_id, reason in RETAINED_WIRELESS_QC_NOTES.items()
        ]
    ).to_csv(
        OUTPUT_DIR / "wireless_exclusion_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if not any(recording.system == "wireless" for recording in recordings):
        raise SystemExit("No wireless H5 recording was loaded successfully.")
    if not any(recording.system == "commercial" for recording in recordings):
        raise SystemExit("The commercial EDF was not loaded successfully.")

    all_window_rows: List[Dict[str, object]] = []
    all_psd_rows: List[Dict[str, object]] = []
    representative_signals: Dict[
        Tuple[str, str], Dict[str, np.ndarray]
    ] = {}

    print("\nStarting signal analysis...")
    for recording in recordings:
        try:
            print(
                f"\nRecording: [{recording.system}] {recording.recording_id} "
                f"({recording.meta.duration_s / 60.0:.2f} min)"
            )
            window_rows, psd_rows, representative = preprocess_recording(recording)
            all_window_rows.extend(window_rows)
            all_psd_rows.extend(psd_rows)
            representative_signals[
                (recording.system, recording.recording_id)
            ] = representative

            # Full raw arrays are no longer needed after metrics and the short
            # representative traces have been generated. Releasing them here
            # prevents memory accumulation across many recordings.
            recording.eeg_uv = np.empty((0, len(recording.eeg_names)), dtype=np.float64)
            recording.emg_uv = np.empty(0, dtype=np.float64)
            gc.collect()
        except Exception as exc:
            failure = (
                f"Analysis failed for {recording.source_file}: "
                f"{type(exc).__name__}: {exc}"
            )
            failures.append(failure)
            warnings.warn(failure)

            # Also release arrays for failed recordings.
            recording.eeg_uv = np.empty((0, len(recording.eeg_names)), dtype=np.float64)
            recording.emg_uv = np.empty(0, dtype=np.float64)
            gc.collect()

    if not all_window_rows:
        raise SystemExit("No recording produced valid window metrics.")

    print("\nCreating summaries...")
    raw_window_df = pd.DataFrame(all_window_rows)
    raw_window_psd_df = pd.DataFrame(all_psd_rows)

    preliminary_window_df = add_artifact_and_quiet_labels(raw_window_df)
    preliminary_channel_df = summarize_channel_recordings(preliminary_window_df)
    preliminary_recording_df = collapse_to_recording_level(preliminary_channel_df)
    selected_wireless_sources = select_wireless_recording_sources(
        preliminary_recording_df,
        TARGET_WIRELESS_RECORDINGS,
        OUTPUT_DIR / "wireless_recording_selection.csv",
    )
    if selected_wireless_sources:
        print(
            f"Selected {len(selected_wireless_sources)} wireless recordings "
            "for final comparison."
        )
        raw_window_df = filter_to_selected_wireless_sources(
            raw_window_df,
            selected_wireless_sources,
        )
        psd_df = filter_to_selected_wireless_sources(
            raw_window_psd_df,
            selected_wireless_sources,
        )
        raw_window_psd_df = psd_df
        selected_set = set(selected_wireless_sources)
        recordings = [
            recording
            for recording in recordings
            if recording.system != "wireless" or recording.source_file in selected_set
        ]
        selected_keys = {
            (recording.system, recording.recording_id)
            for recording in recordings
        }
        representative_signals = {
            key: value
            for key, value in representative_signals.items()
            if key[0] != "wireless" or key in selected_keys
        }

    window_df = add_artifact_and_quiet_labels(raw_window_df)
    psd_df = aggregate_clean_window_psd(raw_window_psd_df, window_df)
    balanced_window_df = add_artifact_and_quiet_labels(
        select_balanced_windows(raw_window_df)
    )
    common_window_count = int(
        balanced_window_df[
            ["system", "recording_id", "window_index"]
        ]
        .drop_duplicates()
        .groupby(["system", "recording_id"])["window_index"]
        .nunique()
        .min()
    )
    print(
        f"Balanced comparison uses {common_window_count} x "
        f"{WINDOW_SECONDS:g}-second windows per recording."
    )
    channel_df = summarize_channel_recordings(window_df)
    recording_df = collapse_to_recording_level(channel_df)
    balanced_channel_df = summarize_channel_recordings(balanced_window_df)
    balanced_recording_df = collapse_to_recording_level(balanced_channel_df)
    group_df = make_group_summary(recording_df)
    capability_df = make_wireless_capability_metrics(
        recordings, channel_df, psd_df
    )
    unit_message = amplitude_sanity_warning(recordings, representative_signals)
    print(unit_message)

    window_df.to_csv(
        OUTPUT_DIR / "window_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    balanced_window_df.to_csv(
        OUTPUT_DIR / "balanced_window_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    channel_df.to_csv(
        OUTPUT_DIR / "channel_recording_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recording_df.to_csv(
        OUTPUT_DIR / "recording_level_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    balanced_recording_df.to_csv(
        OUTPUT_DIR / "balanced_recording_level_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    capability_df.to_csv(
        OUTPUT_DIR / "wireless_capability_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    group_df.to_csv(
        OUTPUT_DIR / "group_descriptive_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    psd_df.to_csv(
        OUTPUT_DIR / "psd_per_recording.csv",
        index=False,
        encoding="utf-8-sig",
    )
    advantage_metrics = [
        "system",
        "recording_id",
        "quiet_rms_uv",
        "n_channels_aggregated",
    ]
    recording_df.loc[
        recording_df["signal_type"] == "eeg", advantage_metrics
    ].to_csv(
        OUTPUT_DIR / "selected_advantage_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Saving complete per-recording outputs...")
    per_recording_dir = OUTPUT_DIR / "per_recording"
    save_per_recording_outputs(
        window_df,
        channel_df,
        recording_df,
        psd_df,
        per_recording_dir,
    )

    print("Creating comparison figures with all successful recordings...")
    plot_recording_psd(
        psd_df,
        "eeg",
        figure_dir / "01_all_recordings_eeg_psd",
    )
    plot_recording_psd(
        psd_df,
        "emg",
        figure_dir / "02_all_recordings_emg_psd",
    )
    plot_selected_advantages(
        recording_df,
        figure_dir / "03_selected_advantages_all_recordings",
    )
    plot_comparability_metrics(
        recording_df,
        figure_dir / "04_comparability_metrics_all_recordings",
    )
    plot_eeg_band_power(
        recording_df,
        figure_dir / "05_eeg_relative_band_power_all_recordings",
    )
    plot_emg_metrics(
        recording_df,
        figure_dir / "06_emg_metrics_all_recordings",
    )
    plot_representative_waveforms(
        recordings,
        representative_signals,
        figure_dir / "07_representative_waveforms_all_recordings",
    )
    plot_wireless_channel_heatmap(
        channel_df,
        figure_dir / "08_wireless_channel_quality_heatmap",
    )
    plot_wireless_capabilities(
        capability_df,
        figure_dir / "09_wireless_capabilities",
    )

    per_recording_figure_dir = figure_dir / "per_recording_psd"
    plot_per_recording_psd_files(
        psd_df,
        per_recording_figure_dir,
    )

    write_analysis_notes(
        OUTPUT_DIR / "analysis_notes.txt",
        recordings,
        failures,
        unit_message,
    )

    print("\nAnalysis completed.")
    print(f"Results: {OUTPUT_DIR}")
    print(f"Figures: {figure_dir}")
    print("Main result table: recording_level_metrics.csv")
    print(f"Per-recording tables: {OUTPUT_DIR / 'per_recording'}")
    print(f"Per-recording PSD figures: {figure_dir / 'per_recording_psd'}")
    if failures:
        print(
            f"Warnings/failures: {len(failures)}. "
            "See analysis_notes.txt and input_file_check.csv."
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--raw-only"]:
        main()
    else:
        from analyze_segments import main as analyze_packaged_signals
        analyze_packaged_signals()
