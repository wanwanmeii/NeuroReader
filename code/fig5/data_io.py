from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


# Resolve the released recording root relative to this repository so the module
# works after cloning. The original working copy used an absolute path inside the
# analysis project; only that default changed, not the loading logic.
REPRO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPRO_ROOT / "data/fig5" / "inputs" / "ssvep"


@dataclass
class EegRecording:
    name: str
    folder: Path
    eeg: np.ndarray
    timestamps: np.ndarray
    sample_rate_hz: float
    notes: str


def iter_recording_folders(data_root: Path = DATA_ROOT) -> list[Path]:
    return sorted(
        folder
        for folder in data_root.iterdir()
        if folder.is_dir() and (folder / "data.h5").exists()
    )


def estimate_sample_rate(timestamps: np.ndarray) -> float:
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.size < 2:
        raise ValueError("Need at least two timestamps to estimate sample rate.")

    diffs = np.diff(timestamps)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("Timestamps do not contain positive intervals.")

    return float(1.0 / np.median(diffs))


def read_notes(folder: Path) -> str:
    note_files = sorted(folder.glob("*.txt"))
    if not note_files:
        return ""

    for encoding in ("utf-8", "gbk", "latin-1"):
        try:
            return note_files[0].read_text(encoding=encoding, errors="replace")
        except UnicodeError:
            continue
    return note_files[0].read_text(errors="replace")


def load_recording(folder: Path) -> EegRecording:
    h5_path = folder / "data.h5"
    with h5py.File(h5_path, "r") as h5_file:
        eeg = np.asarray(h5_file["eeg_channels"], dtype=float)
        timestamps = np.asarray(h5_file["eeg_timestamps"], dtype=float)

    return EegRecording(
        name=folder.name,
        folder=folder,
        eeg=eeg,
        timestamps=timestamps,
        sample_rate_hz=estimate_sample_rate(timestamps),
        notes=read_notes(folder),
    )
