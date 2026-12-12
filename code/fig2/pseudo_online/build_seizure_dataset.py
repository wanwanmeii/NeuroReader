#!/usr/bin/env python3
# Usage:
#   python pseudo_online/build_seizure_dataset.py --overwrite

"""Build the released seizure labels and chronological source datasets.

Every included recording, event interval, and train/validation/test split is
declared explicitly rather than inferred from filenames.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EEG_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = EEG_DIR.parent.parent
for path in (EEG_DIR,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eeg_io import load_training_channels  # noqa: E402


FS = 500.0
RAW_H5_FS = 1000.0
EPOCH_SECONDS = 30.0
WINDOW_SECONDS = 4.0
WINDOW_STEP_SECONDS = 1.0
POSITIVE_OVERLAP_RATIO = 0.5
POSITIVE_OVERLAP_SECONDS = 1.0
EFFECTIVE_POSITIVE_OVERLAP_SECONDS = max(POSITIVE_OVERLAP_SECONDS, WINDOW_SECONDS * POSITIVE_OVERLAP_RATIO)
N_WINDOWS = int((EPOCH_SECONDS - WINDOW_SECONDS) / WINDOW_STEP_SECONDS) + 1
WINDOW_SAMPLES = int(round(WINDOW_SECONDS * FS))
WINDOW_STEP_SAMPLES = int(round(WINDOW_STEP_SECONDS * FS))
EPOCH_SAMPLES = int(round(EPOCH_SECONDS * FS))


@dataclass(frozen=True)
class Event:
    start_s: float
    end_s: float | None = None


@dataclass(frozen=True)
class RecordingSpec:
    mouse: str
    recording: str
    label_type: str
    dataset_group: str
    events: tuple[Event, ...] = ()
    eval_start_s: float = 0.0
    eval_end_s: float | None = None
    notes: str = ""
    force_npz_source: bool = False

    @property
    def is_positive(self) -> bool:
        return bool(self.events)

    @property
    def is_core(self) -> bool:
        return self.dataset_group in {"core_positive", "core_negative"}

    @property
    def is_hard(self) -> bool:
        return self.dataset_group in {"hard_positive", "hard_negative"}


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def data_root() -> Path:
    return PROJECT_ROOT / "data/fig2" / "inputs" / "eeg"


def npz_path(spec: RecordingSpec) -> Path:
    return data_root() / spec.mouse / f"{spec.recording}.npz"


def h5_path(spec: RecordingSpec) -> Path | None:
    if spec.force_npz_source:
        return None
    path = data_root() / spec.mouse / f"{spec.recording}.h5"
    return path if path.exists() else None


def recording_duration(path: Path) -> tuple[int, float, float]:
    with np.load(path) as loaded:
        if "eeg" not in loaded.files:
            raise ValueError(f"{path} is missing eeg")
        n_samples = int(loaded["eeg"].shape[0])
        fs = float(loaded["fs"]) if "fs" in loaded.files else FS
    return n_samples, fs, n_samples / fs


def clip_interval(start_s: float, end_s: float | None, duration_s: float) -> tuple[float, float]:
    start = max(0.0, float(start_s))
    end = duration_s if end_s is None else min(float(end_s), duration_s)
    if end < start:
        end = start
    return start, end


def overlap_seconds(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def window_labels(epoch_start_s: float, events: list[tuple[float, float]]) -> np.ndarray:
    labels = np.zeros(N_WINDOWS, dtype=np.int64)
    for window_idx in range(N_WINDOWS):
        start = epoch_start_s + window_idx * WINDOW_STEP_SECONDS
        end = start + WINDOW_SECONDS
        max_overlap = max((overlap_seconds(start, end, ev_start, ev_end) for ev_start, ev_end in events), default=0.0)
        labels[window_idx] = int(max_overlap >= EFFECTIVE_POSITIVE_OVERLAP_SECONDS)
    return labels


def split_epochs_by_interval(n_epochs: int) -> list[str]:
    if n_epochs <= 0:
        return []
    if n_epochs == 1:
        return ["train"]
    if n_epochs == 2:
        return ["train", "test"]
    n_train = max(1, int(math.floor(n_epochs * 0.6)))
    n_val = max(1, int(round(n_epochs * 0.2)))
    if n_train + n_val >= n_epochs:
        n_val = max(1, n_epochs - n_train - 1)
    n_test = n_epochs - n_train - n_val
    if n_test <= 0:
        n_test = 1
        n_train = max(1, n_train - 1)
    return ["train"] * n_train + ["val"] * n_val + ["test"] * n_test


CORE_NPZ_SPLIT = {
    "train": {
        "0511_6_seizure",
        "20260601_5_seizure_1",
        "20260626_12_seizure3",
        "0511_6_before_2",
        "20260601_5_before",
    },
    "val": {
        "20260601_5_seizure_2",
        "20260626_12_seizure1",
        "0511_6_before_1",
        "20260601_7_before",
    },
    "test": {
        "0512_4_seizure",
        "0511_2_before",
        "0512_4_before_1",
    },
}


CORE_HARD_EXTRA_NPZ_SPLIT = {
    "train": {"20260602_7_seizure", "20260626_12_before"},
    "val": {"20260601_5_seizure_3", "0511_3_before_2"},
    "test": {"0511_3_seizure_3", "0512_4_before_3"},
}


def npz_split_for_recording(recording: str, include_hard: bool) -> str:
    split_map = {split: set(names) for split, names in CORE_NPZ_SPLIT.items()}
    if include_hard:
        for split, names in CORE_HARD_EXTRA_NPZ_SPLIT.items():
            split_map[split].update(names)
    for split, names in split_map.items():
        if recording in names:
            return split
    raise KeyError(f"No fixed npz-level split for {recording}")


def specs() -> list[RecordingSpec]:
    return [
        RecordingSpec("mouse6", "0511_6_seizure", "seizure", "core_positive", (Event(0.0),), notes="core positive; full recording positive"),
        RecordingSpec("mouse4", "0512_4_seizure", "seizure", "core_positive", (Event(93.0, 196.0), Event(246.0, None)), notes="core positive; two accepted events"),
        RecordingSpec("mouse5", "20260601_5_seizure_1", "seizure", "core_positive", (Event(0.0),), notes="core positive; short recording"),
        RecordingSpec("mouse5", "20260601_5_seizure_2", "seizure", "core_positive", (Event(0.0),), notes="core positive; full recording positive"),
        RecordingSpec("mouse12", "20260626_12_seizure1", "seizure", "core_positive", (Event(0.0),), notes="core positive"),
        RecordingSpec("mouse12", "20260626_12_seizure3", "seizure", "core_positive", (Event(0.0),), notes="core positive; short recording with at least one epoch"),
        RecordingSpec("mouse2", "0511_2_before", "before", "core_negative", notes="core negative"),
        RecordingSpec("mouse6", "0511_6_before_1", "before", "core_negative", notes="core negative"),
        RecordingSpec("mouse6", "0511_6_before_2", "before", "core_negative", eval_end_s=520.0, notes="core negative; analysis ends at 520 s"),
        RecordingSpec("mouse4", "0512_4_before_1", "before", "core_negative", notes="core negative"),
        RecordingSpec("mouse5", "20260601_5_before", "before", "core_negative", notes="processed NPZ source", force_npz_source=True),
        RecordingSpec("mouse7", "20260601_7_before", "before", "core_negative", notes="core negative"),
        RecordingSpec("mouse3", "0511_3_seizure_3", "seizure", "hard_positive", (Event(215.0, None),), notes="hard positive; onset at 215 s"),
        RecordingSpec("mouse5", "20260601_5_seizure_3", "seizure", "hard_positive", (Event(124.0, None),), notes="hard positive; onset at 124 s"),
        RecordingSpec("mouse7", "20260602_7_seizure", "seizure", "hard_positive", (Event(0.0),), notes="hard positive; recording begins after artifact trimming"),
        RecordingSpec("mouse3", "0511_3_before_2", "before", "hard_negative", notes="hard negative"),
        RecordingSpec("mouse4", "0512_4_before_3", "before", "hard_negative", notes="hard negative; visually seizure-like nonseizure control"),
        RecordingSpec("mouse12", "20260626_12_before", "before", "hard_negative", notes="hard negative"),
    ]


def build_tag_table(output_csv: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for spec in specs():
        path = npz_path(spec)
        n_samples, fs, duration = recording_duration(path)
        h5 = h5_path(spec)
        clipped_events = [clip_interval(ev.start_s, ev.end_s, duration) for ev in spec.events]
        if clipped_events:
            for idx, (start, end) in enumerate(clipped_events, start=1):
                rows.append(
                    {
                        "available_in_release": 1,
                        "mouse": spec.mouse,
                        "recording_id": spec.recording,
                        "npz_file": path.name,
                        "npz_path": rel(path),
                        "h5_path": rel(h5) if h5 is not None else "",
                        "fs": fs,
                        "n_samples": n_samples,
                        "duration_s": duration,
                        "has_seizure": 1,
                        "segment_index": idx,
                        "review_status": "accepted",
                        "event_start_s": start,
                        "event_end_s": end,
                        "event_duration_s": end - start,
                        "label": "seizure",
                        "binary_label": 1,
                        "qc_decision": "accept" if spec.is_core else "hard",
                        "dataset_role": spec.dataset_group,
                        "dataset_group": spec.dataset_group,
                        "use_core": int(spec.is_core),
                        "use_hard": int(spec.is_hard),
                        "use_training": 1,
                        "notes": spec.notes,
                    }
                )
        else:
            rows.append(
                {
                    "available_in_release": 1,
                    "mouse": spec.mouse,
                    "recording_id": spec.recording,
                    "npz_file": path.name,
                    "npz_path": rel(path),
                    "h5_path": rel(h5) if h5 is not None else "",
                    "fs": fs,
                    "n_samples": n_samples,
                    "duration_s": duration,
                    "has_seizure": 0,
                    "segment_index": np.nan,
                    "review_status": "accepted",
                    "event_start_s": np.nan,
                    "event_end_s": np.nan,
                    "event_duration_s": np.nan,
                    "label": "nonseizure",
                    "binary_label": 0,
                    "qc_decision": "accept" if spec.is_core else "hard",
                    "dataset_role": spec.dataset_group,
                    "dataset_group": spec.dataset_group,
                    "use_core": int(spec.is_core),
                    "use_hard": int(spec.is_hard),
                    "use_training": 1,
                    "notes": spec.notes,
                }
            )
    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def training_intervals(spec: RecordingSpec, duration_s: float) -> list[tuple[float, float, str, int]]:
    if spec.events:
        return [
            (*clip_interval(event.start_s, event.end_s, duration_s), "seizure", 1)
            for event in spec.events
        ]
    start, end = clip_interval(spec.eval_start_s, spec.eval_end_s, duration_s)
    return [(start, end, "nonseizure", 0)]


def eval_intervals(spec: RecordingSpec, duration_s: float) -> list[tuple[float, float, str, int]]:
    start, end = clip_interval(spec.eval_start_s, spec.eval_end_s, duration_s)
    return [(start, end, "full_recording", int(spec.is_positive))]


def intervals_for_split_strategy(spec: RecordingSpec, duration_s: float, split_strategy: str, eval_only: bool) -> list[tuple[float, float, str, int]]:
    """Choose the source intervals before epoching.

    interval_time keeps the event-only training option: positive recordings contribute
    only curated seizure intervals, while negative recordings contribute their
    curated nonseizure interval. future_interval is stricter for online-style
    validation: each recording is first split chronologically over its full
    evaluable time axis, then window labels are assigned from the curated events.
    """
    if eval_only or split_strategy == "future_interval":
        return eval_intervals(spec, duration_s)
    return training_intervals(spec, duration_s)


def write_epoch(
    dataset_dir: Path,
    split: str,
    spec: RecordingSpec,
    source_data: np.ndarray,
    events: list[tuple[float, float]],
    interval_index: int,
    interval_start_s: float,
    interval_end_s: float,
    interval_label: str,
    binary_label: int,
    epoch_index: int,
    epoch_start_s: float,
    epoch_end_s: float,
    protocol: str,
    manifest_row_index: int,
) -> dict:
    start_sample = int(round(epoch_start_s * FS))
    end_sample = start_sample + EPOCH_SAMPLES
    if end_sample > len(source_data):
        raise ValueError(f"epoch exceeds source length: {spec.recording} {epoch_start_s}-{epoch_end_s}")
    epoch = source_data[start_sample:end_sample].astype(np.float32, copy=False)
    labels = window_labels(epoch_start_s, events)

    split_dir = dataset_dir / "slices" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{spec.mouse}_{spec.recording}_int{interval_index:02d}_epoch{epoch_index:04d}"
    slice_path = split_dir / f"{stem}.npy"
    label_path = split_dir / f"{stem}_labels.npy"
    np.save(slice_path, epoch)
    np.save(label_path, labels)

    src_npz = npz_path(spec)
    src_h5 = h5_path(spec)
    return {
        "split": split,
        "fold_id": "",
        "protocol": protocol,
        "slice_path": str(slice_path.relative_to(dataset_dir)),
        "label_path": str(label_path.relative_to(dataset_dir)),
        "source_npy": rel(src_npz),
        "source_npz": rel(src_npz),
        "source_h5": rel(src_h5) if src_h5 is not None else "",
        "mouse": spec.mouse,
        "recording": spec.recording,
        "stage": spec.label_type,
        "session": "",
        "recording_role": spec.dataset_group,
        "has_manual_seizure": bool(spec.events),
        "n_manual_events": len(spec.events),
        "manifest_row_index": manifest_row_index,
        "interval_index": interval_index,
        "interval_start_s": interval_start_s,
        "interval_end_s": interval_end_s,
        "interval_label": interval_label,
        "binary_label": int(labels.sum() > 0),
        "fine_label": spec.dataset_group,
        "phase": "final_curated",
        "confidence": "manual",
        "interval_notes": spec.notes,
        "interval_qc_warning": "npz_only_source" if spec.force_npz_source else "",
        "epoch_index": epoch_index,
        "epoch_start_s": epoch_start_s,
        "epoch_end_s": epoch_end_s,
        "fs": int(FS),
        "raw_source_fs": FS if spec.force_npz_source else RAW_H5_FS,
        "epoch_seconds": EPOCH_SECONDS,
        "window_seconds": WINDOW_SECONDS,
        "window_step_seconds": WINDOW_STEP_SECONDS,
        "positive_overlap_seconds": POSITIVE_OVERLAP_SECONDS,
        "positive_overlap_ratio": POSITIVE_OVERLAP_RATIO,
        "effective_positive_overlap_seconds": EFFECTIVE_POSITIVE_OVERLAP_SECONDS,
        "window_samples": WINDOW_SAMPLES,
        "window_step_samples": WINDOW_STEP_SAMPLES,
        "n_positive_windows": int(labels.sum()),
        "n_windows": N_WINDOWS,
    }


def build_source_dataset(
    dataset_dir: Path,
    included_specs: list[RecordingSpec],
    split_strategy: str,
    eval_only: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    if dataset_dir.exists():
        if not overwrite:
            raise FileExistsError(f"dataset exists: {dataset_dir}")
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    protocol = dataset_dir.name
    manifest_row_index = 0
    include_hard = any(spec.is_hard for spec in included_specs)

    for spec in included_specs:
        path = npz_path(spec)
        n_samples, fs, duration = recording_duration(path)
        if not math.isclose(fs, FS, abs_tol=1e-6):
            raise ValueError(f"{path} fs={fs}, expected {FS}")
        source_data = load_training_channels(path)
        events = [clip_interval(event.start_s, event.end_s, duration) for event in spec.events]
        intervals = intervals_for_split_strategy(spec, duration, split_strategy, eval_only)
        for interval_index, (interval_start, interval_end, interval_label, binary_label) in enumerate(intervals, start=1):
            n_epochs = int(math.floor((interval_end - interval_start) / EPOCH_SECONDS))
            if n_epochs <= 0:
                continue
            if eval_only:
                split_labels = ["test"] * n_epochs
            elif split_strategy in {"interval_time", "future_interval"}:
                split_labels = split_epochs_by_interval(n_epochs)
            elif split_strategy == "npz_level":
                split_labels = [npz_split_for_recording(spec.recording, include_hard=include_hard)] * n_epochs
            else:
                raise ValueError(f"Unknown split_strategy={split_strategy}")

            for local_epoch_idx in range(n_epochs):
                split = split_labels[local_epoch_idx]
                epoch_start = interval_start + local_epoch_idx * EPOCH_SECONDS
                epoch_end = epoch_start + EPOCH_SECONDS
                row = write_epoch(
                    dataset_dir=dataset_dir,
                    split=split,
                    spec=spec,
                    source_data=source_data,
                    events=events,
                    interval_index=interval_index,
                    interval_start_s=interval_start,
                    interval_end_s=interval_end,
                    interval_label=interval_label,
                    binary_label=binary_label,
                    epoch_index=local_epoch_idx,
                    epoch_start_s=epoch_start,
                    epoch_end_s=epoch_end,
                    protocol=protocol,
                    manifest_row_index=manifest_row_index,
                )
                all_rows.append(row)
                manifest_row_index += 1

    manifest = pd.DataFrame(all_rows)
    for split in ["train", "val", "test"]:
        split_df = manifest[manifest["split"] == split].copy() if not manifest.empty else pd.DataFrame(columns=manifest.columns)
        if eval_only and split != "test":
            continue
        split_df.to_csv(dataset_dir / f"manifest_{split}.csv", index=False)
    manifest.to_csv(dataset_dir / "manifest_all.csv", index=False)

    if not eval_only:
        summary = (
            manifest.groupby(["split", "recording_role", "mouse", "recording"], dropna=False)
            .agg(n_epochs=("split", "size"), n_windows=("n_windows", "sum"), n_positive_windows=("n_positive_windows", "sum"))
            .reset_index()
        )
    else:
        summary = (
            manifest.groupby(["recording_role", "mouse", "recording"], dropna=False)
            .agg(n_epochs=("split", "size"), n_windows=("n_windows", "sum"), n_positive_windows=("n_positive_windows", "sum"))
            .reset_index()
        )
    summary.to_csv(dataset_dir / "dataset_summary.csv", index=False)

    metadata = {
        "dataset": dataset_dir.name,
        "split_strategy": split_strategy,
        "eval_only": eval_only,
        "epoch_seconds": EPOCH_SECONDS,
        "window_seconds": WINDOW_SECONDS,
        "window_step_seconds": WINDOW_STEP_SECONDS,
        "positive_overlap_ratio": POSITIVE_OVERLAP_RATIO,
        "effective_positive_overlap_seconds": EFFECTIVE_POSITIVE_OVERLAP_SECONDS,
        "n_epochs": int(len(manifest)),
        "n_windows": int(manifest["n_windows"].sum()) if not manifest.empty else 0,
        "n_positive_windows": int(manifest["n_positive_windows"].sum()) if not manifest.empty else 0,
    }
    (dataset_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build curated seizure labels and source datasets.")
    parser.add_argument(
        "--dataset-root",
        default=str(PROJECT_ROOT / "data/fig2" / "derived_datasets" / "source"),
    )
    parser.add_argument(
        "--tag-output",
        default=str(PROJECT_ROOT / "data/fig2" / "labels" / "seizure_labels.csv"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    tag_output = Path(args.tag_output)
    if not tag_output.is_absolute():
        tag_output = PROJECT_ROOT / tag_output

    tag_df = build_tag_table(tag_output)
    all_specs = specs()
    core_specs = [spec for spec in all_specs if spec.is_core]
    core_hard_specs = [spec for spec in all_specs if spec.is_core or spec.is_hard]

    dataset_plan = {
        "core_hard_future_source": (core_hard_specs, "future_interval", False),
        "all_recordings_source": (core_hard_specs, "future_interval", True),
    }

    matrices = []
    for dataset_name, (spec_list, split_strategy, eval_only) in dataset_plan.items():
        manifest = build_source_dataset(
            dataset_root / dataset_name,
            included_specs=spec_list,
            split_strategy=split_strategy,
            eval_only=eval_only,
            overwrite=args.overwrite,
        )
        matrices.append(
            {
                "dataset": dataset_name,
                "split_strategy": split_strategy,
                "eval_only": eval_only,
                "n_epochs": int(len(manifest)),
                "n_windows": int(manifest["n_windows"].sum()) if not manifest.empty else 0,
                "n_positive_windows": int(manifest["n_positive_windows"].sum()) if not manifest.empty else 0,
            }
        )

    matrix_path = PROJECT_ROOT / "data/fig2" / "derived_datasets" / "dataset_matrix.json"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_path.write_text(json.dumps({"tag_file": rel(tag_output), "datasets": matrices}, indent=2), encoding="utf-8")
    print(json.dumps({"tag_rows": len(tag_df), "tag_output": str(tag_output), "datasets": matrices}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
