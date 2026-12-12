#!/usr/bin/env python3
# Usage examples:
#   python utils/data_slicing.py --dataset-config configs/dataset.yml --dataset-id fixed_qc_hardneg_a --overwrite
#   python utils/data_slicing.py --dataset-config configs/dataset.yml --dataset-id phase0_clean_core --overwrite
#   python utils/data_slicing.py --help
"""Legacy slicer for manually labeled NPZ collections; not used by the final release pipeline.

Input (canonical release layout):
  data/fig2/inputs/eeg/mouseX/<recording>.npz

Legacy manual-analysis layouts are still understood by this historical tool:
  data/mouseX/data_npz/<recording>.npz
  data/mouseX/seizure_tag/<recording>_seizure_tag.csv with manual labels:
      label_type=manual, review_status=accepted, event_start_s, event_end_s

Output, holdout protocol:
  mouse_dataset/slices/<split>/<recording>_epochNNNN.npy
  mouse_dataset/slices/<split>/<recording>_epochNNNN_labels.npy
  mouse_dataset/manifest_<split>.csv

Output, CV protocols:
  mouse_dataset/<protocol>/fold_00/slices/<split>/<recording>_epochNNNN.npy
  mouse_dataset/<protocol>/fold_00/manifest_<split>.csv

Each slice is a 30 s epoch with no overlap and 7 channels:
  V1,S1,M1,M2,S2,V2,EMG_diff

Incomplete trailing epochs are dropped. Window labels are created from manual
seizure overlap. Prefer positive_overlap_ratio in dataset.yml; the legacy
positive_overlap_seconds threshold is kept as a fallback.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eeg_io import discover_preprocessed_files, load_training_channels, mouse_name_from_path, portable_path, sidecar_path_for
from utils.config import load_yaml_config, resolve_path


FS = 500
EPOCH_SECONDS = 30.0
WINDOW_SECONDS = 4.0
WINDOW_STEP_SECONDS = 1.0
POSITIVE_OVERLAP_SECONDS = 1.0
POSITIVE_OVERLAP_RATIO = None
REJECT_STATUSES = {"reject", "rejected", "no", "false"}
DEFAULT_SPLITS = ["train", "val", "test"]
FIXED_SPLIT_NAMES = ["train", "val", "test", "ood"]
MANIFEST_PLACEHOLDERS = {"manual_qc", "auto_mine"}


@dataclass(frozen=True)
class WindowTiming:
    fs: int = FS
    epoch_seconds: float = EPOCH_SECONDS
    window_seconds: float = WINDOW_SECONDS
    window_step_seconds: float = WINDOW_STEP_SECONDS
    positive_overlap_seconds: float = POSITIVE_OVERLAP_SECONDS
    positive_overlap_ratio: float | None = POSITIVE_OVERLAP_RATIO

    @property
    def epoch_samples(self) -> int:
        return int(round(self.epoch_seconds * self.fs))

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.fs))

    @property
    def window_step_samples(self) -> int:
        return int(round(self.window_step_seconds * self.fs))

    @property
    def n_windows(self) -> int:
        return int((self.epoch_samples - self.window_samples) // self.window_step_samples) + 1

    @property
    def effective_positive_overlap_seconds(self) -> float:
        if self.positive_overlap_ratio is not None:
            return float(self.window_seconds * self.positive_overlap_ratio)
        return float(self.positive_overlap_seconds)


@dataclass(frozen=True)
class ManifestInterval:
    source_path: Path
    source_npz: str
    row_index: int
    interval_index: int
    start_s: float
    end_s: float
    label: str
    binary_label: int
    fine_label: str
    phase: str
    confidence: str
    notes: str
    qc_warning: str = ""


def timing_from_config(config: dict | None) -> WindowTiming:
    config = config or {}
    overlap_ratio = config.get("positive_overlap_ratio", POSITIVE_OVERLAP_RATIO)
    return WindowTiming(
        fs=int(config.get("fs", FS)),
        epoch_seconds=float(config.get("epoch_seconds", EPOCH_SECONDS)),
        window_seconds=float(config.get("window_seconds", WINDOW_SECONDS)),
        window_step_seconds=float(config.get("window_step_seconds", WINDOW_STEP_SECONDS)),
        positive_overlap_seconds=float(config.get("positive_overlap_seconds", POSITIVE_OVERLAP_SECONDS)),
        positive_overlap_ratio=None if overlap_ratio is None else float(overlap_ratio),
    )


def parse_stage(path: Path) -> str:
    match = re.match(r"\d{4,8}_[^_]+_(before|seizure)(?:_?.+)?$", path.stem)
    return match.group(1) if match else "unknown"


def parse_session(path: Path) -> str:
    return path.stem.split("_", 1)[0]


def resolve_recording_path(data_dir: Path, recording: str) -> Path:
    """Resolve 'mouseX/stem' or a direct path to a preprocessed NPZ/NPY file."""
    value = Path(str(recording))
    candidates: list[Path] = []
    if value.is_absolute():
        candidates.append(value)
    elif len(value.parts) >= 2 and value.parts[0].lower().startswith("mouse"):
        mouse = value.parts[0]
        stem = Path(*value.parts[1:]).as_posix()
        candidates.extend(
            [
                data_dir / mouse / f"{stem}.npz",
                data_dir / mouse / f"{stem}.npy",
                data_dir / mouse / "data_npz" / f"{stem}.npz",
                data_dir / mouse / "data_npz" / f"{stem}.npy",
            ]
        )
    else:
        candidates.extend(
            path
            for mouse_dir in sorted(data_dir.glob("mouse*"))
            for path in [
                mouse_dir / f"{recording}.npz",
                mouse_dir / f"{recording}.npy",
                mouse_dir / "data_npz" / f"{recording}.npz",
                mouse_dir / "data_npz" / f"{recording}.npy",
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = ", ".join(str(candidate) for candidate in candidates[:8])
    raise FileNotFoundError(f"Could not resolve recording {recording!r}. Tried: {tried}")


def as_recording_item(item, default_role: str) -> tuple[str, str]:
    if isinstance(item, str):
        return item, default_role
    if isinstance(item, dict):
        recording = item.get("recording") or item.get("path") or item.get("file")
        if not recording:
            raise ValueError(f"Fixed split item must contain recording/path/file: {item}")
        return str(recording), str(item.get("role", default_role))
    raise TypeError(f"Unsupported fixed split item: {item!r}")


def infer_default_role(split_name: str, recording_path: Path) -> str:
    stage = parse_stage(recording_path)
    has_events = has_manual_seizure(recording_path)
    if split_name == "ood":
        return "ood_positive" if has_events else "ood_negative"
    if has_events:
        return "positive"
    return "hard_negative" if stage == "seizure" else "negative"


def build_fixed_split(
    dataset_entry: dict,
    data_dir: Path,
) -> tuple[list[Path], dict[Path, str], dict[Path, str]]:
    split_map: dict[Path, str] = {}
    role_map: dict[Path, str] = {}
    seen: dict[Path, str] = {}

    for split in FIXED_SPLIT_NAMES:
        for raw_item in dataset_entry.get("splits", {}).get(split, []):
            # Role defaults require the resolved path, so resolve first for strings.
            recording_text, role_text = as_recording_item(raw_item, default_role="")
            path = resolve_recording_path(data_dir, recording_text)
            role = role_text or infer_default_role(split, path)
            if path in seen:
                raise ValueError(f"Recording {path} appears in both {seen[path]} and {split}")
            seen[path] = split
            split_map[path] = split
            role_map[path] = role

    for raw_item in dataset_entry.get("exclude", []):
        recording_text, _ = as_recording_item(raw_item, default_role="exclude")
        path = resolve_recording_path(data_dir, recording_text)
        if path in seen:
            raise ValueError(f"Excluded recording {path} is also assigned to split {seen[path]}")

    return sorted(split_map), split_map, role_map


def deep_merge_dict(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key == "based_on":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_dataset_entry(datasets: dict, dataset_id: str) -> dict:
    if dataset_id not in datasets:
        available = ", ".join(sorted(datasets)) or "<none>"
        raise KeyError(f"Unknown dataset_id {dataset_id!r}. Available dataset ids: {available}")
    entry = dict(datasets[dataset_id])
    parent_id = entry.get("based_on")
    if not parent_id:
        return entry
    parent = resolve_dataset_entry(datasets, str(parent_id))
    return deep_merge_dict(parent, entry)


def npz_duration_s(source_path: Path) -> tuple[float, int, float]:
    with np.load(source_path, allow_pickle=False) as npz:
        fs = float(np.asarray(npz["fs"]).item()) if "fs" in npz.files else float(FS)
        if "eeg" in npz.files:
            n_samples = int(npz["eeg"].shape[0])
        else:
            n_samples = int(npz[npz.files[0]].shape[0])
    return n_samples / fs, n_samples, fs


def resolve_manifest_time(value: object, duration_s: float) -> tuple[float | None, str]:
    text = str(value).strip()
    lower = text.lower()
    if lower == "end":
        return duration_s, "end_placeholder_resolved"
    if lower in MANIFEST_PLACEHOLDERS:
        return None, f"{lower}_placeholder_ignored"
    try:
        return float(text), ""
    except ValueError:
        return None, f"invalid_time_{text}"


def resolve_manifest_path(manifest_value: str, dataset_config_path: str | None = None) -> Path:
    manifest_path = Path(manifest_value)
    if manifest_path.is_absolute():
        return manifest_path
    if dataset_config_path:
        base = Path(dataset_config_path).resolve().parent
    else:
        base = PROJECT_ROOT / "configs"
    return (base / manifest_path).resolve()


def load_manifest_intervals(
    manifest_path: Path,
    data_dir: Path,
    output_dir: Path | None = None,
) -> list[ManifestInterval]:
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    required = {
        "source_npz",
        "start_s",
        "end_s",
        "label",
        "binary_label",
        "fine_label",
        "phase",
        "confidence",
        "notes",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"{manifest_path} missing required columns: {sorted(missing)}")

    intervals: list[ManifestInterval] = []
    resolved_rows = []
    qc_rows = []
    per_source_counts: dict[str, int] = {}
    for row_idx, row in manifest.iterrows():
        source_npz = str(row["source_npz"]).replace("\\", "/")
        source_path = (data_dir / source_npz).resolve()
        warnings_for_row: list[str] = []
        errors_for_row: list[str] = []
        duration = np.nan
        n_samples = np.nan
        source_fs = np.nan
        resolved_start = np.nan
        resolved_end = np.nan
        include_for_training = False

        if not source_path.exists():
            errors_for_row.append("missing_npz")
        else:
            duration, n_samples, source_fs = npz_duration_s(source_path)
            start_value, start_warning = resolve_manifest_time(row["start_s"], float(duration))
            end_value, end_warning = resolve_manifest_time(row["end_s"], float(duration))
            warnings_for_row.extend([item for item in [start_warning, end_warning] if item])
            if start_value is not None and end_value is not None:
                resolved_start = max(0.0, float(start_value))
                resolved_end = float(end_value)
                if float(start_value) < 0.0:
                    warnings_for_row.append("start_clipped_to_zero")
                if resolved_end > float(duration):
                    warnings_for_row.append("end_clipped_to_duration")
                    resolved_end = float(duration)
                if resolved_start >= float(duration):
                    errors_for_row.append("start_at_or_after_duration")
                if resolved_end <= resolved_start:
                    errors_for_row.append("end_le_start")
                try:
                    binary_label = int(row["binary_label"])
                except ValueError:
                    binary_label = -1
                    errors_for_row.append("invalid_binary_label")
                include_for_training = not errors_for_row and binary_label in {0, 1}
                if include_for_training:
                    per_source_counts[source_npz] = per_source_counts.get(source_npz, 0) + 1
                    intervals.append(
                        ManifestInterval(
                            source_path=source_path,
                            source_npz=source_npz,
                            row_index=int(row_idx),
                            interval_index=per_source_counts[source_npz],
                            start_s=float(resolved_start),
                            end_s=float(resolved_end),
                            label=str(row["label"]),
                            binary_label=binary_label,
                            fine_label=str(row["fine_label"]),
                            phase=str(row["phase"]),
                            confidence=str(row["confidence"]),
                            notes=str(row["notes"]),
                            qc_warning=";".join(sorted(set(warnings_for_row))),
                        )
                    )

        resolved_row = row.to_dict()
        resolved_row.update(
            {
                "resolved_start_s": "" if pd.isna(resolved_start) else f"{float(resolved_start):.6f}",
                "resolved_end_s": "" if pd.isna(resolved_end) else f"{float(resolved_end):.6f}",
                "npz_duration_s": "" if pd.isna(duration) else f"{float(duration):.6f}",
                "npz_n_samples": "" if pd.isna(n_samples) else int(n_samples),
                "npz_fs": "" if pd.isna(source_fs) else f"{float(source_fs):.6g}",
                "include_for_training": int(include_for_training),
                "qc_warning": ";".join(sorted(set(warnings_for_row))),
                "qc_error": ";".join(sorted(set(errors_for_row))),
            }
        )
        resolved_rows.append(resolved_row)
        qc_rows.append(
            {
                "row_index": int(row_idx),
                "source_npz": source_npz,
                "label": row["label"],
                "binary_label": row["binary_label"],
                "fine_label": row["fine_label"],
                "phase": row["phase"],
                "original_start_s": row["start_s"],
                "original_end_s": row["end_s"],
                "resolved_start_s": resolved_row["resolved_start_s"],
                "resolved_end_s": resolved_row["resolved_end_s"],
                "npz_duration_s": resolved_row["npz_duration_s"],
                "include_for_training": int(include_for_training),
                "warning": resolved_row["qc_warning"],
                "error": resolved_row["qc_error"],
            }
        )

    if output_dir is not None:
        pd.DataFrame(resolved_rows).to_csv(output_dir / "resolved_manifest.csv", index=False)
        pd.DataFrame(qc_rows).to_csv(output_dir / "interval_qc_report.csv", index=False)
    return intervals


def split_for_interval_epoch(epoch_idx: int, n_epochs: int, train_ratio: float, val_ratio: float) -> str:
    if n_epochs <= 1:
        return "train"
    if n_epochs == 2:
        return "train" if epoch_idx == 0 else "test"
    n_train = max(1, int(round(n_epochs * train_ratio)))
    n_val = max(1, int(round(n_epochs * val_ratio)))
    if n_train + n_val >= n_epochs:
        n_train = max(1, n_epochs - 2)
        n_val = 1
    if epoch_idx < n_train:
        return "train"
    if epoch_idx < n_train + n_val:
        return "val"
    return "test"


def manifest_interval_events(interval: ManifestInterval) -> list[tuple[float, float]]:
    if interval.binary_label == 1:
        return [(interval.start_s, interval.end_s)]
    return []


def load_manual_events(source_path: Path, require_manual_for_seizure: bool) -> list[tuple[float, float]]:
    label_path = sidecar_path_for(source_path, "_seizure_tag.csv")
    stage = parse_stage(source_path)
    if not label_path.exists():
        if stage == "seizure" and require_manual_for_seizure:
            raise FileNotFoundError(f"Missing manual label CSV for seizure recording: {label_path}")
        return []

    labels = pd.read_csv(label_path)
    if labels.empty or not {"event_start_s", "event_end_s"}.issubset(labels.columns):
        if stage == "seizure" and require_manual_for_seizure:
            raise ValueError(f"No event_start_s/event_end_s in {label_path}")
        return []

    if "label_type" in labels.columns:
        labels = labels[labels["label_type"].astype(str).str.lower() == "manual"]
    if "review_status" in labels.columns:
        labels = labels[~labels["review_status"].astype(str).str.lower().isin(REJECT_STATUSES)]
    labels = labels.dropna(subset=["event_start_s", "event_end_s"], how="any")

    events = []
    for _, row in labels.iterrows():
        start = float(row["event_start_s"])
        end = float(row["event_end_s"])
        if end > start:
            events.append((start, end))

    if stage == "seizure" and require_manual_for_seizure and not events:
        raise ValueError(f"No accepted manual events found in {label_path}")
    return events


def seizure_overlap_seconds(window_start_s: float, window_end_s: float, events: list[tuple[float, float]]) -> float:
    overlap = 0.0
    for event_start, event_end in events:
        overlap += max(0.0, min(window_end_s, event_end) - max(window_start_s, event_start))
    return float(overlap)


def is_positive_window(window_start_s: float, events: list[tuple[float, float]], timing: WindowTiming) -> bool:
    window_end_s = window_start_s + timing.window_seconds
    overlap = seizure_overlap_seconds(window_start_s, window_end_s, events)
    return overlap >= timing.effective_positive_overlap_seconds


def window_labels_for_epoch(epoch_start_s: float, events: list[tuple[float, float]], timing: WindowTiming) -> np.ndarray:
    n_windows = timing.n_windows
    labels = np.zeros(n_windows, dtype=np.int64)
    for window_idx in range(n_windows):
        win_start = epoch_start_s + window_idx * timing.window_step_seconds
        if is_positive_window(win_start, events, timing):
            labels[window_idx] = 1
    return labels


def split_one_stage(files: list[Path], rng: random.Random, train_ratio: float, val_ratio: float) -> dict[Path, str]:
    shuffled = files[:]
    rng.shuffle(shuffled)
    n_total = len(shuffled)
    if n_total == 0:
        return {}

    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_test = n_total - n_train - n_val

    if n_total >= 3:
        if n_val < 1:
            n_val = 1
        if n_test < 1:
            n_test = 1
        n_train = n_total - n_val - n_test
    elif n_total == 2:
        n_train, n_val, n_test = 1, 1, 0
    else:
        n_train, n_val, n_test = 1, 0, 0

    split_map = {}
    for idx, path in enumerate(shuffled):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"
        split_map[path] = split
    return split_map


def split_by_recording(files: list[Path], seed: int, train_ratio: float, val_ratio: float) -> dict[Path, str]:
    rng = random.Random(seed)
    split_map = {}
    known_stages = ["before", "seizure"]
    for stage in known_stages:
        stage_files = [path for path in files if parse_stage(path) == stage]
        split_map.update(split_one_stage(stage_files, rng, train_ratio, val_ratio))
    unknown_files = [path for path in files if parse_stage(path) not in known_stages]
    split_map.update(split_one_stage(unknown_files, rng, train_ratio, val_ratio))
    return split_map


def has_manual_seizure(source_path: Path) -> bool:
    return bool(load_manual_events(source_path, require_manual_for_seizure=False))


def round_robin_folds(items: list[Path], n_folds: int, rng: random.Random) -> list[list[Path]]:
    shuffled = items[:]
    rng.shuffle(shuffled)
    folds = [[] for _ in range(n_folds)]
    for idx, item in enumerate(shuffled):
        folds[idx % n_folds].append(item)
    return folds


def grouped_folds(files: list[Path], group_fn, seed: int, n_folds: int) -> list[list[Path]]:
    rng = random.Random(seed)
    groups: dict[str, list[Path]] = {}
    for path in files:
        groups.setdefault(str(group_fn(path)), []).append(path)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    n_actual_folds = min(max(1, n_folds), len(group_items))
    folds = [[] for _ in range(n_actual_folds)]
    for idx, (_, paths) in enumerate(group_items):
        folds[idx % n_actual_folds].extend(paths)
    return folds


def npz_stratified_folds(files: list[Path], seed: int, n_folds: int) -> list[list[Path]]:
    rng = random.Random(seed)
    positive = [path for path in files if has_manual_seizure(path)]
    positive_set = set(positive)
    negative = [path for path in files if path not in positive_set]
    n_actual_folds = min(max(1, n_folds), max(1, len(files)))
    folds = [[] for _ in range(n_actual_folds)]
    for idx, item in enumerate(round_robin_folds(positive, n_actual_folds, rng)):
        folds[idx].extend(item)
    for idx, item in enumerate(round_robin_folds(negative, n_actual_folds, rng)):
        folds[idx].extend(item)
    return folds


def cv_holdout_maps(folds: list[list[Path]]) -> list[dict[Path, str]]:
    fold_maps = []
    n_folds = len(folds)
    for test_idx in range(n_folds):
        val_idx = (test_idx + 1) % n_folds if n_folds > 1 else test_idx
        split_map = {}
        for idx, fold_files in enumerate(folds):
            if idx == test_idx:
                split = "test"
            elif idx == val_idx:
                split = "val"
            else:
                split = "train"
            for path in fold_files:
                split_map[path] = split
        fold_maps.append(split_map)
    return fold_maps


def build_cv_split_maps(files: list[Path], protocol: str, seed: int, n_folds: int) -> list[dict[Path, str]]:
    if protocol == "npz-5cv":
        folds = npz_stratified_folds(files, seed=seed, n_folds=n_folds)
    elif protocol == "LOSO":
        folds = grouped_folds(files, group_fn=mouse_name_from_path, seed=seed, n_folds=n_folds)
    elif protocol == "cross-session":
        folds = grouped_folds(files, group_fn=parse_session, seed=seed, n_folds=n_folds)
    else:
        raise ValueError(f"Unknown CV protocol: {protocol}")
    return cv_holdout_maps(folds)


def save_rows(rows: list[dict], output_dir: Path, split: str) -> None:
    manifest_path = output_dir / f"manifest_{split}.csv"
    split_rows = [row for row in rows if row["split"] == split]
    if not split_rows:
        return
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
        writer.writeheader()
        writer.writerows(split_rows)


def slice_one_file(
    source_path: Path,
    output_dir: Path,
    split: str,
    require_manual_for_seizure: bool,
    timing: WindowTiming,
    fold_id: int | None = None,
    protocol: str = "holdout",
    recording_role: str = "",
) -> list[dict]:
    data = load_training_channels(source_path)

    events = load_manual_events(source_path, require_manual_for_seizure=require_manual_for_seizure)
    epoch_samples = timing.epoch_samples
    n_epochs = data.shape[0] // epoch_samples
    split_dir = output_dir / "slices" / split
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for epoch_idx in range(n_epochs):
        start_sample = epoch_idx * epoch_samples
        end_sample = start_sample + epoch_samples
        epoch = data[start_sample:end_sample].astype(np.float32)
        epoch_start_s = start_sample / FS
        labels = window_labels_for_epoch(epoch_start_s, events, timing=timing)

        mouse_name = mouse_name_from_path(source_path)
        stem = f"{mouse_name}_{source_path.stem}_epoch{epoch_idx:04d}"
        slice_path = split_dir / f"{stem}.npy"
        label_path = split_dir / f"{stem}_labels.npy"
        np.save(slice_path, epoch)
        np.save(label_path, labels)

        rows.append(
            {
                "split": split,
                "fold_id": "" if fold_id is None else int(fold_id),
                "protocol": protocol,
                "slice_path": str(slice_path.relative_to(output_dir)),
                "label_path": str(label_path.relative_to(output_dir)),
                "source_npy": portable_path(source_path),
                "mouse": mouse_name,
                "recording": source_path.stem,
                "stage": parse_stage(source_path),
                "session": parse_session(source_path),
                "recording_role": recording_role,
                "has_manual_seizure": bool(events),
                "n_manual_events": len(events),
                "epoch_index": epoch_idx,
                "epoch_start_s": epoch_start_s,
                "epoch_end_s": epoch_start_s + timing.epoch_seconds,
                "fs": timing.fs,
                "epoch_seconds": timing.epoch_seconds,
                "window_seconds": timing.window_seconds,
                "window_step_seconds": timing.window_step_seconds,
                "positive_overlap_seconds": timing.positive_overlap_seconds,
                "positive_overlap_ratio": timing.positive_overlap_ratio if timing.positive_overlap_ratio is not None else "",
                "effective_positive_overlap_seconds": timing.effective_positive_overlap_seconds,
                "window_samples": timing.window_samples,
                "window_step_samples": timing.window_step_samples,
                "n_positive_windows": int(labels.sum()),
                "n_windows": len(labels),
            }
        )
    return rows


def slice_dataset(
    files: list[Path],
    output_dir: Path,
    split_map: dict[Path, str],
    require_manual_for_seizure: bool,
    protocol: str,
    timing: WindowTiming,
    fold_id: int | None = None,
    role_map: dict[Path, str] | None = None,
    splits: list[str] | None = None,
) -> list[dict]:
    rows = []
    role_map = role_map or {}
    splits = splits or DEFAULT_SPLITS
    for source_path in files:
        try:
            rows.extend(
                slice_one_file(
                    source_path,
                    output_dir,
                    split=split_map[source_path],
                    require_manual_for_seizure=require_manual_for_seizure,
                    timing=timing,
                    fold_id=fold_id,
                    protocol=protocol,
                    recording_role=role_map.get(source_path, ""),
                )
            )
            print(f"Sliced {source_path}")
        except Exception as exc:
            warnings.warn(f"Skipping {source_path}: {exc}")

    for split in splits:
        save_rows(rows, output_dir, split)
    pd.DataFrame(rows).to_csv(output_dir / "manifest_all.csv", index=False)
    return rows


def slice_manifest_interval(
    interval: ManifestInterval,
    output_dir: Path,
    timing: WindowTiming,
    protocol: str,
    train_ratio: float,
    val_ratio: float,
    split_strategy: str,
) -> list[dict]:
    if split_strategy != "interval_time":
        raise ValueError(f"Unsupported manifest split_strategy={split_strategy!r}; currently supported: interval_time")

    data = load_training_channels(interval.source_path)
    interval_start_sample = int(round(interval.start_s * timing.fs))
    interval_end_sample = int(round(interval.end_s * timing.fs))
    interval_end_sample = min(interval_end_sample, data.shape[0])
    usable_samples = max(0, interval_end_sample - interval_start_sample)
    n_epochs = usable_samples // timing.epoch_samples
    if n_epochs <= 0:
        warnings.warn(
            f"Skipping manifest interval with no full epoch: {interval.source_npz} "
            f"{interval.start_s:.3f}-{interval.end_s:.3f}s"
        )
        return []

    mouse_name = mouse_name_from_path(interval.source_path)
    rows = []
    events = manifest_interval_events(interval)
    for epoch_idx in range(n_epochs):
        split = split_for_interval_epoch(epoch_idx, n_epochs, train_ratio=train_ratio, val_ratio=val_ratio)
        split_dir = output_dir / "slices" / split
        split_dir.mkdir(parents=True, exist_ok=True)

        start_sample = interval_start_sample + epoch_idx * timing.epoch_samples
        end_sample = start_sample + timing.epoch_samples
        epoch = data[start_sample:end_sample].astype(np.float32)
        epoch_start_s = start_sample / timing.fs
        labels = window_labels_for_epoch(epoch_start_s, events, timing=timing)

        stem = (
            f"{mouse_name}_{interval.source_path.stem}"
            f"_int{interval.interval_index:02d}_epoch{epoch_idx:04d}"
        )
        slice_path = split_dir / f"{stem}.npy"
        label_path = split_dir / f"{stem}_labels.npy"
        np.save(slice_path, epoch)
        np.save(label_path, labels)
        rows.append(
            {
                "split": split,
                "fold_id": "",
                "protocol": protocol,
                "slice_path": str(slice_path.relative_to(output_dir)),
                "label_path": str(label_path.relative_to(output_dir)),
                "source_npy": portable_path(interval.source_path),
                "source_npz": interval.source_npz,
                "mouse": mouse_name,
                "recording": interval.source_path.stem,
                "stage": parse_stage(interval.source_path),
                "session": parse_session(interval.source_path),
                "recording_role": interval.fine_label,
                "has_manual_seizure": bool(interval.binary_label == 1),
                "n_manual_events": 1 if interval.binary_label == 1 else 0,
                "manifest_row_index": interval.row_index,
                "interval_index": interval.interval_index,
                "interval_start_s": interval.start_s,
                "interval_end_s": interval.end_s,
                "interval_label": interval.label,
                "binary_label": interval.binary_label,
                "fine_label": interval.fine_label,
                "phase": interval.phase,
                "confidence": interval.confidence,
                "interval_notes": interval.notes,
                "interval_qc_warning": interval.qc_warning,
                "epoch_index": epoch_idx,
                "epoch_start_s": epoch_start_s,
                "epoch_end_s": epoch_start_s + timing.epoch_seconds,
                "fs": timing.fs,
                "epoch_seconds": timing.epoch_seconds,
                "window_seconds": timing.window_seconds,
                "window_step_seconds": timing.window_step_seconds,
                "positive_overlap_seconds": timing.positive_overlap_seconds,
                "positive_overlap_ratio": timing.positive_overlap_ratio if timing.positive_overlap_ratio is not None else "",
                "effective_positive_overlap_seconds": timing.effective_positive_overlap_seconds,
                "window_samples": timing.window_samples,
                "window_step_samples": timing.window_step_samples,
                "n_positive_windows": int(labels.sum()),
                "n_windows": len(labels),
            }
        )
    return rows


def slice_manifest_dataset(
    intervals: list[ManifestInterval],
    output_dir: Path,
    protocol: str,
    timing: WindowTiming,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    split_strategy: str = "interval_time",
) -> list[dict]:
    rows = []
    for interval in intervals:
        rows.extend(
            slice_manifest_interval(
                interval,
                output_dir=output_dir,
                timing=timing,
                protocol=protocol,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                split_strategy=split_strategy,
            )
        )
        print(
            f"Sliced manifest interval {interval.source_npz} "
            f"{interval.start_s:.3f}-{interval.end_s:.3f}s label={interval.binary_label}"
        )

    for split in DEFAULT_SPLITS:
        save_rows(rows, output_dir, split)
    pd.DataFrame(rows).to_csv(output_dir / "manifest_all.csv", index=False)
    return rows


def sample_starts_from_intervals(intervals: list[tuple[float, float]], timing: WindowTiming, stride_s: float) -> list[float]:
    starts = []
    for start_s, end_s in intervals:
        last_start = end_s - timing.window_seconds
        if last_start < start_s:
            continue
        count = int((last_start - start_s) // stride_s) + 1
        starts.extend(start_s + idx * stride_s for idx in range(count))
    return starts


def sample_starts_for_duration(duration_s: float, timing: WindowTiming, stride_s: float) -> list[float]:
    return sample_starts_from_intervals([(0.0, duration_s)], timing=timing, stride_s=stride_s)


def window_pool_from_files(files: list[Path], timing: WindowTiming, aug_stride_s: float) -> dict[str, list[tuple[Path, int]]]:
    pools: dict[str, list[tuple[Path, int]]] = {"positive": [], "negative": []}
    for path in files:
        data = load_training_channels(path)
        duration_s = len(data) / timing.fs
        events = load_manual_events(path, require_manual_for_seizure=False)
        for start_s in sample_starts_for_duration(duration_s, timing=timing, stride_s=aug_stride_s):
            start_sample = int(round(start_s * timing.fs))
            if start_sample + timing.window_samples <= len(data):
                pool_name = "positive" if is_positive_window(start_s, events, timing) else "negative"
                pools[pool_name].append((path, start_sample))
    return pools


def load_window(path: Path, start_sample: int, timing: WindowTiming, cache: dict[Path, np.ndarray]) -> np.ndarray:
    if path not in cache:
        cache[path] = load_training_channels(path)
    data = cache[path]
    return data[start_sample : start_sample + timing.window_samples].astype(np.float32)


def shift_window(window: np.ndarray, shift_samples: int) -> np.ndarray:
    if shift_samples == 0:
        return window
    output = np.zeros_like(window)
    if shift_samples > 0:
        output[shift_samples:] = window[:-shift_samples]
    else:
        output[:shift_samples] = window[-shift_samples:]
    return output


def augment_window(window: np.ndarray, rng: np.random.Generator, config: dict, timing: WindowTiming) -> np.ndarray:
    output = window.astype(np.float32, copy=True)

    scale_range = config.get("amplitude_scale_range", [1.0, 1.0])
    if scale_range:
        scale = rng.uniform(float(scale_range[0]), float(scale_range[1]))
        output *= np.float32(scale)

    noise_std_range = config.get("noise_std_fraction_range", [0.0, 0.0])
    if noise_std_range:
        frac = rng.uniform(float(noise_std_range[0]), float(noise_std_range[1]))
        if frac > 0:
            std = np.nanstd(output, axis=0, keepdims=True)
            noise = rng.normal(0.0, frac, size=output.shape).astype(np.float32) * np.where(std > 0, std, 1.0)
            output += noise.astype(np.float32)

    shift_range_s = config.get("time_shift_seconds_range", [0.0, 0.0])
    if shift_range_s:
        shift_s = rng.uniform(float(shift_range_s[0]), float(shift_range_s[1]))
        output = shift_window(output, int(round(shift_s * timing.fs)))

    dropout_prob = float(config.get("channel_dropout_probability", 0.0))
    if dropout_prob > 0 and rng.random() < dropout_prob:
        max_drop = int(config.get("channel_dropout_max_channels", 1))
        eeg_channels = min(6, output.shape[1])
        n_drop = int(rng.integers(1, max_drop + 1))
        n_drop = min(n_drop, eeg_channels)
        channels = rng.choice(np.arange(eeg_channels), size=n_drop, replace=False)
        output[:, channels] = 0.0

    return np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def generate_real_epoch_augmented_train(
    base_rows: list[dict],
    output_dir: Path,
    timing: WindowTiming,
    config: dict,
    dataset_id: str,
) -> list[dict]:
    """Augment real train epochs without synthetic window stitching.

    This preserves each epoch's temporal structure and labels. It is intended as
    the conservative augmentation strategy for event-level false-positive control.
    """
    train_rows = [row for row in base_rows if row.get("split") == "train"]
    if not train_rows:
        return []

    rng = np.random.default_rng(int(config.get("seed", 2026)))
    positive_rows = [row for row in train_rows if int(row.get("n_positive_windows", 0)) > 0]
    negative_rows = [row for row in train_rows if int(row.get("n_positive_windows", 0)) == 0]

    if "total_epochs" in config:
        total_epochs = int(config["total_epochs"])
    else:
        copies_per_epoch = int(config.get("copies_per_epoch", 1))
        total_epochs = len(train_rows) * max(0, copies_per_epoch)
    if total_epochs <= 0:
        return []

    positive_epoch_fraction = config.get("positive_epoch_fraction")
    output_split_dir = output_dir / "npz_aug" / "slices" / "train_aug"
    output_split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    plan_rows = []
    pos_count = neg_count = 0
    for aug_idx in range(total_epochs):
        if positive_epoch_fraction is None or not positive_rows or not negative_rows:
            source_row = train_rows[int(rng.integers(0, len(train_rows)))]
        elif rng.random() < float(positive_epoch_fraction):
            source_row = positive_rows[int(rng.integers(0, len(positive_rows)))]
        else:
            source_row = negative_rows[int(rng.integers(0, len(negative_rows)))]

        epoch = np.load(output_dir / source_row["slice_path"]).astype(np.float32)
        labels = np.load(output_dir / source_row["label_path"]).astype(np.int64)
        augmented = augment_window(epoch, rng, config=config, timing=timing)
        is_positive_epoch = int(labels.sum()) > 0
        pos_count += int(is_positive_epoch)
        neg_count += int(not is_positive_epoch)

        stem = f"aug_{dataset_id}_real_epoch_{aug_idx:05d}"
        slice_path = output_split_dir / f"{stem}.npy"
        label_path = output_split_dir / f"{stem}_labels.npy"
        np.save(slice_path, augmented)
        np.save(label_path, labels)

        row = dict(source_row)
        row.update(
            {
                "split": "train",
                "slice_path": str(slice_path.relative_to(output_dir)),
                "label_path": str(label_path.relative_to(output_dir)),
                "recording": stem,
                "recording_role": "aug_real_epoch_transform",
                "augmentation_strategy": "real_epoch_transform",
                "augmentation_source_recording": source_row.get("recording", ""),
                "augmentation_source_slice": source_row.get("slice_path", ""),
            }
        )
        rows.append(row)

    plan_rows.append(
        {
            "strategy": "real_epoch_transform",
            "n_aug_epochs": len(rows),
            "n_positive_epochs": pos_count,
            "n_negative_epochs": neg_count,
            "n_windows": sum(int(row.get("n_windows", 0)) for row in rows),
            "n_positive_windows": sum(int(row.get("n_positive_windows", 0)) for row in rows),
        }
    )
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "manifest_train_aug.csv", index=False)
        pd.DataFrame(plan_rows).to_csv(output_dir / "augmentation_summary.csv", index=False)
    return rows


def build_augmented_epoch(
    pools: dict[str, list[tuple[Path, int]]],
    timing: WindowTiming,
    rng: np.random.Generator,
    config: dict,
    mode: str,
    positive_ratio: float,
    cache: dict[Path, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if not pools["positive"] or not pools["negative"]:
        raise ValueError("Augmentation requires at least one positive and one negative source window")
    n_windows = timing.n_windows
    if mode == "all_positive":
        labels = np.ones(n_windows, dtype=np.int64)
    elif mode == "all_negative":
        labels = np.zeros(n_windows, dtype=np.int64)
    else:
        n_positive = max(1, min(n_windows - 1, int(round(n_windows * positive_ratio))))
        if mode == "neg_to_pos":
            labels = np.array([0] * (n_windows - n_positive) + [1] * n_positive, dtype=np.int64)
        elif mode == "pos_to_neg":
            labels = np.array([1] * n_positive + [0] * (n_windows - n_positive), dtype=np.int64)
        else:
            raise ValueError(f"Unknown augmentation epoch mode: {mode}")

    windows = np.empty((n_windows, timing.window_samples, 7), dtype=np.float32)
    for idx, label in enumerate(labels):
        pool_name = "positive" if label else "negative"
        source_path, start_sample = pools[pool_name][int(rng.integers(0, len(pools[pool_name])))]
        windows[idx] = augment_window(load_window(source_path, start_sample, timing, cache=cache), rng, config=config, timing=timing)
    return windows, labels


def ratios_for_aug_mode(mode: str, positive_ratios: list[float]) -> list[float]:
    if mode == "all_positive":
        return [1.0]
    if mode == "all_negative":
        return [0.0]
    return positive_ratios


def distribute_count(total: int, keys: list[tuple[str, float]]) -> dict[tuple[str, float], int]:
    if total < 0:
        raise ValueError("Augmentation epoch counts must be non-negative")
    if not keys:
        return {}
    base = total // len(keys)
    remainder = total % len(keys)
    return {key: base + (1 if idx < remainder else 0) for idx, key in enumerate(keys)}


def augmentation_epoch_plan(config: dict) -> list[tuple[str, float, int]]:
    modes = [str(mode) for mode in config.get("epoch_modes", ["all_negative", "all_positive", "neg_to_pos", "pos_to_neg"])]
    positive_ratios = [float(value) for value in config.get("positive_ratios", [0.3, 0.4, 0.5, 0.6, 0.7])]
    combo_keys = [(mode, ratio) for mode in modes for ratio in ratios_for_aug_mode(mode, positive_ratios)]

    if "mode_counts" in config:
        mode_counts = config["mode_counts"] or {}
        combo_counts: dict[tuple[str, float], int] = {}
        for mode in modes:
            ratios = ratios_for_aug_mode(mode, positive_ratios)
            count = int(mode_counts.get(mode, 0))
            combo_counts.update(distribute_count(count, [(mode, ratio) for ratio in ratios]))
    elif "total_epochs" in config:
        combo_counts = distribute_count(int(config["total_epochs"]), combo_keys)
    else:
        n_per_combo = int(config.get("epochs_per_mode", 20))
        combo_counts = {key: n_per_combo for key in combo_keys}

    return [(mode, ratio, count) for (mode, ratio), count in combo_counts.items() if count > 0]


def generate_augmented_train(
    files: list[Path],
    split_map: dict[Path, str],
    output_dir: Path,
    timing: WindowTiming,
    config: dict,
    dataset_id: str,
    base_rows: list[dict] | None = None,
) -> list[dict]:
    if not config.get("enabled", False):
        return []
    strategy = str(config.get("strategy", "synthetic_window_mix"))
    if strategy == "real_epoch_transform":
        return generate_real_epoch_augmented_train(
            base_rows or [],
            output_dir=output_dir,
            timing=timing,
            config=config,
            dataset_id=dataset_id,
        )
    if strategy != "synthetic_window_mix":
        raise ValueError(f"Unknown augmentation strategy: {strategy!r}")
    train_files = [path for path in files if split_map.get(path) == "train"]
    if not train_files:
        return []

    rng = np.random.default_rng(int(config.get("seed", 2026)))
    aug_stride_s = float(config.get("source_window_step_seconds", timing.window_step_seconds))
    pools = window_pool_from_files(train_files, timing=timing, aug_stride_s=aug_stride_s)
    output_split_dir = output_dir / "npz_aug" / "slices" / "train_aug"
    output_split_dir.mkdir(parents=True, exist_ok=True)

    plan = augmentation_epoch_plan(config)
    if not plan:
        return []

    rows = []
    plan_rows = []
    aug_idx = 0
    cache: dict[Path, np.ndarray] = {}
    for mode, ratio, count in plan:
        combo_start_idx = aug_idx
        combo_pos_windows = 0
        combo_windows = 0
        for _ in range(count):
            windows, labels = build_augmented_epoch(
                pools,
                timing=timing,
                rng=rng,
                config=config,
                mode=mode,
                positive_ratio=ratio,
                cache=cache,
            )
            combo_pos_windows += int(labels.sum())
            combo_windows += int(len(labels))
            stem = f"aug_{dataset_id}_{mode}_p{ratio:.2f}_{aug_idx:05d}".replace(".", "p")
            slice_path = output_split_dir / f"{stem}.npy"
            label_path = output_split_dir / f"{stem}_labels.npy"
            np.save(slice_path, windows)
            np.save(label_path, labels)
            rows.append(
                {
                    "split": "train",
                    "fold_id": "",
                    "protocol": dataset_id,
                    "slice_path": str(slice_path.relative_to(output_dir)),
                    "label_path": str(label_path.relative_to(output_dir)),
                    "source_npy": "AUGMENTED",
                    "mouse": "aug",
                    "recording": stem,
                    "stage": "aug",
                    "session": "aug",
                    "recording_role": f"aug_{mode}",
                    "has_manual_seizure": bool(labels.sum()),
                    "n_manual_events": "",
                    "epoch_index": 0,
                    "epoch_start_s": 0.0,
                    "epoch_end_s": timing.epoch_seconds,
                    "fs": timing.fs,
                    "epoch_seconds": timing.epoch_seconds,
                    "window_seconds": timing.window_seconds,
                    "window_step_seconds": timing.window_step_seconds,
                    "positive_overlap_seconds": timing.positive_overlap_seconds,
                    "positive_overlap_ratio": timing.positive_overlap_ratio if timing.positive_overlap_ratio is not None else "",
                    "effective_positive_overlap_seconds": timing.effective_positive_overlap_seconds,
                    "window_samples": timing.window_samples,
                    "window_step_samples": timing.window_step_samples,
                    "n_positive_windows": int(labels.sum()),
                    "n_windows": len(labels),
                }
            )
            aug_idx += 1
        plan_rows.append(
            {
                "mode": mode,
                "positive_ratio": ratio,
                "n_aug_epochs": aug_idx - combo_start_idx,
                "n_windows": combo_windows,
                "n_positive_windows": combo_pos_windows,
                "n_negative_windows": combo_windows - combo_pos_windows,
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "manifest_train_aug.csv", index=False)
        pd.DataFrame(plan_rows).to_csv(output_dir / "augmentation_summary.csv", index=False)
    return rows


def dataset_metadata_lines(rows: list[dict], dataset_id: str, dataset_entry: dict, output_dir: Path) -> None:
    summary_rows = []
    for split in sorted({row["split"] for row in rows}):
        split_rows = [row for row in rows if row["split"] == split]
        summary_rows.append(
            {
                "dataset_id": dataset_id,
                "split": split,
                "n_epochs": len(split_rows),
                "n_recordings": len({row["recording"] for row in split_rows}),
                "n_windows": sum(int(row["n_windows"]) for row in split_rows),
                "n_positive_windows": sum(int(row["n_positive_windows"]) for row in split_rows),
                "n_negative_windows": sum(int(row["n_windows"]) - int(row["n_positive_windows"]) for row in split_rows),
                "mice": ";".join(sorted({str(row["mouse"]) for row in split_rows})),
                "recordings": ";".join(sorted({str(row["recording"]) for row in split_rows})),
            }
        )
    first_row = rows[0] if rows else {}
    pd.DataFrame(summary_rows).to_csv(output_dir / "dataset_summary.csv", index=False)
    (output_dir / "dataset_description.txt").write_text(
        "\n".join(
            [
                f"dataset_id: {dataset_id}",
                f"protocol: {dataset_entry.get('protocol', 'fixed')}",
                f"description: {dataset_entry.get('description', '')}",
                f"purpose: {dataset_entry.get('purpose', '')}",
                f"positive_overlap_ratio: {first_row.get('positive_overlap_ratio', '')}",
                f"positive_overlap_seconds_fallback: {first_row.get('positive_overlap_seconds', '')}",
                f"effective_positive_overlap_seconds: {first_row.get('effective_positive_overlap_seconds', '')}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def build_dataset_from_config(args: argparse.Namespace) -> int:
    config = load_yaml_config(args.dataset_config or "dataset.yml")
    datasets = config.get("datasets", {})
    dataset_entry = resolve_dataset_entry(datasets, args.dataset_id)
    data_root_value = dataset_entry.get("data_root", config.get("data_root", "../../data"))
    output_root_value = dataset_entry.get("output_root", config.get("output_root", "mouse_dataset"))
    data_dir = resolve_path(data_root_value)
    dataset_root = resolve_path(output_root_value)
    output_dir = dataset_root / args.dataset_id

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} already exists. Use --overwrite to rebuild only this dataset_id.")
        if output_dir.parent != dataset_root or output_dir.name != args.dataset_id:
            raise ValueError(f"Refusing to remove suspicious dataset directory: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    protocol = str(dataset_entry.get("protocol", "fixed"))
    require_manual_for_seizure = not bool(dataset_entry.get("allow_unlabeled_seizure", args.allow_unlabeled_seizure))
    timing_config = deep_merge_dict(config.get("timing", {}), dataset_entry.get("timing", {}))
    timing = timing_from_config(timing_config)

    if protocol == "manifest":
        manifest_value = dataset_entry.get("manifest")
        if not manifest_value:
            raise ValueError(f"dataset_id={args.dataset_id} uses protocol=manifest but has no manifest path")
        manifest_path = resolve_manifest_path(str(manifest_value), args.dataset_config)
        intervals = load_manifest_intervals(manifest_path, data_dir=data_dir, output_dir=output_dir)
        rows = slice_manifest_dataset(
            intervals,
            output_dir=output_dir,
            protocol=args.dataset_id,
            timing=timing,
            train_ratio=float(dataset_entry.get("train_ratio", 0.6)),
            val_ratio=float(dataset_entry.get("val_ratio", 0.2)),
            split_strategy=str(dataset_entry.get("split_strategy", "interval_time")),
        )
        dataset_metadata_lines(rows, args.dataset_id, dataset_entry, output_dir)
        print(f"Wrote manifest dataset_id={args.dataset_id} to {output_dir}")
        return 0

    if protocol != "fixed":
        raise ValueError(f"dataset.yml currently supports protocol: fixed, got {protocol!r}")
    files, split_map, role_map = build_fixed_split(dataset_entry, data_dir=data_dir)
    rows = slice_dataset(
        files,
        output_dir,
        split_map=split_map,
        require_manual_for_seizure=require_manual_for_seizure,
        protocol=args.dataset_id,
        timing=timing,
        role_map=role_map,
        splits=FIXED_SPLIT_NAMES,
    )
    aug_rows = generate_augmented_train(
        files,
        split_map=split_map,
        output_dir=output_dir,
        timing=timing,
        config=deep_merge_dict(config.get("augmentation", {}), dataset_entry.get("augmentation", {})),
        dataset_id=args.dataset_id,
        base_rows=rows,
    )
    if aug_rows:
        pd.DataFrame([*rows, *aug_rows]).to_csv(output_dir / "manifest_all_with_aug.csv", index=False)
    dataset_metadata_lines(rows, args.dataset_id, dataset_entry, output_dir)
    print(f"Wrote dataset_id={args.dataset_id} to {output_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Slice mouse EEG/EMG NPZ files into 30 s epochs.")
    parser.add_argument("--data-dir", default="../../data", help="Project data directory containing mouse*/ NPZ or legacy NPY files.")
    parser.add_argument("--output", default="mouse_dataset", help="Output dataset directory.")
    parser.add_argument("--dataset-config", default=None, help="Dataset registry YAML, usually configs/dataset.yml.")
    parser.add_argument("--dataset-id", default=None, help="Dataset id inside dataset.yml. Rebuilds only mouse_dataset/<dataset_id>.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--protocol", choices=["holdout", "npz-5cv", "LOSO", "cross-session"], default="holdout")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--allow-unlabeled-seizure", action="store_true", help="Treat seizure files without manual labels as all-negative.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dataset_id:
        return build_dataset_from_config(args)
    if args.protocol != "holdout" and args.n_folds < 2:
        raise ValueError("--n-folds must be at least 2 for CV protocols.")

    root = PROJECT_ROOT
    data_dir = (root / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    output_dir = (root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} already exists. Use --overwrite to rebuild it.")
        if output_dir.parent == output_dir or len(output_dir.parts) < 3:
            raise ValueError(f"Refusing to remove suspicious output directory: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_preprocessed_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No NPZ or NPY files found under {data_dir}")
    require_manual_for_seizure = not args.allow_unlabeled_seizure
    timing = WindowTiming()
    if args.protocol == "holdout":
        split_map = split_by_recording(files, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
        slice_dataset(
            files,
            output_dir,
            split_map=split_map,
            require_manual_for_seizure=require_manual_for_seizure,
            protocol=args.protocol,
            timing=timing,
            splits=DEFAULT_SPLITS,
        )
    else:
        cv_root = output_dir / args.protocol
        split_maps = build_cv_split_maps(files, protocol=args.protocol, seed=args.seed, n_folds=args.n_folds)
        fold_summaries = []
        for fold_id, split_map in enumerate(split_maps):
            fold_dir = cv_root / f"fold_{fold_id:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            rows = slice_dataset(
                files,
                fold_dir,
                split_map=split_map,
                require_manual_for_seizure=require_manual_for_seizure,
                protocol=args.protocol,
                timing=timing,
                fold_id=fold_id,
                splits=DEFAULT_SPLITS,
            )
            fold_summaries.append(
                {
                    "protocol": args.protocol,
                    "fold_id": fold_id,
                    "fold_dir": str(fold_dir.relative_to(output_dir)),
                    "n_train_recordings": len({row["recording"] for row in rows if row["split"] == "train"}),
                    "n_val_recordings": len({row["recording"] for row in rows if row["split"] == "val"}),
                    "n_test_recordings": len({row["recording"] for row in rows if row["split"] == "test"}),
                    "n_train_epochs": sum(row["split"] == "train" for row in rows),
                    "n_val_epochs": sum(row["split"] == "val" for row in rows),
                    "n_test_epochs": sum(row["split"] == "test" for row in rows),
                }
            )
        pd.DataFrame(fold_summaries).to_csv(cv_root / "fold_summary.csv", index=False)
    print(f"Wrote dataset to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
