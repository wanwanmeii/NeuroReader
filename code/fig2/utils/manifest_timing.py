"""Manifest timing helpers.

Dataset slicing is authoritative for epoch/window geometry and label thresholds.
Training configs may record requested values, but loaders use manifest columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd


TIMING_FIELDS = [
    "fs",
    "epoch_seconds",
    "window_seconds",
    "window_step_seconds",
    "positive_overlap_ratio",
    "effective_positive_overlap_seconds",
    "window_samples",
    "window_step_samples",
    "n_windows",
]

CONFIG_TIMING_FIELDS = ["epoch_seconds", "window_seconds", "window_step_seconds"]


def _fmt(value: Any) -> str:
    if value == "" or pd.isna(value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.6g}"


def _unique_text(series: pd.Series) -> str:
    values = []
    for value in series.dropna().unique():
        text = _fmt(value)
        if text != "":
            values.append(text)
    return ", ".join(sorted(values)) if values else "missing"


def manifest_timing_summary(dataset_dir: Path, split: str = "train") -> dict[str, str]:
    manifest_path = Path(dataset_dir) / f"manifest_{split}.csv"
    if not manifest_path.exists():
        return {"manifest": str(manifest_path), "status": "missing"}
    df = pd.read_csv(manifest_path)
    summary = {"manifest": str(manifest_path), "status": "ok"}
    for field in TIMING_FIELDS:
        if field in df.columns:
            summary[field] = _unique_text(df[field])
    return summary


def manifest_timing_lines(dataset_dir: Path, split: str = "train") -> list[str]:
    summary = manifest_timing_summary(dataset_dir, split=split)
    lines = [f"Dataset Timing ({split} manifest is authoritative):"]
    if summary.get("status") != "ok":
        lines.append(f"  manifest: {summary['manifest']} ({summary['status']})")
        return lines
    for field in TIMING_FIELDS:
        if field in summary:
            lines.append(f"  {field}: {summary[field]}")
    return lines


def config_timing_warning_lines(params: Mapping[str, Any], dataset_dir: Path, split: str = "train") -> list[str]:
    summary = manifest_timing_summary(dataset_dir, split=split)
    if summary.get("status") != "ok":
        return []
    warnings = []
    if summary.get("positive_overlap_ratio") in {None, "", "missing"}:
        warnings.append(
            "  positive_overlap_ratio: manifest missing "
            "(dataset may use legacy positive_overlap_seconds labels; rebuild dataset_id for ratio-based labels)"
        )
    for field in CONFIG_TIMING_FIELDS:
        if field not in params or field not in summary:
            continue
        manifest_values = {value.strip() for value in str(summary[field]).split(",") if value.strip()}
        config_text = _fmt(params[field])
        if config_text and manifest_values and config_text not in manifest_values:
            warnings.append(
                f"  {field}: config={config_text}, manifest={summary[field]} "
                "(training uses manifest; rebuild/select another dataset_id to change it)"
            )
    if not warnings:
        return []
    return ["Dataset Timing Warning:"] + warnings
