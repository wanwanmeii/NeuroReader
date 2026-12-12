"""Event-level evaluation from window predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


WINDOW_STEP_SECONDS = 1.0
WINDOW_SECONDS = 4.0
EVENT_COLUMNS = ["source_npy", "event_index", "event_start_s", "event_end_s", "event_duration_s"]


def contiguous_regions(flags: list[bool]) -> list[tuple[int, int]]:
    regions = []
    start = None
    for idx, flag in enumerate(flags):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            regions.append((start, idx - 1))
            start = None
    if start is not None:
        regions.append((start, len(flags) - 1))
    return regions


def events_from_windows(
    df: pd.DataFrame,
    score_col: str,
    threshold: float,
    merge_gap: float,
    min_duration: float,
) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    for source_npy, group in df.groupby("source_npy", sort=False):
        group = group.sort_values("window_start_s").reset_index(drop=True)
        flags = (group[score_col].to_numpy() >= threshold).tolist()
        raw_events = []
        for start_idx, end_idx in contiguous_regions(flags):
            raw_events.append(
                [
                    float(group.loc[start_idx, "window_start_s"]),
                    float(group.loc[end_idx, "window_end_s"]),
                ]
            )

        merged = []
        for start, end in raw_events:
            if not merged or start - merged[-1][1] >= merge_gap:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)

        for event_idx, (start, end) in enumerate(merged):
            duration = end - start
            if duration < min_duration:
                continue
            rows.append(
                {
                    "source_npy": source_npy,
                    "event_index": int(event_idx),
                    "event_start_s": start,
                    "event_end_s": end,
                    "event_duration_s": duration,
                }
            )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def target_events_from_manifest(dataset_dir: Path, split: str) -> pd.DataFrame:
    manifest = pd.read_csv(dataset_dir / f"manifest_{split}.csv")
    rows = []
    for source_npy, group in manifest.groupby("source_npy", sort=False):
        group = group.sort_values("epoch_start_s")
        starts = []
        ends = []
        flags = []
        for _, row in group.iterrows():
            label_path = Path(str(row["label_path"]).replace("\\", "/"))
            labels = np.load(dataset_dir / label_path)
            step_s = float(row.get("window_step_seconds", WINDOW_STEP_SECONDS))
            window_s = float(row.get("window_seconds", WINDOW_SECONDS))
            for window_idx, label in enumerate(labels):
                start_s = float(row["epoch_start_s"]) + window_idx * step_s
                starts.append(start_s)
                ends.append(start_s + window_s)
                flags.append(bool(label))

        tmp = pd.DataFrame(
            {
                "source_npy": source_npy,
                "window_start_s": starts,
                "window_end_s": ends,
                "target_score": [1.0 if flag else 0.0 for flag in flags],
            }
        )
        events = events_from_windows(tmp, "target_score", threshold=0.5, merge_gap=0.0, min_duration=0.0)
        rows.extend(events.to_dict("records"))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def match_events(pred_events: pd.DataFrame, true_events: pd.DataFrame, match_overlap: float) -> tuple[pd.DataFrame, dict[str, float]]:
    match_rows = []
    tp = 0
    matched_true = set()
    matched_pred = set()

    for pred_idx, pred in pred_events.iterrows():
        candidates = true_events[true_events["source_npy"] == pred["source_npy"]]
        best_true_idx = None
        best_overlap = 0.0
        for true_idx, true in candidates.iterrows():
            if true_idx in matched_true:
                continue
            overlap = overlap_seconds(pred["event_start_s"], pred["event_end_s"], true["event_start_s"], true["event_end_s"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_true_idx = true_idx
        if best_true_idx is not None and best_overlap >= match_overlap:
            tp += 1
            matched_true.add(best_true_idx)
            matched_pred.add(pred_idx)
            true = true_events.loc[best_true_idx]
            match_rows.append(
                {
                    "source_npy": pred["source_npy"],
                    "pred_event_index": int(pred["event_index"]),
                    "true_event_index": int(true["event_index"]),
                    "pred_start_s": float(pred["event_start_s"]),
                    "pred_end_s": float(pred["event_end_s"]),
                    "true_start_s": float(true["event_start_s"]),
                    "true_end_s": float(true["event_end_s"]),
                    "overlap_s": float(best_overlap),
                    "latency_s": float(pred["event_start_s"] - true["event_start_s"]),
                }
            )

    fp = len(pred_events) - len(matched_pred)
    fn = len(true_events) - len(matched_true)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    metrics = {
        "true_events": int(len(true_events)),
        "pred_events": int(len(pred_events)),
        "matched_events": int(tp),
        "false_positive_events": int(fp),
        "false_negative_events": int(fn),
        "event_tp": int(tp),
        "event_fp": int(fp),
        "event_tn": 0,
        "event_fn": int(fn),
        "event_tn_note": "Event-level TN is not well-defined for sparse event matching.",
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
    }
    return pd.DataFrame(match_rows), metrics


def evaluate_events(
    dataset_dir: Path,
    predictions: pd.DataFrame,
    split: str,
    output_dir: Path | None = None,
    threshold: float = 0.5,
    merge_gap: float = 5.0,
    min_duration: float = 4.0,
    match_overlap: float = 1.0,
) -> dict[str, float]:
    pred_events = events_from_windows(
        predictions,
        score_col="probability",
        threshold=threshold,
        merge_gap=merge_gap,
        min_duration=min_duration,
    )
    true_events = target_events_from_manifest(dataset_dir, split)
    matches, metrics = match_events(pred_events, true_events, match_overlap=match_overlap)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pred_events.to_csv(output_dir / "pred_events.csv", index=False)
        true_events.to_csv(output_dir / "true_events.csv", index=False)
        matches.to_csv(output_dir / "event_matches.csv", index=False)
        (output_dir / "event_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
