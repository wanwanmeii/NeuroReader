"""Realtime-oriented seizure window and event evaluation.

The training data stores overlapping 4 s windows. For deployment, however, the
GUI only consumes the newest model decision at each update step. This module
therefore evaluates events from the decision timeline rather than from the full
4 s window extent:

    decision bin = [window_end_s - step_s, window_end_s]

Consecutive positive decision bins form a predicted event. There is no
application-level gap merging or minimum-duration filtering here; those are
separate alarm-policy choices and should not be used for model selection.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_STEP_SECONDS = 1.0
EPS = 1e-12
EVENT_COLUMNS = ["source_npy", "event_index", "event_start_s", "event_end_s", "event_duration_s", "n_bins"]


@dataclass(frozen=True)
class WindowMetrics:
    n_windows: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    positive_rate: float
    predicted_positive_rate: float


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 0 else 0.0


def overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(float(a_end), float(b_end)) - max(float(a_start), float(b_start)))


def _infer_step_seconds(group: pd.DataFrame) -> float:
    if "window_step_seconds" in group.columns:
        values = pd.to_numeric(group["window_step_seconds"], errors="coerce").dropna()
        values = values[values > 0]
        if len(values):
            return float(values.iloc[0])
    starts = np.sort(pd.to_numeric(group["window_start_s"], errors="coerce").dropna().unique())
    diffs = np.diff(starts)
    diffs = diffs[diffs > 1e-6]
    if diffs.size:
        return float(np.nanmedian(diffs))
    return DEFAULT_STEP_SECONDS


def window_metrics_from_predictions(predictions: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    probs = pd.to_numeric(predictions["probability"], errors="coerce").to_numpy(float)
    targets = pd.to_numeric(predictions["target"], errors="coerce").fillna(0).to_numpy(int)
    pred = (probs >= float(threshold)).astype(int)
    tp = int(((pred == 1) & (targets == 1)).sum())
    fp = int(((pred == 1) & (targets == 0)).sum())
    tn = int(((pred == 0) & (targets == 0)).sum())
    fn = int(((pred == 0) & (targets == 1)).sum())
    total = int(len(targets))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return asdict(
        WindowMetrics(
            n_windows=total,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            accuracy=_safe_div(tp + tn, total),
            precision=precision,
            recall=recall,
            specificity=specificity,
            f1=f1,
            positive_rate=_safe_div(tp + fn, total),
            predicted_positive_rate=_safe_div(tp + fp, total),
        )
    )


def choose_threshold_by_window_f1(
    predictions: pd.DataFrame,
    thresholds: Iterable[float] | None = None,
) -> tuple[float, dict[str, float | int], pd.DataFrame]:
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 4)
    rows = []
    best_threshold = 0.5
    best_metrics: dict[str, float | int] | None = None
    best_key: tuple[float, float, float, float] | None = None
    for threshold in thresholds:
        metrics = window_metrics_from_predictions(predictions, float(threshold))
        row = {"threshold": float(threshold), **metrics}
        rows.append(row)
        key = (
            float(metrics["f1"]),
            float(metrics["precision"]),
            float(metrics["recall"]),
            -abs(float(metrics["predicted_positive_rate"]) - float(metrics["positive_rate"])),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_metrics is None:
        raise ValueError("No thresholds were evaluated")
    sweep = pd.DataFrame(rows).sort_values(["f1", "precision", "recall"], ascending=[False, False, False])
    return best_threshold, best_metrics, sweep


def decision_bins_from_predictions(
    predictions: pd.DataFrame,
    score_col: str,
    threshold: float | None = None,
) -> pd.DataFrame:
    rows = []
    required = {"source_npy", "window_start_s", "window_end_s", score_col}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")

    for source_npy, group in predictions.groupby("source_npy", sort=False):
        group = group.sort_values(["window_end_s", "window_start_s"]).reset_index(drop=True)
        step_s = _infer_step_seconds(group)
        values = pd.to_numeric(group[score_col], errors="coerce").fillna(0.0).to_numpy(float)
        flags = values >= float(threshold) if threshold is not None else values.astype(bool)
        starts = pd.to_numeric(group["window_end_s"], errors="coerce").to_numpy(float) - step_s
        ends = pd.to_numeric(group["window_end_s"], errors="coerce").to_numpy(float)
        for idx, flag in enumerate(flags):
            rows.append(
                {
                    "source_npy": source_npy,
                    "bin_index": int(idx),
                    "bin_start_s": float(starts[idx]),
                    "bin_end_s": float(ends[idx]),
                    "score": float(values[idx]),
                    "flag": bool(flag),
                    "step_s": float(step_s),
                }
            )
    return pd.DataFrame(rows)


def events_from_decision_bins(bins: pd.DataFrame) -> pd.DataFrame:
    event_rows = []
    if bins.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    for source_npy, group in bins.groupby("source_npy", sort=False):
        group = group.sort_values(["bin_start_s", "bin_end_s"]).reset_index(drop=True)
        event_start = None
        event_end = None
        n_bins = 0
        event_idx = 0
        prev_end = None
        prev_step = DEFAULT_STEP_SECONDS
        for _, row in group.iterrows():
            flag = bool(row["flag"])
            start = float(row["bin_start_s"])
            end = float(row["bin_end_s"])
            step = float(row.get("step_s", DEFAULT_STEP_SECONDS))
            contiguous = prev_end is None or start <= float(prev_end) + max(1e-6, 0.25 * prev_step)
            if flag and event_start is None:
                event_start, event_end, n_bins = start, end, 1
            elif flag and contiguous:
                event_end = max(float(event_end), end)
                n_bins += 1
            elif flag:
                event_rows.append(
                    {
                        "source_npy": source_npy,
                        "event_index": event_idx,
                        "event_start_s": float(event_start),
                        "event_end_s": float(event_end),
                        "event_duration_s": float(event_end) - float(event_start),
                        "n_bins": int(n_bins),
                    }
                )
                event_idx += 1
                event_start, event_end, n_bins = start, end, 1
            elif event_start is not None:
                event_rows.append(
                    {
                        "source_npy": source_npy,
                        "event_index": event_idx,
                        "event_start_s": float(event_start),
                        "event_end_s": float(event_end),
                        "event_duration_s": float(event_end) - float(event_start),
                        "n_bins": int(n_bins),
                    }
                )
                event_idx += 1
                event_start, event_end, n_bins = None, None, 0
            prev_end = end
            prev_step = step
        if event_start is not None:
            event_rows.append(
                {
                    "source_npy": source_npy,
                    "event_index": event_idx,
                    "event_start_s": float(event_start),
                    "event_end_s": float(event_end),
                    "event_duration_s": float(event_end) - float(event_start),
                    "n_bins": int(n_bins),
                }
            )
    return pd.DataFrame(event_rows, columns=EVENT_COLUMNS)


def events_from_predictions(predictions: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_bins = decision_bins_from_predictions(predictions, "probability", threshold=threshold)
    target_bins = decision_bins_from_predictions(predictions, "target", threshold=0.5)
    return (
        events_from_decision_bins(pred_bins),
        events_from_decision_bins(target_bins),
        pred_bins,
    )


def _events_to_arrays(events: pd.DataFrame, source_npy: str) -> np.ndarray:
    subset = events[events["source_npy"] == source_npy].sort_values("event_start_s")
    if subset.empty:
        return np.zeros((0, 2), dtype=float)
    return subset[["event_start_s", "event_end_s"]].to_numpy(float)


def _any_overlap(ref: np.ndarray, hyp: np.ndarray) -> bool:
    return overlap_seconds(ref[0], ref[1], hyp[0], hyp[1]) > 0


def _calc_hf(ref: np.ndarray, hyp: np.ndarray) -> tuple[float, float]:
    """TAES partial hit / false-alarm contribution for one event pair.

    This is a continuous-seconds adaptation of NEDC Eval EEG v6.0.0. The
    denominator is the reference-event duration, as in the reference
    implementation.
    """

    start_r, stop_r = float(ref[0]), float(ref[1])
    start_h, stop_h = float(hyp[0]), float(hyp[1])
    ref_dur = max(stop_r - start_r, EPS)
    hit = 0.0
    fa = 0.0
    if start_h <= start_r and stop_h <= stop_r:
        hit = max(0.0, stop_h - start_r) / ref_dur
        fa = min(1.0, max(0.0, start_r - start_h) / ref_dur)
    elif start_h >= start_r and stop_h >= stop_r:
        hit = max(0.0, stop_r - start_h) / ref_dur
        fa = min(1.0, max(0.0, stop_h - stop_r) / ref_dur)
    elif start_h < start_r and stop_h > stop_r:
        hit = 1.0
        fa = min(1.0, ((stop_h - stop_r) + (start_r - start_h)) / ref_dur)
    else:
        hit = max(0.0, stop_h - start_h) / ref_dur
    return float(max(0.0, hit)), float(max(0.0, fa))


def _taes_hyp_sequence(ref: np.ndarray, hyp: np.ndarray, rind: int, hind: int, rflags: list[bool], hflags: list[bool]) -> tuple[float, float, float]:
    p_hit, p_fa = _calc_hf(ref[rind], hyp[hind])
    p_miss = 1.0 - p_hit
    rflags[rind] = False
    hflags[hind] = False
    for idx in range(hind + 1, len(hyp)):
        if hflags[idx] and _any_overlap(ref[rind], hyp[idx]):
            hflags[idx] = False
            ovlp_hit, ovlp_fa = _calc_hf(ref[rind], hyp[idx])
            p_hit += ovlp_hit
            p_miss -= ovlp_hit
            p_fa += ovlp_fa
    return float(max(0.0, p_hit)), float(max(0.0, p_miss)), float(max(0.0, p_fa))


def _taes_ref_sequence(ref: np.ndarray, hyp: np.ndarray, rind: int, hind: int, rflags: list[bool], hflags: list[bool]) -> tuple[float, float, float]:
    p_hit, p_fa = _calc_hf(ref[rind], hyp[hind])
    p_miss = 1.0 - p_hit
    hflags[hind] = False
    rflags[rind] = False
    for idx in range(rind + 1, len(ref)):
        if rflags[idx] and _any_overlap(ref[idx], hyp[hind]):
            rflags[idx] = False
            p_miss += 1.0
    return float(max(0.0, p_hit)), float(max(0.0, p_miss)), float(max(0.0, p_fa))


def _taes_partial(ref: np.ndarray, hyp: np.ndarray, rind: int, hind: int, rflags: list[bool], hflags: list[bool]) -> tuple[float, float, float]:
    if not _any_overlap(ref[rind], hyp[hind]):
        return 0.0, 0.0, 0.0
    if float(hyp[hind][1]) >= float(ref[rind][1]):
        return _taes_ref_sequence(ref, hyp, rind, hind, rflags, hflags)
    return _taes_hyp_sequence(ref, hyp, rind, hind, rflags, hflags)


def taes_counts(true_events: pd.DataFrame, pred_events: pd.DataFrame) -> dict[str, float]:
    """Return NEDC-style TAES hit, miss, and false-alarm equivalents.

    The partial-credit logic follows NEDC Eval EEG v6.0.0. After all
    overlapping event sequences have been scored, every unprocessed reference
    contributes one absolute miss and every unprocessed hypothesis contributes
    one absolute false alarm.
    """

    hit = miss = false_alarm = 0.0
    n_ref = int(len(true_events))
    n_hyp = int(len(pred_events))
    sources = sorted(set(true_events.get("source_npy", pd.Series(dtype=str))) | set(pred_events.get("source_npy", pd.Series(dtype=str))))
    for source in sources:
        ref = _events_to_arrays(true_events, source)
        hyp = _events_to_arrays(pred_events, source)
        rflags = [True] * len(ref)
        hflags = [True] * len(hyp)
        for rind in range(len(ref)):
            if not rflags[rind]:
                continue
            for hind in range(len(hyp)):
                if not hflags[hind]:
                    continue
                p_hit, p_miss, p_fa = _taes_partial(ref, hyp, rind, hind, rflags, hflags)
                hit += p_hit
                miss += p_miss
                false_alarm += p_fa
        # NEDC Eval EEG's update_abs_mf(): events with no same-label temporal
        # overlap are absolute errors, not zero-contribution events.
        miss += float(sum(rflags))
        false_alarm += float(sum(hflags))
    return {
        "taes_hit": float(hit),
        "taes_miss": float(miss),
        "taes_false_alarm": float(false_alarm),
        "taes_ref_events": int(n_ref),
        "taes_hyp_events": int(n_hyp),
    }


def ovlp_metrics(true_events: pd.DataFrame, pred_events: pd.DataFrame, total_hours: float) -> tuple[dict[str, float | int], pd.DataFrame]:
    match_rows = []
    true_hit_indices: set[int] = set()
    pred_hit_indices: set[int] = set()
    for true_idx, true in true_events.iterrows():
        candidates = pred_events[pred_events["source_npy"] == true["source_npy"]]
        first_latency = None
        max_overlap = 0.0
        for pred_idx, pred in candidates.iterrows():
            overlap = overlap_seconds(true["event_start_s"], true["event_end_s"], pred["event_start_s"], pred["event_end_s"])
            if overlap <= 0:
                continue
            true_hit_indices.add(int(true_idx))
            pred_hit_indices.add(int(pred_idx))
            max_overlap = max(max_overlap, overlap)
            latency = float(pred["event_start_s"]) - float(true["event_start_s"])
            first_latency = latency if first_latency is None else min(first_latency, latency)
            match_rows.append(
                {
                    "source_npy": true["source_npy"],
                    "true_event_index": int(true["event_index"]),
                    "pred_event_index": int(pred["event_index"]),
                    "true_start_s": float(true["event_start_s"]),
                    "true_end_s": float(true["event_end_s"]),
                    "pred_start_s": float(pred["event_start_s"]),
                    "pred_end_s": float(pred["event_end_s"]),
                    "overlap_s": float(overlap),
                    "latency_s": float(latency),
                }
            )
        if first_latency is not None and not any(
            row.get("is_first_detection", False)
            for row in match_rows
            if row["source_npy"] == true["source_npy"] and row["true_event_index"] == int(true["event_index"])
        ):
            # Mark the row with the earliest latency for latency summaries.
            for row in match_rows:
                if row["source_npy"] == true["source_npy"] and row["true_event_index"] == int(true["event_index"]) and abs(row["latency_s"] - first_latency) < 1e-9:
                    row["is_first_detection"] = True
                    row["true_max_overlap_s"] = float(max_overlap)
                    break

    n_true = int(len(true_events))
    n_pred = int(len(pred_events))
    true_hits = int(len(true_hit_indices))
    pred_hits = int(len(pred_hit_indices))
    fp = n_pred - pred_hits
    fn = n_true - true_hits
    precision = _safe_div(pred_hits, n_pred)
    recall = _safe_div(true_hits, n_true)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    first_latencies = [float(row["latency_s"]) for row in match_rows if row.get("is_first_detection", False)]
    return (
        {
            "ovlp_true_events": n_true,
            "ovlp_pred_events": n_pred,
            "ovlp_true_hits": true_hits,
            "ovlp_pred_hits": pred_hits,
            "ovlp_false_positive_events": int(fp),
            "ovlp_false_negative_events": int(fn),
            "ovlp_precision": precision,
            "ovlp_recall": recall,
            "ovlp_f1": f1,
            "ovlp_false_alarms_per_hour": _safe_div(fp, total_hours),
            "ovlp_false_alarms_per_24h": _safe_div(fp, total_hours) * 24.0 if total_hours > 0 else 0.0,
            "ovlp_latency_mean_s": float(np.mean(first_latencies)) if first_latencies else np.nan,
            "ovlp_latency_median_s": float(np.median(first_latencies)) if first_latencies else np.nan,
        },
        pd.DataFrame(match_rows),
    )


def total_hours_from_bins(pred_bins: pd.DataFrame) -> float:
    total_seconds = 0.0
    for _, group in pred_bins.groupby("source_npy", sort=False):
        if group.empty:
            continue
        total_seconds += float(group["bin_end_s"].max()) - float(group["bin_start_s"].min())
    return max(total_seconds / 3600.0, 0.0)


def event_duration_metrics(pred_events: pd.DataFrame, prefix: str = "pred") -> dict[str, float | int]:
    durations = pd.to_numeric(pred_events.get("event_duration_s", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(float)
    metrics: dict[str, float | int] = {f"{prefix}_event_count": int(len(durations))}
    for cutoff in (1.0, 4.0, 8.0, 12.0, 30.0):
        count = int((durations < cutoff).sum())
        metrics[f"{prefix}_events_lt_{int(cutoff)}s"] = count
        metrics[f"{prefix}_events_lt_{int(cutoff)}s_fraction"] = _safe_div(count, len(durations))
    if durations.size:
        metrics.update(
            {
                f"{prefix}_event_duration_mean_s": float(np.mean(durations)),
                f"{prefix}_event_duration_median_s": float(np.median(durations)),
                f"{prefix}_event_duration_min_s": float(np.min(durations)),
                f"{prefix}_event_duration_max_s": float(np.max(durations)),
            }
        )
    else:
        metrics.update(
            {
                f"{prefix}_event_duration_mean_s": np.nan,
                f"{prefix}_event_duration_median_s": np.nan,
                f"{prefix}_event_duration_min_s": np.nan,
                f"{prefix}_event_duration_max_s": np.nan,
            }
        )
    return metrics


def evaluate_online_events(
    predictions: pd.DataFrame,
    threshold: float,
    output_dir: Path | None = None,
) -> dict[str, float | int | str]:
    pred_events, true_events, pred_bins = events_from_predictions(predictions, threshold=threshold)
    total_hours = total_hours_from_bins(pred_bins)
    ovlp, matches = ovlp_metrics(true_events, pred_events, total_hours=total_hours)
    taes = taes_counts(true_events, pred_events)
    taes_precision = _safe_div(taes["taes_hit"], taes["taes_hit"] + taes["taes_false_alarm"])
    taes_recall = _safe_div(taes["taes_hit"], taes["taes_ref_events"])
    taes_f1 = _safe_div(2.0 * taes_precision * taes_recall, taes_precision + taes_recall)
    metrics: dict[str, float | int | str] = {
        "event_timeline": "decision_step_bins_from_window_end",
        "event_postprocessing": "none_no_merge_no_min_duration",
        "threshold": float(threshold),
        "total_eval_hours": float(total_hours),
        **window_metrics_from_predictions(predictions, threshold=threshold),
        **ovlp,
        **taes,
        "taes_precision": taes_precision,
        "taes_recall": taes_recall,
        "taes_f1": taes_f1,
        "taes_false_alarms_per_hour": _safe_div(taes["taes_false_alarm"], total_hours),
        "taes_false_alarms_per_24h": _safe_div(taes["taes_false_alarm"], total_hours) * 24.0 if total_hours > 0 else 0.0,
        **event_duration_metrics(pred_events, "pred"),
        **event_duration_metrics(true_events, "true"),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pred_events.to_csv(output_dir / "online_pred_events.csv", index=False)
        true_events.to_csv(output_dir / "online_true_events.csv", index=False)
        pred_bins.to_csv(output_dir / "online_decision_bins.csv", index=False)
        matches.to_csv(output_dir / "online_ovlp_matches.csv", index=False)
        (output_dir / "online_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

