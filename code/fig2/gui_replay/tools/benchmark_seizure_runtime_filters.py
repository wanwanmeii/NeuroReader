#!/usr/bin/env python3
# Usage:
#   python tools/benchmark_seizure_runtime_filters.py --runtime-config seizure_model/runtime_profiles.yml --qc-root <released-npz-root> --raw-root <paired-h5-root> --output results/replay/filter_benchmark --step-seconds 30 --max-steps-per-recording 40

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GUI_ROOT = ROOT.parent
for p in [GUI_ROOT, ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eeg_io import load_training_channels  # noqa: E402
from seizure_runtime.config import benchmark_schemes_from_yaml, runtime_config_from_profile, runtime_config_to_record  # noqa: E402
from seizure_runtime.preprocessing import build_model_input_from_training_channels  # noqa: E402
from seizure_runtime.runtime import SeizureRuntimeProcessor  # noqa: E402


def read_npz_fs(path: Path, default: float = 500.0) -> float:
    with np.load(path) as z:
        if "fs" in z:
            return float(np.asarray(z["fs"]).reshape(-1)[0])
    return float(default)


def read_h5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        values = np.asarray(h5["eeg_channels"], dtype=np.float32)
    finite = np.isfinite(times) & np.all(np.isfinite(values), axis=1)
    times = times[finite]
    values = values[finite]
    if len(times) < 2:
        raise ValueError(f"not enough H5 samples: {path}")
    order = np.argsort(times, kind="stable")
    times = times[order]
    values = values[order]
    unique_times, unique_idx = np.unique(times, return_index=True)
    values = values[unique_idx]
    times = unique_times - float(unique_times[0])
    return times, values


def discover_qc_npz(qc_root: Path) -> list[Path]:
    discovered = sorted(
        path for path in qc_root.glob("mouse*/*.npz")
        if not path.stem.endswith("_init")
    )
    if not discovered:
        discovered = sorted(
            path for path in qc_root.glob("mouse*/data_npz/*.npz")
            if not path.stem.endswith("_init")
        )
    return discovered


def raw_h5_for_npz(npz_path: Path, qc_root: Path, raw_root: Path) -> Path:
    mouse = npz_path.parent.name if npz_path.parent.name.startswith("mouse") else npz_path.parents[1].name
    canonical = raw_root / mouse / f"{npz_path.stem}.h5"
    legacy = raw_root / mouse / "data" / f"{npz_path.stem}.h5"
    return canonical if canonical.exists() else legacy


def choose_end_times(duration: float, context_seconds: float, step_seconds: float, max_steps: int) -> np.ndarray:
    start = max(float(context_seconds), 30.0)
    if duration <= start:
        return np.empty((0,), dtype=float)
    end_times = np.arange(start, duration, float(step_seconds), dtype=float)
    if max_steps > 0 and len(end_times) > max_steps:
        idx = np.linspace(0, len(end_times) - 1, max_steps).round().astype(int)
        end_times = end_times[np.unique(idx)]
    return end_times


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update({
            "n_points": int(len(g)),
            "n_recordings": int(g["recording_id"].nunique()) if "recording_id" in g else None,
            "mean_total_ms": float(g["t_total_ms"].mean()),
            "median_total_ms": float(g["t_total_ms"].median()),
            "p95_total_ms": float(g["t_total_ms"].quantile(0.95)),
            "max_total_ms": float(g["t_total_ms"].max()),
            "mean_regularize_ms": float(g["t_regularize_ms"].mean()),
            "mean_filter_ms": float(g["t_filter_ms"].mean()),
            "mean_model_ms": float(g["t_model_infer_ms"].mean()),
            "mean_input_mae": float(g["input_mae"].mean()),
            "p95_input_abs": float(g["input_p95_abs"].mean()),
            "mean_prob_abs_diff": float(g["prob_abs_diff"].mean()),
            "median_prob_abs_diff": float(g["prob_abs_diff"].median()),
            "p95_prob_abs_diff": float(g["prob_abs_diff"].quantile(0.95)),
            "max_prob_abs_diff": float(g["prob_abs_diff"].max()),
            "prob_corr_vs_npz": safe_corr(g["ref_probability"].to_numpy(), g["runtime_probability"].to_numpy()),
            "decision_agreement": float(g["decision_agreement"].mean()),
            "runtime_positive_rate": float(g["runtime_decision"].mean()),
            "ref_positive_rate": float(g["ref_decision"].mean()),
            "bad_quality_rate": float((g["quality_state"] == "bad").mean()),
            "warn_quality_rate": float((g["quality_state"] == "warn").mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def write_markdown_report(out: Path, args, point_df: pd.DataFrame, scheme_df: pd.DataFrame, rec_df: pd.DataFrame, errors: list[dict]) -> None:
    lines = [
        "# Seizure Runtime Filter Benchmark",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Setup",
        "",
        f"- QC root: `{Path(args.qc_root).resolve()}`",
        f"- Raw root: `{Path(args.raw_root).resolve()}`",
        f"- Runtime YAML: `{Path(args.runtime_config).resolve()}`",
        f"- Step seconds: `{args.step_seconds}`",
        f"- Max steps per recording per scheme: `{args.max_steps_per_recording}` (`0` means dense/all)",
        "- Reference probability: QC NPZ offline preprocessed signal, then the same model windowing/normalization path.",
        "- Stateful replay does not retain full runtime input tensors; `input_mae` columns are `NaN` in this benchmark mode.",
        "",
        "## Scheme Summary",
        "",
    ]
    if len(scheme_df):
        display_cols = [
            "scheme_name", "model_profile", "regularization_mode", "filter_mode", "notch_mode", "filter_context_seconds", "n_points", "n_recordings",
            "mean_total_ms", "p95_total_ms", "mean_filter_ms", "mean_input_mae",
            "mean_prob_abs_diff", "p95_prob_abs_diff", "decision_agreement",
            "runtime_positive_rate", "ref_positive_rate",
        ]
        lines.append(scheme_df[display_cols].to_markdown(index=False, floatfmt=".6g"))
    else:
        lines.append("No valid benchmark rows.")
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `mean_total_ms`/`p95_total_ms`: one pseudo-online inference step cost.",
        "- `mean_input_mae`: only populated by the legacy stateless benchmark path; stateful replay reports `NaN`.",
        "- `mean_prob_abs_diff`: absolute probability difference versus QC NPZ reference.",
        "- `decision_agreement`: binary decision agreement versus QC NPZ reference at threshold 0.5.",
        "- `causal_iir` is not numerically equivalent to offline zero-phase preprocessing. It is included as a speed candidate.",
        "",
        "## Recording-Level Summary",
        "",
    ])
    if len(rec_df):
        display_cols = [
            "recording_id", "scheme_name", "model_profile", "regularization_mode", "filter_mode", "notch_mode", "filter_context_seconds", "n_points",
            "mean_total_ms", "mean_prob_abs_diff", "decision_agreement",
            "runtime_positive_rate", "ref_positive_rate",
        ]
        lines.append(rec_df[display_cols].to_markdown(index=False, floatfmt=".6g"))
    else:
        lines.append("No valid recording rows.")
    if errors:
        lines.extend(["", "## Errors", ""])
        lines.append(pd.DataFrame(errors).to_markdown(index=False))
    (out / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark GUI seizure runtime filter modes against QC NPZ reference.")
    ap.add_argument("--qc-root", required=True, help="Root containing the NPZ recordings to replay.")
    ap.add_argument("--raw-root", required=True, help="Root containing matching mouse*/<recording>.h5 files; legacy mouse*/data/ is also accepted.")
    ap.add_argument("--output", default="results/replay/filter_benchmark")
    ap.add_argument("--runtime-config", required=True, help="YAML file defining model, preprocessing, filter profiles, and benchmark schemes.")
    ap.add_argument("--step-seconds", type=float, default=30.0)
    ap.add_argument("--max-steps-per-recording", type=int, default=40, help="0 means use all sampled steps.")
    args = ap.parse_args()

    def resolve_from_gui(value: str) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (GUI_ROOT / path).resolve()

    qc_root = resolve_from_gui(args.qc_root)
    raw_root = resolve_from_gui(args.raw_root)
    out = resolve_from_gui(args.output)
    runtime_config_path = resolve_from_gui(args.runtime_config)
    out.mkdir(parents=True, exist_ok=True)

    npz_files = discover_qc_npz(qc_root)
    rows: list[dict] = []
    errors: list[dict] = []
    runtime_config_records: list[dict] = []

    schemes = benchmark_schemes_from_yaml(runtime_config_path)
    # One runner per YAML scheme keeps timing realistic after model warm-up.
    for scheme in schemes:
        scheme_name = str(scheme["name"])
        cfg = runtime_config_from_profile(
            str(scheme["profile"]),
            runtime_config_path=runtime_config_path,
            regularization_mode=str(scheme["regularization_mode"]),
            filter_mode=str(scheme["filter_mode"]),
            notch_mode=str(scheme["notch_mode"]),
            filter_context_seconds=float(scheme["filter_context_seconds"]),
            source_fs=float(scheme["source_fs"]),
            threshold_on=float(scheme["threshold_on"]),
            threshold_off=float(scheme["threshold_off"]),
            warmup_on_start=True,
        )
        runtime_config_records.append({"scheme_name": scheme_name, "runtime_config": runtime_config_to_record(cfg)})
        threshold = float(cfg.threshold_on)
        print(f"[Benchmark] scheme={scheme_name} profile={cfg.model_mode} regularization={cfg.regularization_mode} filter={cfg.filter_mode}/{cfg.notch_mode} context={cfg.filter_context_seconds}s files={len(npz_files)}")
        for npz_path in npz_files:
            recording_id = npz_path.stem
            mouse = npz_path.parents[1].name
            h5_path = raw_h5_for_npz(npz_path, qc_root, raw_root)
            if not h5_path.exists():
                errors.append({"recording_id": recording_id, "scheme": scheme_name, "error": f"missing h5 {h5_path}"})
                continue
            try:
                training = load_training_channels(npz_path)
                npz_fs = read_npz_fs(npz_path)
                raw_times, raw_values = read_h5(h5_path)
                duration = min(len(training) / npz_fs, float(raw_times[-1] - raw_times[0]))
                end_times = choose_end_times(duration, float(cfg.filter_context_seconds), float(args.step_seconds), int(args.max_steps_per_recording))
                processor = SeizureRuntimeProcessor(cfg)
                selected_idx = 0
                recorded = 0
                current = 0.0
                max_end = float(end_times[-1]) if len(end_times) else 0.0
                while current <= max_end + cfg.inference_period_seconds and current < duration:
                    next_t = min(current + cfg.inference_period_seconds, duration)
                    mask = (raw_times >= current) & (raw_times < next_t)
                    if mask.any():
                        processor.push_chunk(raw_values[mask].T, raw_times[mask])
                    result = processor.infer_latest() if processor.should_infer() else None
                    current = next_t
                    if result is None or selected_idx >= len(end_times):
                        continue
                    if result.device_time + 0.5 < float(end_times[selected_idx]):
                        continue
                    while selected_idx + 1 < len(end_times) and result.device_time >= float(end_times[selected_idx + 1]) - 0.5:
                        selected_idx += 1
                    end_time = float(result.device_time)
                    start_idx = int(round((end_time - cfg.model_context_seconds) * npz_fs))
                    stop_idx = int(round(end_time * npz_fs))
                    if start_idx < 0 or stop_idx > len(training):
                        continue
                    segment = training[start_idx:stop_idx]
                    ref_windows, _ = build_model_input_from_training_channels(segment, npz_fs, cfg)
                    ref_prob, _, _ = processor.model_runner.predict_last_window(ref_windows)
                    runtime_prob = float(result.probability)
                    ref_decision = int(ref_prob >= threshold)
                    runtime_decision = int(runtime_prob >= threshold)
                    rows.append({
                        "mouse": mouse,
                        "recording_id": recording_id,
                        "npz_path": str(npz_path),
                        "h5_path": str(h5_path),
                        "scheme_name": scheme_name,
                        "model_profile": cfg.model_mode,
                        "regularization_mode": cfg.regularization_mode,
                        "filter_mode": cfg.filter_mode,
                        "notch_mode": cfg.notch_mode,
                        "filter_context_seconds": float(cfg.filter_context_seconds),
                        "source_fs": float(cfg.source_fs),
                        "threshold_on": float(cfg.threshold_on),
                        "threshold_off": float(cfg.threshold_off),
                        "end_time_s": float(end_time),
                        "ref_probability": float(ref_prob),
                        "runtime_probability": float(runtime_prob),
                        "prob_abs_diff": float(abs(runtime_prob - ref_prob)),
                        "ref_decision": ref_decision,
                        "runtime_decision": runtime_decision,
                        "decision_agreement": int(ref_decision == runtime_decision),
                        "input_mae": float("nan"),
                        "input_p95_abs": float("nan"),
                        "input_max_abs": float("nan"),
                        "quality_state": result.quality.quality_state,
                        "bad_channels": json.dumps(result.quality.bad_channels),
                        "recent_1s_quality_state": result.quality.qc_features.get("recent_1s_quality_state"),
                        "recent_1s_bad_channels": json.dumps(result.quality.qc_features.get("recent_1s_bad_channels", [])),
                        **result.timings_ms,
                    })
                    recorded += 1
                    selected_idx += 1
                    if int(args.max_steps_per_recording) > 0 and recorded >= int(args.max_steps_per_recording):
                        break
                print(f"[Benchmark] {recording_id}: {recorded}/{len(end_times)} sampled points")
            except Exception as exc:
                errors.append({"recording_id": recording_id, "scheme": scheme_name, "error": repr(exc)})
                print(f"[Benchmark] ERROR {recording_id}: {exc}")

    point_df = pd.DataFrame(rows)
    point_df.to_csv(out / "point_metrics.csv", index=False)
    if len(point_df):
        scheme_df = summarize(point_df, ["scheme_name", "model_profile", "regularization_mode", "filter_mode", "notch_mode", "filter_context_seconds"]).sort_values(["scheme_name"])
        rec_df = summarize(point_df, ["recording_id", "scheme_name", "model_profile", "regularization_mode", "filter_mode", "notch_mode", "filter_context_seconds"]).sort_values(["recording_id", "scheme_name"])
    else:
        scheme_df = pd.DataFrame()
        rec_df = pd.DataFrame()
    scheme_df.to_csv(out / "summary_by_scheme.csv", index=False)
    rec_df.to_csv(out / "summary_by_recording_scheme.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(out / "errors.csv", index=False)
    metadata = {
        "qc_root": str(qc_root),
        "raw_root": str(raw_root),
        "output": str(out),
        "runtime_config_path": str(runtime_config_path),
        "benchmark_schemes": schemes,
        "runtime_configs": runtime_config_records,
        "n_npz_files": len(npz_files),
        "n_rows": len(point_df),
        "n_errors": len(errors),
        "args": vars(args),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_markdown_report(out, args, point_df, scheme_df, rec_df, errors)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
