#!/usr/bin/env python3
# Usage:
#   python tools/replay_h5_seizure_runtime.py --runtime-config seizure_model/runtime_profiles.yml --input <released-seizure.h5> --output results/replay/h5_session --max-steps 20 --debug

from __future__ import annotations

import argparse
import json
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

from seizure_runtime.config import runtime_config_from_profile, runtime_config_to_record, write_runtime_record  # noqa: E402
from seizure_runtime.runtime import SeizureRuntimeProcessor  # noqa: E402


def read_h5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        values = np.asarray(h5["eeg_channels"], dtype=np.float32)
    return times, values


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay raw GUI H5 through seizure runtime preprocessing and core model.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--runtime-config", required=True, help="YAML file defining model, preprocessing, and filter profiles.")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--model-profile", default=None, help="Profile id in --runtime-config. If omitted, YAML default_profile is used.")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    input_path = Path(args.input).resolve()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime_config_path = Path(args.runtime_config)
    runtime_config_path = runtime_config_path if runtime_config_path.is_absolute() else (GUI_ROOT / runtime_config_path)
    cfg = runtime_config_from_profile(
        args.model_profile,
        runtime_config_path=runtime_config_path,
    )
    write_runtime_record(out / "runtime_config.json", cfg, runtime_config_path, extra={"input": str(input_path)})
    processor = SeizureRuntimeProcessor(cfg)
    times, values = read_h5(input_path)
    rows = []
    if len(times) == 0:
        raise ValueError("empty H5 EEG")
    start_t = float(times[0])
    end_t = float(times[-1])
    step_idx = 0
    current = start_t
    while current < end_t:
        next_t = current + 1.0
        mask = (times >= current) & (times < next_t)
        step_t0 = None
        if mask.any():
            step_t0 = time.perf_counter()
            processor.push_chunk(values[mask].T, times[mask])
        result = processor.infer_latest(debug_dir=out if args.debug else None) if processor.should_infer() else None
        if result is not None:
            if step_t0 is not None:
                result.timings_ms["t_end_to_end_software_ms"] = (time.perf_counter() - step_t0) * 1000.0
            row = {
                "system_time": result.system_time,
                "device_time": result.device_time,
                "buffer_start_s": result.buffer_start_s,
                "buffer_end_s": result.buffer_end_s,
                "window_start_s": result.window_start_s,
                "window_end_s": result.window_end_s,
                "model_profile": cfg.model_mode,
                "threshold_on": result.threshold_on,
                "threshold_off": result.threshold_off,
                "probability": result.probability,
                "decision": result.decision,
                "quality_state": result.quality.quality_state,
                "bad_channels": json.dumps(result.quality.bad_channels),
                "window_probabilities": json.dumps(result.window_probabilities),
                "qc_features": json.dumps(result.quality.qc_features),
                **result.timings_ms,
            }
            rows.append(row)
            step_idx += 1
            if args.max_steps and step_idx >= args.max_steps:
                break
        current = next_t
    df = pd.DataFrame(rows)
    df.to_csv(out / "prediction.csv", index=False)
    summary = {
        "input": str(input_path),
        "runtime_config_path": str(runtime_config_path.resolve()),
        "runtime_config": runtime_config_to_record(cfg),
        "model_profile": cfg.model_mode,
        "model_dir": str(cfg.model_dir),
        "filter_mode": cfg.filter_mode,
        "notch_mode": cfg.notch_mode,
        "source_fs": cfg.source_fs,
        "filter_context_seconds": cfg.filter_context_seconds,
        "n_steps": len(df),
        "mean_probability": float(df["probability"].mean()) if len(df) else None,
        "threshold_on": cfg.threshold_on,
        "threshold_off": cfg.threshold_off,
        "positive_rate": float((df["probability"] >= cfg.threshold_on).mean()) if len(df) else None,
        "mean_total_ms": float(df["t_total_ms"].mean()) if len(df) else None,
        "max_total_ms": float(df["t_total_ms"].max()) if len(df) else None,
        "mean_model_inference_latency_ms": float(df["t_model_inference_latency_ms"].mean()) if len(df) else None,
        "max_model_inference_latency_ms": float(df["t_model_inference_latency_ms"].max()) if len(df) else None,
        "mean_end_to_end_software_latency_ms": float(df["t_end_to_end_software_ms"].mean()) if len(df) and "t_end_to_end_software_ms" in df else None,
        "max_end_to_end_software_latency_ms": float(df["t_end_to_end_software_ms"].max()) if len(df) and "t_end_to_end_software_ms" in df else None,
        "mean_regularize_ms": float(df["t_regularize_ms"].mean()) if len(df) else None,
        "mean_filter_ms": float(df["t_filter_ms"].mean()) if len(df) else None,
        "mean_model_ms": float(df["t_model_infer_ms"].mean()) if len(df) else None,
        "quality_counts": df["quality_state"].value_counts().to_dict() if len(df) else {},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
