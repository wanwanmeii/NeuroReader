#!/usr/bin/env python3
# Usage:
#   python tools/replay_npz_seizure_runtime.py --runtime-config seizure_model/runtime_profiles.yml --input <released-seizure.npz> --output results/replay/npz_recording

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GUI_ROOT = ROOT.parent
for p in [GUI_ROOT, ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eeg_io import load_training_channels  # noqa: E402
from seizure_runtime.config import runtime_config_from_profile, runtime_config_to_record, write_runtime_record  # noqa: E402
from seizure_runtime.model_loader import SeizureModelRunner  # noqa: E402
from seizure_runtime.preprocessing import build_model_input_from_training_channels  # noqa: E402


def read_npz_fs(path: Path, default=500.0) -> float:
    with np.load(path) as z:
        if "fs" in z:
            return float(np.asarray(z["fs"]).reshape(-1)[0])
    return default


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay preprocessed NPZ through GUI seizure runtime model path.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--runtime-config", required=True, help="YAML file defining model, preprocessing, and filter profiles.")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--model-profile", default=None, help="Profile id in --runtime-config. If omitted, YAML default_profile is used.")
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
    runner = SeizureModelRunner(cfg)
    data = load_training_channels(input_path)
    fs = read_npz_fs(input_path)
    duration = len(data) / fs
    rows = []
    n_steps = int(np.floor(duration - cfg.model_context_seconds)) + 1
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
    for i in range(max(0, n_steps)):
        end_s = cfg.model_context_seconds + i
        start = int(round((end_s - cfg.model_context_seconds) * fs))
        stop = int(round(end_s * fs))
        segment = data[start:stop]
        t0 = time.perf_counter()
        windows, timings = build_model_input_from_training_channels(segment, fs, cfg)
        prob, model_timing, probs = runner.predict_last_window(windows)
        t1 = time.perf_counter()
        timings.update(model_timing)
        timings["t_total_ms"] = (t1 - t0) * 1000.0
        timings["t_end_to_end_software_ms"] = timings["t_total_ms"]
        rows.append({
            "device_time": end_s,
            "buffer_start_s": end_s - cfg.model_context_seconds,
            "buffer_end_s": end_s,
            "window_start_s": end_s - cfg.window_seconds,
            "window_end_s": end_s,
            "model_profile": cfg.model_mode,
            "threshold_on": cfg.threshold_on,
            "threshold_off": cfg.threshold_off,
            "probability": prob,
            "decision": "positive" if prob >= cfg.threshold_on else "negative",
            "window_probabilities": json.dumps(probs),
            **timings,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "prediction.csv", index=False)
    summary = {
        "input": str(input_path),
        "runtime_config_path": str(runtime_config_path.resolve()),
        "runtime_config": runtime_config_to_record(cfg),
        "model_profile": cfg.model_mode,
        "model_dir": str(cfg.model_dir),
        "fs": fs,
        "n_steps": len(df),
        "mean_probability": float(df["probability"].mean()) if len(df) else None,
        "threshold_on": cfg.threshold_on,
        "threshold_off": cfg.threshold_off,
        "positive_rate": float((df["probability"] >= cfg.threshold_on).mean()) if len(df) else None,
        "mean_total_ms": float(df["t_total_ms"].mean()) if len(df) else None,
        "max_total_ms": float(df["t_total_ms"].max()) if len(df) else None,
        "mean_model_inference_latency_ms": float(df["t_model_inference_latency_ms"].mean()) if len(df) else None,
        "max_model_inference_latency_ms": float(df["t_model_inference_latency_ms"].max()) if len(df) else None,
        "mean_end_to_end_software_latency_ms": float(df["t_end_to_end_software_ms"].mean()) if len(df) else None,
        "max_end_to_end_software_latency_ms": float(df["t_end_to_end_software_ms"].max()) if len(df) else None,
        "mean_model_ms": float(df["t_model_infer_ms"].mean()) if len(df) else None,
        "warmup_ms": float(runner.warmup_ms),
        "device": str(runner.device),
        "channel_mapping": runner.channel_mapping,
        "input_shape": [1, cfg.n_windows, cfg.target_window_samples, 7],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
