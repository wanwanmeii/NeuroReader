"""Measure deployed fixed-weight forward and software-response latency.

Timing starts after a complete 1 s input chunk is in memory and ends after
SeizureRuntimeProcessor returns its result. Acquisition/BLE/I/O/queues/painting
are excluded. CUDA calls are synchronized. All individual timings are retained.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch

GUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GUI))
from seizure_runtime.config import runtime_config_from_profile, runtime_config_to_record
from seizure_runtime.runtime import SeizureRuntimeProcessor


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def gpu_status():
    try:
        return subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,uuid,driver_version,utilization.gpu,memory.used,temperature.gpu,clocks.current.sm",
            "--format=csv,noheader"], text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def resource_limits():
    values = {}
    for name in ("cpu.max", "memory.max", "cpu.stat", "memory.peak"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            values[name] = path.read_text().strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        values["host_cpu_model"] = next((line.split(":", 1)[1].strip()
            for line in cpuinfo.read_text().splitlines() if line.startswith("model name")), "unknown")
    return values


def describe(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "p99": float(np.quantile(values, .99)), "max": float(values.max())}


def read_h5(path):
    with h5py.File(path, "r") as h5:
        t = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        x = np.asarray(h5["eeg_channels"], dtype=np.float32)
    finite = np.isfinite(t) & np.all(np.isfinite(x), axis=1)
    t, x = t[finite], x[finite]
    order = np.argsort(t, kind="stable")
    return t[order], x[order]


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def measure_recording(path, cfg, updates, run, protocol):
    times, values = read_h5(path)
    origin = float(times[0])
    duration = float(times[-1] - origin)
    first = max(32, int(duration / 2) - updates // 2)
    ends = np.arange(first, min(first + updates - 1, int(np.floor(duration))) + .1, 1.0)
    if len(ends) == 0:
        return [], {"file": path.name, "skipped": "less than 32 s usable duration"}
    processor = SeizureRuntimeProcessor(cfg)
    prefill_end = origin + ends[0] - 1.0
    cursor = int(np.searchsorted(times, prefill_end, side="left"))
    processor.push_chunk(values[:cursor].T, times[:cursor])
    processor.recording_origin = origin
    processor.infer_latest()  # First preprocessing/model call is not timed.
    rows = []
    for index, relative_end in enumerate(ends):
        end = origin + relative_end
        right = int(np.searchsorted(times, end, side="left"))
        chunk, chunk_times = values[cursor:right].T.copy(), times[cursor:right].copy()
        cursor = right
        if len(chunk_times) == 0:
            continue
        synchronize(cfg.device)
        start = time.perf_counter()
        processor.push_chunk(chunk, chunk_times)
        result = processor.infer_latest()
        synchronize(cfg.device)
        elapsed = (time.perf_counter() - start) * 1000.0
        if result is None:
            continue
        rows.append({
            "run": run, "protocol": protocol, "mouse": path.parent.name,
            "file": path.name, "update_index": index,
            "device_time": result.device_time, "probability": result.probability,
            "decision": result.decision, "quality_state": result.quality.quality_state,
            "input_chunk_samples": len(chunk_times),
            "t_end_to_end_software_ms": elapsed, **result.timings_ms,
        })
    return rows, {"file": path.name, "n_calls": len(rows), "first_end_relative_s": float(ends[0]),
                  "last_end_relative_s": float(ends[-1]), "duration_s": duration,
                  "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--updates-per-recording", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compare-legacy", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = args.raw_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob("mouse*/*.h5"))
    if not files:
        raise ValueError(f"No H5 input files in {root}")
    # This audit explicitly selects the aligned branch, not the GUI default.
    cfg = replace(runtime_config_from_profile(device=args.device),
                  regularization_mode="training_per_window")
    assert cfg.regularization_mode == "training_per_window"
    protocols = {"training_matched": cfg}
    if args.compare_legacy:
        protocols["legacy_shared_context"] = replace(cfg, regularization_mode="incremental_ring")
    provenance = {
        "hostname": platform.node(), "platform": platform.platform(), "python": sys.version,
        "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "gpu_status_before": gpu_status(), "torch_threads": torch.get_num_threads(),
        "resource_limits_before": resource_limits(),
        "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "weight_sha256": digest(Path(cfg.model_dir) / "best.pt"),
        "runtime_sha256": digest(GUI / "seizure_runtime/runtime.py"),
        "preprocessing_sha256": digest(GUI / "seizure_runtime/preprocessing.py"),
        "benchmark_sha256": digest(Path(__file__)),
        "runs": args.runs, "updates_per_recording": args.updates_per_recording,
        "protocols": {key: runtime_config_to_record(value) for key, value in protocols.items()},
        "timing_scope": "In-memory complete 1 s chunk through result return; push/buffer, preprocessing, model and result construction included.",
        "excluded": "Acquisition wait, BLE, disk I/O, queue wait and GUI repaint.",
        "forward_scope": "Host perf_counter around model.forward with CUDA synchronization, in situ during the same software calls.",
        "statistics": "Primary mean and sample SD are pooled individual calls. Between-run SD of run means is reported separately.",
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    rows, records = [], []
    for run in range(1, args.runs + 1):
        order = list(protocols)
        if run % 2 == 0:
            order.reverse()
        for protocol in order:
            for path in files:
                target = out / "calls" / f"run{run}_{protocol}_{path.parent.name}_{path.stem}.csv"
                target.parent.mkdir(exist_ok=True)
                if target.exists():
                    rows.extend(pd.read_csv(target).to_dict("records"))
                    continue
                calls, record = measure_recording(path, protocols[protocol], args.updates_per_recording, run, protocol)
                if calls:
                    pd.DataFrame(calls).to_csv(target, index=False)
                    rows.extend(calls)
                records.append({"run": run, "protocol": protocol, **record})
                print("TIMING", run, protocol, path.name, "calls", len(calls), flush=True)
    points = pd.DataFrame(rows)
    points.to_csv(out / "latency_points.csv", index=False)
    pd.DataFrame(records).to_csv(out / "recording_inventory.csv", index=False)
    metrics = ["t_end_to_end_software_ms", "t_model_forward_ms", "t_model_inference_latency_ms",
               "t_regularize_ms", "t_filter_ms", "t_resample_ms", "t_norm_ms"]
    summary, run_rows = [], []
    for protocol, group in points.groupby("protocol", sort=False):
        for metric in metrics:
            summary.append({"protocol": protocol, "metric": metric, **describe(group[metric])})
        for run, part in group.groupby("run"):
            for metric in metrics:
                run_rows.append({"protocol": protocol, "run": run, "metric": metric, **describe(part[metric])})
    pd.DataFrame(summary).to_csv(out / "latency_summary_pooled.csv", index=False)
    per_run = pd.DataFrame(run_rows)
    per_run.to_csv(out / "latency_summary_by_run.csv", index=False)
    means = []
    for (protocol, metric), part in per_run.groupby(["protocol", "metric"]):
        means.append({"protocol": protocol, "metric": metric, "n_runs": len(part),
                      "mean_of_run_means": float(part["mean"].mean()),
                      "sample_sd_of_run_means": float(part["mean"].std(ddof=1))})
    pd.DataFrame(means).to_csv(out / "latency_summary_run_means.csv", index=False)
    provenance["gpu_status_after"] = gpu_status()
    provenance["resource_limits_after"] = resource_limits()
    provenance["n_calls"] = int(len(points))
    provenance["n_recordings_measured"] = int(points.file.nunique())
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
