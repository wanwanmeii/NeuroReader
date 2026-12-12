"""Recompute the updated GUI at frozen replay timestamps without opening a GUI.

Example from the repository root:
python code/fig2/test/recompute_gui_on_saved_updates.py --reference-csv
result/fig2/gui_training_alignment/predictions_gui_before.csv --output
result/fig2/gui_training_alignment/recomputed --device cuda
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "gui_replay"))
from seizure_runtime.config import runtime_config_from_profile, runtime_config_to_record
from seizure_runtime.runtime import SeizureRuntimeProcessor
from utils.online_event_eval import evaluate_online_events


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # The accepted deployment remains fast; this entry reproduces the audit arm.
    cfg = replace(runtime_config_from_profile(device=args.device, warmup_on_start=False),
                  regularization_mode="training_per_window")
    if cfg.regularization_mode != "training_per_window":
        raise ValueError("Saved-clock recomputation requires the stateless training_per_window profile")
    source = resolve(args.reference_csv)
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(source)
    manifest = pd.read_csv(ROOT / "data/fig2/derived_datasets/source/core_hard_future_source/manifest_test.csv")
    rows = []
    input_hashes = {}
    for recording, group in reference.groupby("recording", sort=True):
        meta = manifest.loc[manifest.recording.eq(recording)].iloc[0]
        path = ROOT / meta.source_h5
        input_hashes[str(meta.source_h5)] = sha(path)
        with h5py.File(path, "r") as h5:
            t = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
            x = np.asarray(h5["eeg_channels"], dtype=np.float32)
        valid = np.isfinite(t) & np.all(np.isfinite(x), axis=1)
        t, x = t[valid], x[valid]
        order = np.argsort(t, kind="stable")
        t, x = t[order], x[order]
        origin = float(t[0])
        processor = SeizureRuntimeProcessor(cfg)
        cursor = max(0, int(np.searchsorted(t, group.device_time_s.min() - processor.buffer.max_seconds)) - 1)
        for row in group.sort_values("device_time_s").to_dict("records"):
            right = int(np.searchsorted(t, float(row["device_time_s"]) + 1e-10, side="right"))
            processor.push_chunk(x[cursor:right].T, t[cursor:right])
            processor.recording_origin = origin
            cursor = right
            result = processor.infer_latest()
            if result is None or abs(result.device_time - float(row["device_time_s"])) > 1e-8:
                raise ValueError(f"Replay clock mismatch: {recording}")
            row.update(probability_before=row["probability"], probability=result.probability,
                       decision_before=row["decision"], decision=result.decision,
                       quality_state=result.quality.quality_state,
                       protocol="training_matched_gui_same_update_clock")
            rows.append(row)
        print(recording, len(group), flush=True)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / "predictions.csv", index=False)
    metrics = []
    for scope in ("continuous_test", "manifest_windows"):
        for protocol, frame in (("before_gui", reference.copy()), ("after_gui", predictions.copy())):
            if scope == "manifest_windows":
                frame = frame.loc[frame.in_manifest_windows].copy()
                frame["source_npy"] = frame.source_manifest_windows
            result = evaluate_online_events(frame, cfg.threshold_on, out / scope / protocol)
            metrics.append({"scope": scope, "protocol": protocol, **result})
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    provenance = {"reference_csv_sha256": sha(source), "input_h5_sha256": input_hashes,
                  "checkpoint_sha256": sha(Path(cfg.model_dir) / "best.pt"),
                  "runtime": runtime_config_to_record(cfg),
                  "scope": "Same observed GUI update timestamps and labels; no model training or threshold selection."}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
