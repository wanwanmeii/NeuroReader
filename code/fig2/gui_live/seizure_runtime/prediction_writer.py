from __future__ import annotations

import csv
import json
from pathlib import Path

from .result_types import SeizureResult


class PredictionCsvWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.fieldnames = [
            "system_time", "device_time", "buffer_start_s", "buffer_end_s", "window_start_s", "window_end_s",
            "buffer_ready", "model_mode", "probability", "decision", "quality_state", "bad_channels",
            "threshold_on", "threshold_off",
            "model_inference_latency_ms", "end_to_end_software_latency_ms", "preprocess_total_ms",
            "regularize_ms", "filter_ms", "resample_ms", "window_ms", "norm_ms",
            "model_tensor_prepare_ms", "model_forward_ms", "model_output_ms",
            "warmup_ms", "filter_mode", "notch_mode", "window_probabilities", "timings_ms", "qc_features",
        ]
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        self.writer.writeheader()

    def write(self, result: SeizureResult) -> None:
        self.writer.writerow({
            "system_time": result.system_time,
            "device_time": result.device_time,
            "buffer_start_s": result.buffer_start_s,
            "buffer_end_s": result.buffer_end_s,
            "window_start_s": result.window_start_s,
            "window_end_s": result.window_end_s,
            "buffer_ready": int(result.buffer_ready),
            "model_mode": result.model_mode,
            "probability": result.probability,
            "decision": result.decision,
            "quality_state": result.quality.quality_state,
            "bad_channels": json.dumps(result.quality.bad_channels),
            "threshold_on": result.threshold_on,
            "threshold_off": result.threshold_off,
            "model_inference_latency_ms": result.timings_ms.get("t_model_inference_latency_ms"),
            "end_to_end_software_latency_ms": result.timings_ms.get("t_end_to_end_software_ms"),
            "preprocess_total_ms": result.timings_ms.get("t_preprocess_total_ms"),
            "regularize_ms": result.timings_ms.get("t_regularize_ms"),
            "filter_ms": result.timings_ms.get("t_filter_ms"),
            "resample_ms": result.timings_ms.get("t_resample_ms"),
            "window_ms": result.timings_ms.get("t_window_ms"),
            "norm_ms": result.timings_ms.get("t_norm_ms"),
            "model_tensor_prepare_ms": result.timings_ms.get("t_model_tensor_prepare_ms"),
            "model_forward_ms": result.timings_ms.get("t_model_forward_ms"),
            "model_output_ms": result.timings_ms.get("t_model_output_ms"),
            "warmup_ms": result.timings_ms.get("warmup_ms"),
            "filter_mode": result.timings_ms.get("filter_mode"),
            "notch_mode": result.timings_ms.get("notch_mode"),
            "window_probabilities": json.dumps(result.window_probabilities),
            "timings_ms": json.dumps(result.timings_ms),
            "qc_features": json.dumps(result.quality.qc_features),
        })
        self.file.flush()

    def close(self) -> None:
        self.file.close()
