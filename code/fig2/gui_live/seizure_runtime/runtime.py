from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np

from .config import SeizureRuntimeConfig, write_runtime_record
from .model_loader import SeizureModelRunner
from .preprocessing import IncrementalRegularizer, build_model_input_from_raw, build_model_input_from_regularized, build_model_input_per_window
from .prediction_writer import PredictionCsvWriter
from .result_types import QualityResult, SeizureResult
from .ring_buffer import TimeAwareRingBuffer


class SeizureRuntimeProcessor:
    def __init__(self, cfg: SeizureRuntimeConfig) -> None:
        self.cfg = cfg
        aligned = str(cfg.regularization_mode).lower() == "training_per_window"
        raw_context = cfg.filter_context_seconds + cfg.model_context_seconds - cfg.window_seconds if aligned else max(cfg.filter_context_seconds, cfg.model_context_seconds)
        self.buffer = TimeAwareRingBuffer(max_seconds=raw_context + 5.0, duplicate_policy="first" if aligned else "last")
        self.recording_origin: float | None = None
        self.model_runner = SeizureModelRunner(cfg)
        self.regularizer = (
            IncrementalRegularizer(cfg.source_fs, cfg.filter_context_seconds)
            if str(cfg.regularization_mode).lower() == "incremental_ring"
            else None
        )
        self.last_infer_time: float | None = None
        self.current_state = "negative"
        self.debug_count = 0
        print(f"[SeizureRuntime] model_dir={cfg.model_dir}")
        print(f"[SeizureRuntime] channel_mapping={self.model_runner.channel_mapping}")
        print(f"[SeizureRuntime] device={self.model_runner.device}")
        print(f"[SeizureRuntime] regularization_mode={cfg.regularization_mode}")
        print(f"[SeizureRuntime] filter_mode={cfg.filter_mode}")
        print(f"[SeizureRuntime] notch_mode={cfg.notch_mode}")
        print(f"[SeizureRuntime] warmup_ms={self.model_runner.warmup_ms:.3f}")

    def push_chunk(self, chunk: np.ndarray, times: np.ndarray) -> None:
        self.buffer.append(chunk, times)
        if self.recording_origin is None and len(self.buffer.times):
            self.recording_origin = float(self.buffer.times[0])

    def ready(self) -> bool:
        return self.buffer.has_context(self.cfg.filter_context_seconds)

    def context_progress(self) -> tuple[float, float, float | None]:
        required = float(self.cfg.filter_context_seconds)
        if len(self.buffer.times) < 2:
            latest = self.buffer.latest_time()
            return 0.0, required, latest
        collected = max(0.0, float(self.buffer.times[-1] - self.buffer.times[0]))
        return min(collected, required), required, float(self.buffer.times[-1])

    def warmup_result(self) -> SeizureResult | None:
        collected, required, latest = self.context_progress()
        if latest is None:
            return None
        progress = 0.0 if required <= 0 else max(0.0, min(1.0, collected / required))
        remaining = max(0.0, required - collected)
        quality = QualityResult(
            "warming",
            [],
            {
                "recent_1s_quality_state": "warming",
                "recent_1s_bad_channels": [],
                "warmup_collected_s": collected,
                "warmup_required_s": required,
                "warmup_remaining_s": remaining,
                "warmup_progress": progress,
            },
        )
        return SeizureResult(
            system_time=time.time(),
            device_time=latest,
            buffer_start_s=float(self.buffer.times[0]) if len(self.buffer.times) else latest,
            buffer_end_s=latest,
            window_start_s=latest,
            window_end_s=latest,
            buffer_ready=False,
            model_mode=self.cfg.model_mode,
            probability=None,
            window_probabilities=[],
            decision="warming",
            quality=quality,
            timings_ms={
                "warmup_ms": self.model_runner.warmup_ms,
                "warmup_collected_s": collected,
                "warmup_required_s": required,
                "warmup_remaining_s": remaining,
                "warmup_progress": progress,
            },
            threshold_on=self.cfg.threshold_on,
            threshold_off=self.cfg.threshold_off,
        )

    def should_infer(self) -> bool:
        latest = self.buffer.latest_time()
        if latest is None or not self.ready():
            return False
        if self.last_infer_time is None:
            return True
        return latest - self.last_infer_time >= self.cfg.inference_period_seconds

    def infer_latest(self, debug_dir: str | Path | None = None) -> SeizureResult | None:
        latest = self.buffer.latest_time()
        if latest is None or not self.ready():
            return None
        end_time = latest
        t_context0 = time.perf_counter()
        mode = str(self.cfg.regularization_mode).lower()
        if mode == "training_per_window":
            raw_context = self.cfg.filter_context_seconds + self.cfg.model_context_seconds - self.cfg.window_seconds
            # Keep a predecessor before the earliest interpolation-grid point.
            raw_times, raw_values = self.buffer.get_context(end_time, self.buffer.max_seconds)
            t0 = time.perf_counter()
            windows, quality, timings, debug = build_model_input_per_window(
                raw_times, raw_values, self.cfg, end_time, self.recording_origin,
            )
        elif mode == "incremental_ring":
            t0 = time.perf_counter()
            filter_start = float(end_time) - float(self.cfg.filter_context_seconds)
            if self.regularizer is None:
                raise RuntimeError("incremental regularization cache is not initialized")
            reg_t0 = time.perf_counter()
            grid, regularized, cache_info = self.regularizer.regularize(self.buffer.times, self.buffer.values, filter_start, float(end_time))
            reg_t1 = time.perf_counter()
            windows, quality, timings, debug = build_model_input_from_regularized(
                grid,
                regularized,
                self.cfg,
                end_time=end_time,
                regularize_ms=(reg_t1 - reg_t0) * 1000.0,
                regularization_mode=mode,
                cache_info=cache_info,
            )
        elif mode == "full_context":
            raw_times, raw_values = self.buffer.get_context(end_time, self.cfg.filter_context_seconds)
            t0 = time.perf_counter()
            windows, quality, timings, debug = build_model_input_from_raw(raw_times, raw_values, self.cfg, end_time=end_time)
        else:
            raise ValueError(f"unsupported regularization_mode: {self.cfg.regularization_mode}")
        probability, model_timing, probs = self.model_runner.predict_last_window(windows)
        t1 = time.perf_counter()
        timings["t_buffer_context_ms"] = (t0 - t_context0) * 1000.0
        timings.update(model_timing)
        timings["warmup_ms"] = self.model_runner.warmup_ms
        timings["t_total_ms"] = (t1 - t0) * 1000.0
        if quality.quality_state == "bad":
            decision = "unreliable"
        elif self.current_state == "positive":
            self.current_state = "positive" if probability >= self.cfg.threshold_off else "negative"
            decision = self.current_state
        else:
            self.current_state = "positive" if probability >= self.cfg.threshold_on else "negative"
            decision = self.current_state
        result = SeizureResult(
            system_time=time.time(),
            device_time=end_time,
            buffer_start_s=end_time - self.cfg.model_context_seconds,
            buffer_end_s=end_time,
            window_start_s=end_time - self.cfg.window_seconds,
            window_end_s=end_time,
            buffer_ready=True,
            model_mode=self.cfg.model_mode,
            probability=probability,
            window_probabilities=probs,
            decision=decision,
            quality=quality,
            timings_ms=timings,
            threshold_on=self.cfg.threshold_on,
            threshold_off=self.cfg.threshold_off,
        )
        self.last_infer_time = end_time
        if debug_dir and self.cfg.write_debug_npz and self.debug_count < self.cfg.debug_max_steps:
            out = Path(debug_dir)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"runtime_debug_step_{self.debug_count:04d}.npz", probabilities=np.asarray(probs), **debug)
            self.debug_count += 1
        return result


class SeizureInferenceWorker(threading.Thread):
    def __init__(self, input_queue: queue.Queue, cfg: SeizureRuntimeConfig, output_csv: str | Path | None = None, result_cb=None, debug_dir: str | Path | None = None) -> None:
        super().__init__(daemon=True)
        self.input_queue = input_queue
        self.cfg = cfg
        self.result_cb = result_cb
        self.debug_dir = debug_dir
        self.running = True
        self.processor = SeizureRuntimeProcessor(cfg)
        self.writer = PredictionCsvWriter(output_csv) if output_csv else None
        if output_csv:
            write_runtime_record(Path(output_csv).with_suffix(".runtime_config.json"), cfg)
        self._last_warmup_emit = 0.0

    def stop(self) -> None:
        self.running = False

    def run(self) -> None:
        while self.running:
            try:
                item = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                worker_item_start = time.perf_counter()
                if isinstance(item, dict):
                    chunk = item["chunk"]
                    times = item["times"]
                    worker_item_start = float(item.get("received_perf_counter", worker_item_start))
                else:
                    chunk, times = item[0], item[1]
                self.processor.push_chunk(chunk, times)
                if not self.processor.ready():
                    now = time.perf_counter()
                    if self.result_cb and now - self._last_warmup_emit >= 0.5:
                        warmup = self.processor.warmup_result()
                        if warmup is not None:
                            self.result_cb(warmup)
                            self._last_warmup_emit = now
                    continue
                if self.processor.should_infer():
                    result = self.processor.infer_latest(debug_dir=self.debug_dir)
                    if result is not None:
                        result.timings_ms["t_end_to_end_software_ms"] = (time.perf_counter() - worker_item_start) * 1000.0
                        if self.writer:
                            self.writer.write(result)
                        if self.result_cb:
                            self.result_cb(result)
            except Exception as exc:
                print(f"[SeizureRuntime] worker error: {exc}")
        if self.writer:
            self.writer.close()
