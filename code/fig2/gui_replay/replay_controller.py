#!/usr/bin/env python3
# Replay-only controller for neuroReader.
#
# This module is intentionally outside scripts/GUI/mainwindow.py. The delivery
# GUI should stay focused on live BLE acquisition; replay is a separate local
# validation workflow that can be excluded from an open-source GUI package.

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from pathlib import Path

import h5py
import numpy as np
from PyQt5.QtCore import QTimer
from scipy import signal

from config import (
    GUI_REFRESH_MS,
    IMU_POINTS_TO_SHOW,
    IMU_SAMPLE_RATE,
    SAMPLE_RATE,
    SEIZURE_RUNTIME_CONFIG_YAML,
)
from eeg_io import RAW_CHANNEL_NAMES, load_training_channels
from seizure_runtime.config import runtime_config_from_profile
from seizure_runtime.model_loader import SeizureModelRunner
from seizure_runtime.preprocessing import build_model_input_from_training_channels
from seizure_runtime.result_types import QualityResult, SeizureResult
from seizure_runtime.runtime import SeizureInferenceWorker


class ReplayController:
    """Runs H5/NPZ pseudo-online replay against a MainWindow instance."""

    def __init__(self, window):
        self.window = window
        self.running = False
        self.thread = None
        self.mode = "rapid"
        self.replay_seizure_queue = None
        self.replay_seizure_worker = None
        self.h5_display_offset = None
        self.imu_queue = deque(maxlen=max(1, IMU_POINTS_TO_SHOW * 20))
        self.imu_rows_per_tick = max(1, int(round(IMU_SAMPLE_RATE * GUI_REFRESH_MS / 1000.0)))
        self.imu_timer = QTimer(window)
        self.imu_timer.timeout.connect(self._drain_imu_queue)
        self.imu_timer.start(GUI_REFRESH_MS)

    def start_npz(self, path: str | os.PathLike, mode: str = "rapid") -> None:
        if self.running:
            return
        if getattr(self.window, "acquisition_running", False):
            self.window.update_status("Stop live acquisition before replay.", "orange")
            return
        self.mode = self._normalize_mode(mode)
        self.running = True
        self._reset_visual_state()
        self.window.lbl_seizure_status.setText(f"NPZ replay ({self.mode}): {Path(path).name}")
        self.thread = threading.Thread(target=self._run_npz_replay, args=(str(path),), daemon=True)
        self.thread.start()

    def start_h5(self, path: str | os.PathLike, mode: str = "rapid") -> None:
        if self.running:
            return
        if getattr(self.window, "acquisition_running", False):
            self.window.update_status("Stop live acquisition before replay.", "orange")
            return
        self.mode = self._normalize_mode(mode)
        if not self._start_replay_seizure_runtime():
            return
        self.running = True
        self._reset_visual_state()
        self.window.lbl_seizure_status.setText(f"H5 replay ({self.mode}): {Path(path).name}")
        self.thread = threading.Thread(target=self._run_h5_replay, args=(str(path),), daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        self._stop_replay_seizure_runtime()
        self._reset_visual_state()
        if hasattr(self.window, "lbl_seizure_status"):
            self.window.lbl_seizure_status.setText("Replay stopped")

    @staticmethod
    def _normalize_mode(mode: str | None) -> str:
        return str(mode) if mode in {"rapid", "real"} else "rapid"

    def _reset_visual_state(self) -> None:
        self.imu_queue.clear()
        self.h5_display_offset = None
        self.window.data_queue.clear()
        if hasattr(self.window, "plot_buffers"):
            self.window.plot_buffers.fill(0.0)
        if hasattr(self.window, "processor"):
            self.window.processor.reset_states()
        if hasattr(self.window, "_clear_seizure_runtime_display"):
            self.window._clear_seizure_runtime_display()
        if hasattr(self.window, "spectrum_widget") and self.window.spectrum_widget is not None:
            self.window.spectrum_widget.reset()
        self._reset_imu_visual_state()
        self._drain_replay_seizure_queue()

    def _initialize_h5_display_baseline(self, values: np.ndarray, times: np.ndarray) -> None:
        """Center H5 replay visualization without changing model input.

        Raw GUI H5 files store microvolt-scaled ADS1299 channels with large
        channel-wise DC offsets. The live BLE stream can be viewed directly,
        but replaying saved H5 with "No Filters" would otherwise saturate the
        waveform and spectrogram panels. We subtract a display-only baseline
        estimated from the first replay second before pushing data to the GUI.
        The seizure runtime still receives the original raw H5 values and
        performs its own regularize/filter/model preprocessing path.
        """
        x = np.asarray(values, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] < 8 or len(t) != x.shape[0]:
            return
        first_t = float(t[0])
        baseline_mask = (t >= first_t) & (t < first_t + 1.0)
        if not baseline_mask.any():
            baseline_mask = np.arange(len(x)) < min(len(x), int(SAMPLE_RATE))
        baseline = np.nanmedian(x[baseline_mask, :8], axis=0)
        baseline = np.where(np.isfinite(baseline), baseline, 0.0).astype(np.float32)
        self.h5_display_offset = baseline
        if hasattr(self.window, "processor"):
            first_centered = x[0, :8] - baseline
            if np.all(np.isfinite(first_centered)):
                self.window.processor.reset_states(initial=first_centered)

    def _reset_imu_visual_state(self) -> None:
        if hasattr(self.window, "reset_imu_plots"):
            self.window.reset_imu_plots()
        tracker = getattr(self.window, "orientation_tracker", None)
        if tracker is not None:
            tracker.yaw = 0.0
            tracker.roll = 0.0
            tracker.pitch = 0.0
            self.window.last_raw_orientation = (0.0, 0.0, 0.0)
            yaw, roll, pitch = tracker.apply_reference(0.0, 0.0, 0.0)
            self.window._update_orientation_outputs(yaw, roll, pitch, update_buffers=False)

    def _apply_imu_row(self, row: np.ndarray) -> None:
        row = np.asarray(row, dtype=np.float32).reshape(-1)
        if row.size < 11 or not np.all(np.isfinite(row[8:11])):
            return
        raw_yaw, raw_roll, raw_pitch = [float(v) for v in row[8:11]]
        tracker = self.window.orientation_tracker
        tracker.yaw = raw_yaw
        tracker.roll = raw_roll
        tracker.pitch = raw_pitch
        self.window.last_raw_orientation = (raw_yaw, raw_roll, raw_pitch)
        yaw, roll, pitch = tracker.apply_reference(raw_yaw, raw_roll, raw_pitch)
        self.window._update_orientation_outputs(yaw, roll, pitch, update_buffers=True)

    def _drain_imu_queue(self) -> None:
        for _ in range(min(self.imu_rows_per_tick, len(self.imu_queue))):
            self._apply_imu_row(self.imu_queue.popleft())

    def _start_replay_seizure_runtime(self) -> bool:
        self._stop_replay_seizure_runtime()
        try:
            cfg = runtime_config_from_profile(
                self.window.current_seizure_model_profile,
                runtime_config_path=SEIZURE_RUNTIME_CONFIG_YAML,
            )
            replay_dir = Path(__file__).resolve().parent / "runtime_replay" / "gui_replay"
            replay_dir.mkdir(parents=True, exist_ok=True)
            output_csv = replay_dir / time.strftime("h5_replay_%Y%m%d_%H%M%S.csv")
            self.replay_seizure_queue = queue.Queue(maxsize=2000)
            self.replay_seizure_worker = SeizureInferenceWorker(
                input_queue=self.replay_seizure_queue,
                cfg=cfg,
                output_csv=str(output_csv),
                result_cb=self.window._handle_seizure_result,
                debug_dir=None,
            )
            self.replay_seizure_worker.start()
            return True
        except Exception as exc:
            self.replay_seizure_queue = None
            self.replay_seizure_worker = None
            self.window.update_status(f"Replay worker start failed: {exc}", "orange")
            return False

    def _stop_replay_seizure_runtime(self) -> None:
        worker = self.replay_seizure_worker
        replay_queue = self.replay_seizure_queue
        if worker is not None:
            try:
                worker.stop()
                if replay_queue is not None:
                    replay_queue.put_nowait(None)
                worker.join(timeout=2.0)
            except Exception as exc:
                print(f"[Replay] replay worker stop failed: {exc}")
        self.replay_seizure_worker = None
        self.replay_seizure_queue = None

    def _drain_replay_seizure_queue(self) -> None:
        if self.replay_seizure_queue is None:
            return
        while True:
            try:
                self.replay_seizure_queue.get_nowait()
            except queue.Empty:
                break

    @staticmethod
    def _display_step_seconds() -> float:
        return max(float(GUI_REFRESH_MS) / 1000.0, 1.0 / float(SAMPLE_RATE))

    def _sleep_until(self, wall_start: float, replay_start_t: float, next_t: float) -> None:
        if self.mode == "real":
            target = wall_start + (float(next_t) - float(replay_start_t))
            time.sleep(max(0.0, target - time.perf_counter()))
        else:
            time.sleep(0.001)

    def _dispatch_npz_display_chunk(self, training_7ch: np.ndarray, source_fs: float) -> None:
        values = np.asarray(training_7ch, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] < 7 or len(values) == 0:
            return
        if not np.isclose(float(source_fs), float(SAMPLE_RATE)):
            up = int(round(float(SAMPLE_RATE)))
            down = int(round(float(source_fs)))
            common = int(np.gcd(up, down))
            values = signal.resample_poly(values, up // common, down // common, axis=0).astype(np.float32)
        raw8 = np.zeros((len(values), 8), dtype=np.float32)
        raw8[:, 1:7] = values[:, :6]
        emg = values[:, 6]
        raw8[:, 0] = emg * 0.5
        raw8[:, 7] = -emg * 0.5
        self.window.data_queue.extend(raw8)

    def _emit_warmup_result(self, cfg, device_time: float, collected_s: float) -> None:
        required = float(cfg.model_context_seconds)
        collected = max(0.0, min(float(collected_s), required))
        remaining = max(0.0, required - collected)
        progress = 0.0 if required <= 0 else collected / required
        result = SeizureResult(
            system_time=time.time(),
            device_time=float(device_time),
            buffer_start_s=0.0,
            buffer_end_s=float(device_time),
            window_start_s=float(device_time),
            window_end_s=float(device_time),
            buffer_ready=False,
            model_mode=f"npz_replay:{cfg.model_mode}",
            probability=None,
            decision="warming",
            quality=QualityResult(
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
            ),
            window_probabilities=[],
            timings_ms={
                "warmup_collected_s": collected,
                "warmup_required_s": required,
                "warmup_remaining_s": remaining,
                "warmup_progress": progress,
            },
            threshold_on=cfg.threshold_on,
            threshold_off=cfg.threshold_off,
        )
        self.window.seizure_result_signal.emit(result)

    def _run_npz_replay(self, path: str) -> None:
        try:
            with np.load(path) as z:
                fs = float(np.asarray(z["fs"]).reshape(-1)[0]) if "fs" in z else 500.0
            data = load_training_channels(Path(path))
            cfg = runtime_config_from_profile(
                self.window.current_seizure_model_profile,
                runtime_config_path=SEIZURE_RUNTIME_CONFIG_YAML,
            )
            runner = SeizureModelRunner(cfg)
            duration = len(data) / fs
            current_state = "negative"
            context_s = float(cfg.model_context_seconds)
            infer_period_s = float(cfg.inference_period_seconds)
            display_step_s = self._display_step_seconds()
            current_t = 0.0
            warm_end = min(duration, context_s)
            next_warm_status_t = min(infer_period_s, warm_end) if warm_end > 0 else 0.0
            wall_start = time.perf_counter()
            while self.running and current_t < warm_end:
                next_t = min(current_t + display_step_s, warm_end)
                start_i = int(round(current_t * fs))
                stop_i = int(round(next_t * fs))
                if stop_i > start_i:
                    self._dispatch_npz_display_chunk(data[start_i:stop_i], fs)
                if next_t + 1e-9 >= next_warm_status_t:
                    self._emit_warmup_result(cfg, next_t, next_t)
                    next_warm_status_t = max(next_t + infer_period_s, min(next_warm_status_t + infer_period_s, warm_end))
                self._sleep_until(wall_start, 0.0, next_t)
                current_t = next_t

            current_t = max(current_t, context_s)
            next_infer_t = context_s
            while self.running and current_t < duration:
                while self.running and next_infer_t <= current_t + 1e-9 and next_infer_t <= duration:
                    start = int(round((next_infer_t - context_s) * fs))
                    stop = int(round(next_infer_t * fs))
                    segment = data[start:stop]
                    t0 = time.perf_counter()
                    windows, timings = build_model_input_from_training_channels(segment, fs, cfg)
                    prob, model_timing, probs = runner.predict_last_window(windows)
                    timings.update(model_timing)
                    timings["t_total_ms"] = (time.perf_counter() - t0) * 1000.0
                    timings["t_end_to_end_software_ms"] = timings["t_total_ms"]
                    if current_state == "positive":
                        current_state = "positive" if prob >= cfg.threshold_off else "negative"
                    else:
                        current_state = "positive" if prob >= cfg.threshold_on else "negative"
                    result = SeizureResult(
                        system_time=time.time(),
                        device_time=next_infer_t,
                        buffer_start_s=next_infer_t - context_s,
                        buffer_end_s=next_infer_t,
                        window_start_s=next_infer_t - cfg.window_seconds,
                        window_end_s=next_infer_t,
                        buffer_ready=True,
                        model_mode=f"npz_replay:{cfg.model_mode}",
                        probability=float(prob),
                        decision=current_state,
                        quality=QualityResult("replay", [], {"recent_1s_quality_state": "replay", "recent_1s_bad_channels": []}),
                        window_probabilities=probs,
                        timings_ms=timings,
                        threshold_on=cfg.threshold_on,
                        threshold_off=cfg.threshold_off,
                    )
                    self.window.seizure_result_signal.emit(result)
                    next_infer_t += infer_period_s

                next_t = min(current_t + display_step_s, duration)
                start_i = int(round(current_t * fs))
                stop_i = int(round(next_t * fs))
                if stop_i > start_i:
                    self._dispatch_npz_display_chunk(data[start_i:stop_i], fs)
                self._sleep_until(wall_start, 0.0, next_t)
                current_t = next_t
        except Exception as exc:
            print(f"[SeizureRuntime] NPZ replay failed: {exc}")
        finally:
            self.running = False

    @staticmethod
    def _read_h5_eeg(path: str) -> tuple[np.ndarray, np.ndarray]:
        with h5py.File(path, "r") as h5:
            if "eeg_timestamps" not in h5 or "eeg_channels" not in h5:
                raise ValueError("H5 must contain eeg_timestamps and eeg_channels datasets")
            stored_names = h5["eeg_channels"].attrs.get("channel_names")
            times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
            values = np.asarray(h5["eeg_channels"], dtype=np.float32)
        if stored_names is None:
            print(f"[Replay] {Path(path).name} has no channel-name metadata; assuming legacy order {RAW_CHANNEL_NAMES}")
        else:
            stored_names = [name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in stored_names]
            if stored_names != RAW_CHANNEL_NAMES:
                raise ValueError(
                    f"H5 channel order mismatch in {path}: {stored_names}; expected {RAW_CHANNEL_NAMES}"
                )
        if values.ndim != 2:
            raise ValueError(f"Expected 2D eeg_channels, got {values.shape}")
        if values.shape[0] == 8 and values.shape[1] == len(times):
            values = values.T
        if values.shape[0] != len(times) or values.shape[1] < 8:
            raise ValueError(f"H5 EEG shape mismatch: times={times.shape}, eeg_channels={values.shape}")
        finite = np.isfinite(times) & np.all(np.isfinite(values[:, :8]), axis=1)
        times = times[finite]
        values = values[finite, :8]
        order = np.argsort(times, kind="stable")
        return times[order], values[order]

    @staticmethod
    def _read_h5_imu(path: str, eeg_start: float | None = None):
        with h5py.File(path, "r") as h5:
            if "imu" not in h5:
                return None, None
            rows = np.asarray(h5["imu"], dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] < 11 or rows.shape[0] == 0:
            return None, None
        times = np.asarray(rows[:, 1], dtype=np.float64)
        finite = np.isfinite(times) & np.all(np.isfinite(rows[:, :11]), axis=1)
        times = times[finite]
        rows = rows[finite, :11]
        if len(times) == 0:
            return None, None
        order = np.argsort(times, kind="stable")
        times = times[order]
        rows = rows[order]
        if eeg_start is not None and abs(float(times[0]) - float(eeg_start)) > 1.0:
            times = times - float(times[0]) + float(eeg_start)
        return times, rows

    def _dispatch_h5_chunk(self, chunk: np.ndarray, times: np.ndarray, packet_id: int) -> None:
        received_perf = time.perf_counter()
        display_chunk = np.asarray(chunk, dtype=np.float32).copy()
        if self.h5_display_offset is not None:
            display_chunk = display_chunk - np.asarray(self.h5_display_offset, dtype=np.float32)[:, None]
        display_frames = display_chunk.T.copy()
        self.window.data_queue.extend(display_frames)
        if self.replay_seizure_queue is not None:
            item = {
                "chunk": np.asarray(chunk, dtype=np.float32).copy(),
                "times": np.asarray(times, dtype=np.float64).copy(),
                "packet_id": packet_id,
                "received_perf_counter": received_perf,
            }
            try:
                self.replay_seizure_queue.put(item, timeout=1.0)
            except queue.Full:
                print("[Replay] replay seizure queue full; dropped one replay chunk")

    def _run_h5_replay(self, path: str) -> None:
        try:
            times, values = self._read_h5_eeg(path)
            if len(times) < 2:
                raise ValueError("H5 has too few valid EEG samples")
            self._initialize_h5_display_baseline(values[:, :8], times)
            imu_times, imu_rows = self._read_h5_imu(path, eeg_start=float(times[0]))
            start_t = float(times[0])
            end_t = float(times[-1])
            current = start_t
            step_idx = 0
            display_step_s = self._display_step_seconds()
            wall_start = time.perf_counter()
            while self.running and current < end_t:
                next_t = min(current + display_step_s, end_t)
                mask = (times >= current) & (times < next_t)
                if mask.any():
                    chunk = values[mask].T.astype(np.float32, copy=True)
                    chunk_times = times[mask].astype(np.float64, copy=True)
                    self._dispatch_h5_chunk(chunk, chunk_times, step_idx)
                    if imu_times is not None and imu_rows is not None:
                        imu_mask = (imu_times >= current) & (imu_times < next_t)
                        if imu_mask.any():
                            for row in imu_rows[imu_mask]:
                                self.imu_queue.append(row.copy())
                    step_idx += 1
                self._sleep_until(wall_start, start_t, next_t)
                current = next_t
            print(f"[Replay] H5 replay finished: {Path(path).name}")
        except Exception as exc:
            print(f"[SeizureRuntime] H5 replay failed: {exc}")
        finally:
            self.running = False
            self._stop_replay_seizure_runtime()
