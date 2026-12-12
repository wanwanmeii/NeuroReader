#!/usr/bin/env python3
"""Fair seizure-model comparison under the final real-time protocol.

This script is a resumable orchestration layer. It intentionally keeps the
core training/evaluation code unchanged and records the exact YAML used for
every model/seed run.

Protocol:
- Dataset: curated core+hard recordings, split chronologically within each recording.
- Preprocessing cache: pseudo-online rolling_filtfilt + 50 Hz-only notch.
- Sampling: target_fs=256 Hz, 30 s epoch, 4 s window, 1 s step.
- Selection: validation window F1 threshold sweep after training.
- Event metrics: realtime decision bins, no merge gap, no minimum duration.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.run_stft_cnn2d_experiments import checkpoint_model_kwargs  # noqa: E402
from model.mouse_models import WindowBackboneWrapper, build_mouse_model  # noqa: E402
from utils.online_event_eval import choose_threshold_by_window_f1, evaluate_online_events  # noqa: E402


RESULT_ROOT = PACKAGE_ROOT / "result/fig2" / "main_benchmark" / "rerun"
TRAIN_DATASET = PACKAGE_ROOT / "data/fig2" / "derived_datasets" / "core_hard_future"
FULL_DATASET = PACKAGE_ROOT / "data/fig2" / "derived_datasets" / "all_recordings"
DEFAULT_SEEDS = [777, 2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033, 3407]
RNN_BACKBONES = {"resnet_short", "eegnet", "eegnet_gru", "cnn2d_lstm", "cnn2d_gru", "shallowconvnet_gru"}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    family: str
    backbone: str
    main_params: dict[str, Any]
    strict_params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def model_specs() -> list[ModelSpec]:
    """Return the candidate set requested by the user plus accepted options."""

    stft_coarse = {"stft_n_fft": 256, "stft_win_length": 32, "stft_hop_length": 16, "stft_freq_bins": 100}
    stft_equal = {"stft_n_fft": 256, "stft_win_length": 20, "stft_hop_length": 10, "stft_freq_bins": 100}
    return [
        ModelSpec(
            "deepconvnet",
            "DeepConvNet",
            "single_window_raw_eeg",
            "deepconvnet",
            {"lr": 3e-4, "dropout": 0.5, "hidden_dim": 64, "positive_weight_scale": 0.7},
            notes="DeepConvNet-style 4 s window classifier.",
        ),
        ModelSpec(
            "shallowconvnet",
            "ShallowConvNet",
            "single_window_raw_eeg",
            "shallowconvnet",
            {
                "lr": 1e-3,
                "dropout": 0.6,
                "positive_weight_scale": 0.7,
                "shallow_filters": 40,
                "shallow_temporal_kernel": 75,
                "shallow_pool_size": 75,
                "shallow_pool_stride": 15,
                "shallow_use_eeg_only": False,
            },
            notes="Best no-RNN raw-window tokenizer from the 20260724 tuning.",
        ),
        ModelSpec(
            "convnext_lite",
            "ConvNeXtLite",
            "single_window_raw_eeg",
            "convnext_lite",
            {"lr": 1e-3, "dropout": 0.2, "hidden_dim": 64, "positive_weight_scale": 0.7},
            notes="Accepted optional model; compact ConvNeXt-style baseline.",
        ),
        ModelSpec(
            "eegnet_window",
            "EEGNet single-window",
            "single_window_raw_eeg",
            "eegnet_window",
            {
                "lr": 1e-3,
                "dropout": 0.3,
                "feature_dim": 64,
                "eegnet_temporal_filters": 16,
                "eegnet_depth_multiplier": 2,
                "eegnet_separable_filters": 32,
                "eegnet_temporal_kernel": 128,
                "positive_weight_scale": 0.7,
            },
            notes="Accepted optional model; true no-RNN EEGNet wrapper.",
        ),
        ModelSpec(
            "psd_mlp",
            "PSD + MLP",
            "statistical_feature",
            "psd_mlp",
            {"lr": 1e-3, "dropout": 0.2, "hidden_dim": 64, "positive_weight_scale": 0.7},
            notes="Log-bandpower feature baseline.",
        ),
        ModelSpec(
            "psd_cnn",
            "PSD + CNN",
            "statistical_feature",
            "psd_cnn",
            {"lr": 1e-3, "dropout": 0.2, "hidden_dim": 64, "positive_weight_scale": 0.7},
            notes="Small CNN over channel x PSD-band maps.",
        ),
        ModelSpec(
            "stft_small_cnn",
            "STFT + small CNN",
            "stft_image",
            "stft_small_cnn",
            {"lr": 1e-3, "dropout": 0.4, "stft_width": 32, "positive_weight_scale": 0.7, **stft_coarse},
            notes="Best STFT-small setting from 20260725.",
        ),
        ModelSpec(
            "stft_resnet",
            "STFT + ResNet-lite",
            "stft_image",
            "stft_resnet_lite",
            {"lr": 7e-4, "dropout": 0.4, "stft_width": 24, "positive_weight_scale": 0.7, **stft_coarse},
            notes="STFT ResNet-lite with coarse time-frequency bins.",
        ),
        ModelSpec(
            "stft_mobilenet",
            "STFT + MobileNet-lite",
            "stft_image",
            "stft_mobilenet_lite",
            {"lr": 1e-3, "dropout": 0.4, "stft_width": 32, "positive_weight_scale": 0.7, **stft_coarse},
            notes="Depthwise-separable STFT image model.",
        ),
        ModelSpec(
            "stft_alexnet",
            "STFT + AlexNet-lite",
            "stft_image",
            "stft_alexnet_lite",
            {"lr": 5e-4, "dropout": 0.5, "stft_width": 24, "positive_weight_scale": 0.7, **stft_equal},
            notes="Heavier AlexNet-like STFT image model.",
        ),
        ModelSpec(
            "eegnet_gru",
            "EEGNet + GRU",
            "history_rnn",
            "eegnet_gru",
            {
                "lr": 3e-4,
                "dropout": 0.3,
                "hidden_dim": 128,
                "emg_hidden_dim": 128,
                "feature_dim": 128,
                "emg_feature_dim": 32,
                "fusion": "gated",
                "eegnet_temporal_kernel": 128,
                "positive_weight_scale": 0.7,
            },
            notes="Historical EEG+EMG recurrent baseline.",
        ),
        ModelSpec(
            "shallowconvnet_gru",
            "ShallowConvNet + GRU",
            "history_rnn",
            "shallowconvnet_gru",
            {
                "lr": 1e-3,
                "dropout": 0.6,
                "hidden_dim": 16,
                "feature_dim": 16,
                "emg_feature_dim": 0,
                "positive_weight_scale": 0.7,
                "shallow_filters": 40,
                "shallow_temporal_kernel": 75,
                "shallow_pool_size": 75,
                "shallow_pool_stride": 15,
                "shallow_use_eeg_only": True,
            },
            notes="Current selected SOTA recurrent tokenizer.",
        ),
    ]


def strict_overrides(spec: ModelSpec) -> dict[str, Any]:
    """Uniform training hyperparameters; architecture-specific shape params stay intact."""

    params = {
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "positive_weight_scale": 0.7,
        "hidden_dim": 64,
        "emg_hidden_dim": 64,
        "feature_dim": 64,
        "emg_feature_dim": 32,
    }
    # Keep model-defining parameters that are not pure training hyperparameters.
    for key in (
        "shallow_filters",
        "shallow_temporal_kernel",
        "shallow_pool_size",
        "shallow_pool_stride",
        "shallow_use_eeg_only",
        "stft_n_fft",
        "stft_win_length",
        "stft_hop_length",
        "stft_freq_bins",
        "stft_width",
        "eegnet_temporal_filters",
        "eegnet_depth_multiplier",
        "eegnet_separable_filters",
        "eegnet_temporal_kernel",
        "fusion",
    ):
        if key in spec.main_params:
            params[key] = spec.main_params[key]
    params.update(spec.strict_params)
    if spec.backbone == "shallowconvnet_gru":
        params["feature_dim"] = 64
        params["emg_feature_dim"] = 0
        params["shallow_use_eeg_only"] = True
    return params


def py_cmd(*parts: object) -> list[str]:
    return [sys.executable, *(str(part) for part in parts)]


def run_command(cmd: list[str], stdout_path: Path, stderr_path: Path, cwd: Path = ROOT) -> None:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=out, stderr=err, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSee {stdout_path}\nSee {stderr_path}")


def base_config(project_name: str, results_dir: Path, seed: int, epochs: int) -> dict[str, Any]:
    return {
        "dataset": os.path.relpath(TRAIN_DATASET, ROOT),
        "results": os.path.relpath(results_dir, ROOT),
        "project_name": project_name,
        "epochs": int(epochs),
        "batch_size": 64,
        "weight_decay": 1e-5,
        "class_weight_mode": "balanced",
        "positive_weight_scale": 0.7,
        "label_smoothing": 0.0,
        "selection_metric": "val_f1",
        "selection_event_interval": 10000000,
        "selection_event_val_f1_margin": None,
        "hidden_dim": 64,
        "emg_hidden_dim": 64,
        "lstm_layers": 1,
        "gru_layers": 1,
        "dropout": 0.4,
        "num_channels": 7,
        "epoch_seconds": 30.0,
        "window_seconds": 4.0,
        "window_step_seconds": 1.0,
        "target_fs": 256.0,
        "cache_mode": "memory",
        "num_workers": 0,
        "no_pin_memory": False,
        "show_progress": False,
        "amp": True,
        "init_checkpoint": None,
        "freeze_mode": "none",
        "feature_dim": 64,
        "emg_feature_dim": 32,
        "eegnet_temporal_filters": 16,
        "eegnet_depth_multiplier": 2,
        "eegnet_separable_filters": 32,
        "eegnet_temporal_kernel": 128,
        "cnn2d_eeg_filters": [64, 128, 256],
        "cnn2d_emg_filters": [16, 32, 64],
        "cnn2d_eeg_kernels": [51, 21, 9],
        "cnn2d_emg_kernels": [51, 21, 9],
        "cnn2d_eeg_feature_dim": None,
        "cnn2d_emg_feature_dim": None,
        "shallow_filters": 40,
        "shallow_temporal_kernel": 75,
        "shallow_pool_size": 75,
        "shallow_pool_stride": 15,
        "shallow_use_eeg_only": False,
        "stft_n_fft": 256,
        "stft_win_length": 32,
        "stft_hop_length": 16,
        "stft_freq_bins": 100,
        "stft_width": 32,
        "seed": int(seed),
        "event_threshold": 0.5,
        "event_merge_gap": 0.0,
        "event_min_duration": 0.0,
        "event_match_overlap": 1.0,
        "auto_event_threshold": False,
        "cpu": False,
        "normalization_mode": "epoch_robust",
        "no_normalize": False,
        "filter_mode": "rolling_filtfilt",
        "notch_mode": "base50",
        "filter_context_seconds": 30.0,
        "split_semantics": "future_chronological_6_2_2_within_each_recording",
        "realtime_event_semantics": "decision_step_bins_no_merge_no_min_duration",
    }


def run_config(spec: ModelSpec, analysis: str, seed: int, epochs: int, train_root: Path) -> dict[str, Any]:
    project_name = f"{analysis}_{spec.model_id}_seed{seed}"
    params = dict(spec.main_params if analysis == "main" else strict_overrides(spec))
    cfg = base_config(project_name, train_root, seed, epochs)
    cfg.update(params)
    cfg.update(
        {
            "backbone": spec.backbone,
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "model_family": spec.family,
            "analysis": analysis,
            "model_notes": spec.notes,
        }
    )
    return cfg


def write_yaml_config(cfg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def train_one(cfg: dict[str, Any], config_dir: Path, train_root: Path, logs_dir: Path, overwrite: bool) -> Path:
    run_dir = train_root / str(cfg["project_name"])
    expected = [run_dir / "best.pt", run_dir / "predictions_val.csv", run_dir / "predictions_test.csv", run_dir / "final_summary.json"]
    if not overwrite and all(path.exists() for path in expected):
        return run_dir
    if run_dir.exists() and (overwrite or not all(path.exists() for path in expected)):
        shutil.rmtree(run_dir)
    config_path = config_dir / f"{cfg['project_name']}.yml"
    write_yaml_config(cfg, config_path)
    run_command(
        py_cmd("train.py", "--config", config_path),
        logs_dir / f"{cfg['project_name']}.stdout.log",
        logs_dir / f"{cfg['project_name']}.stderr.log",
    )
    return run_dir


def evaluate_online(predictions: Path | None, val_predictions: Path, checkpoint: Path | None, dataset: Path | None, out_dir: Path, overwrite: bool) -> dict[str, Any]:
    metrics_path = out_dir / "online_metrics.json"
    if not overwrite and metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    cmd = py_cmd(
        "test/evaluate_online_realtime.py",
        "--val-predictions",
        val_predictions,
        "--output-dir",
        out_dir,
        "--batch-size",
        64,
    )
    if predictions is not None:
        cmd.extend(["--predictions", predictions])
    else:
        if checkpoint is None or dataset is None:
            raise ValueError("checkpoint and dataset are required when predictions is None")
        cmd.extend(["--dataset", dataset, "--checkpoint", checkpoint, "--split", "test"])
    run_command(cmd, out_dir / "evaluate.stdout.log", out_dir / "evaluate.stderr.log")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_checkpoint_model(run_dir: Path) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model = build_mouse_model(**checkpoint_model_kwargs(args))
    model.load_state_dict(checkpoint["model"])
    return model, args, checkpoint


def is_window_only_model(model: torch.nn.Module, backbone: str) -> bool:
    return isinstance(model, WindowBackboneWrapper) and backbone not in RNN_BACKBONES


def benchmark_forward(run_dir: Path, repeats: int, overwrite: bool, out_path: Path) -> dict[str, Any]:
    if not overwrite and out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, args, checkpoint = load_checkpoint_model(run_dir)
    model = model.to(device).eval()
    fs = float(args.get("target_fs", 256.0))
    samples = int(round(float(args.get("window_seconds", 4.0)) * fs))
    backbone = str(args.get("backbone", ""))
    n_windows = 1 if is_window_only_model(model, backbone) else int((float(args.get("epoch_seconds", 30.0)) - 4.0) / 1.0) + 1
    dummy = torch.zeros((1, n_windows, samples, int(args.get("num_channels", 7))), dtype=torch.float32, device=device)
    times: list[float] = []
    with torch.no_grad():
        for _ in range(30):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(int(repeats)):
            start = time.perf_counter()
            model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    complexity = checkpoint.get("complexity") or checkpoint
    payload = {
        "run": run_dir.name,
        "backbone": backbone,
        "device": str(device),
        "benchmark_input_n_windows": n_windows,
        "benchmark_semantics": "single_latest_window_for_no_rnn; full_30s_sequence_for_rnn",
        "repeats": int(repeats),
        "forward_mean_ms": float(np.mean(times)),
        "forward_std_ms": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "forward_median_ms": float(np.median(times)),
        "forward_p95_ms": float(np.percentile(times, 95)),
        "forward_max_ms": float(np.max(times)),
        "trainable_params": int(complexity.get("trainable_params", sum(p.numel() for p in model.parameters() if p.requires_grad))),
        "macs": int(complexity.get("macs", 0)),
        "flops": int(complexity.get("flops", 0)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def prefixed(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    keep = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            keep[f"{prefix}_{key}"] = value
    return keep


def summarize_run(
    cfg: dict[str, Any],
    run_dir: Path,
    test_metrics: dict[str, Any],
    full_metrics: dict[str, Any],
    latency: dict[str, Any],
) -> dict[str, Any]:
    final_summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    threshold = float(test_metrics.get("threshold", test_metrics.get("selected_threshold", np.nan)))
    row = {
        "analysis": cfg["analysis"],
        "model_id": cfg["model_id"],
        "display_name": cfg["display_name"],
        "model_family": cfg["model_family"],
        "backbone": cfg["backbone"],
        "seed": int(cfg["seed"]),
        "run": run_dir.name,
        "run_dir": run_dir.relative_to(ROOT).as_posix(),
        "threshold": threshold,
        "best_epoch": int(final_summary.get("best_epoch", -1)),
        "epochs": int(run_config.get("epochs", cfg["epochs"])),
        "trainable_params": int(latency.get("trainable_params", final_summary.get("complexity", {}).get("trainable_params", 0))),
        "macs": int(latency.get("macs", final_summary.get("complexity", {}).get("macs", 0))),
        "flops": int(latency.get("flops", final_summary.get("complexity", {}).get("flops", 0))),
        "forward_mean_ms": float(latency.get("forward_mean_ms", np.nan)),
        "forward_std_ms": float(latency.get("forward_std_ms", np.nan)),
        "forward_p95_ms": float(latency.get("forward_p95_ms", np.nan)),
        "benchmark_input_n_windows": int(latency.get("benchmark_input_n_windows", -1)),
        "model_notes": cfg.get("model_notes", ""),
    }
    param_keys = [
        "lr",
        "weight_decay",
        "dropout",
        "positive_weight_scale",
        "hidden_dim",
        "emg_hidden_dim",
        "feature_dim",
        "emg_feature_dim",
        "fusion",
        "shallow_filters",
        "shallow_temporal_kernel",
        "shallow_pool_size",
        "shallow_pool_stride",
        "shallow_use_eeg_only",
        "eegnet_temporal_kernel",
        "stft_n_fft",
        "stft_win_length",
        "stft_hop_length",
        "stft_freq_bins",
        "stft_width",
    ]
    for key in param_keys:
        row[key] = run_config.get(key, cfg.get(key))
    row.update(prefixed("test", test_metrics))
    row.update(prefixed("full_recording", full_metrics))
    return row


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_ovlp_precision",
        "test_ovlp_recall",
        "test_ovlp_f1",
        "test_taes_precision",
        "test_taes_recall",
        "test_taes_f1",
        "test_pred_events_lt_4s_fraction",
        "test_pred_events_lt_8s_fraction",
        "full_recording_accuracy",
        "full_recording_precision",
        "full_recording_recall",
        "full_recording_f1",
        "full_recording_ovlp_precision",
        "full_recording_ovlp_recall",
        "full_recording_ovlp_f1",
        "full_recording_taes_precision",
        "full_recording_taes_recall",
        "full_recording_taes_f1",
        "full_recording_pred_events_lt_4s_fraction",
        "full_recording_pred_events_lt_8s_fraction",
        "forward_mean_ms",
        "trainable_params",
        "macs",
    ]
    rows = []
    for keys, group in df.groupby(["analysis", "model_id", "display_name", "model_family", "backbone"], dropna=False):
        row = dict(zip(["analysis", "model_id", "display_name", "model_family", "backbone"], keys))
        row["n_runs"] = int(len(group))
        for col in metric_cols:
            if col not in group:
                continue
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{col}_min"] = float(values.min()) if len(values) else np.nan
            row[f"{col}_max"] = float(values.max()) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["analysis", "test_f1_mean", "full_recording_f1_mean"], ascending=[True, False, False])


def format_params(row: pd.Series) -> str:
    fields = [
        "lr",
        "weight_decay",
        "dropout",
        "positive_weight_scale",
        "hidden_dim",
        "emg_hidden_dim",
        "feature_dim",
        "emg_feature_dim",
        "fusion",
        "shallow_filters",
        "shallow_temporal_kernel",
        "stft_win_length",
        "stft_hop_length",
        "stft_width",
    ]
    parts = []
    for field_name in fields:
        value = row.get(field_name)
        if pd.isna(value):
            continue
        parts.append(f"{field_name}={value}")
    return "; ".join(parts)


def write_report(per_run: pd.DataFrame, group: pd.DataFrame, result_root: Path) -> None:
    report_dir = result_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Fair Model Comparison 20260801",
        "",
        "## Fixed Protocol",
        "",
        "- Dataset: `data/fig2/derived_datasets/core_hard_future`.",
        "- Full-recording diagnostic evaluation: `data/fig2/derived_datasets/all_recordings`.",
        "- Labels: curated core and hard positive/negative recordings.",
        "- Split: future chronological 6:2:2 within each npz.",
        "- Pseudo-online preprocessing: rolling_filtfilt + 50 Hz-only notch, 30 s context, target_fs=256 Hz.",
        "- Windowing: 30 s epoch, 4 s window, 1 s step, 27 windows.",
        "- Non-RNN inference semantics: only the latest 4 s window is needed at deployment; latency is benchmarked with one window.",
        "- RNN inference semantics: the 30 s sequence of 27 windows is used; each realtime decision is the corresponding last-window/bin output.",
        "- Threshold: selected by validation window F1.",
        "- Event metrics: realtime decision bins, no merge gap, no minimum duration.",
        "- Main analysis: model-specific reasonable hyperparameters from previous searches.",
        "- Strict analysis: same training hyperparameters where possible; model-defining architecture parameters are retained.",
        "",
        "## Group Summary",
        "",
    ]
    def add_group_table(title: str, columns: list[str]) -> None:
        lines.extend(["", title, ""])
        existing_cols = [col for col in columns if col in group.columns]
        if existing_cols:
            lines.append(group[existing_cols].to_markdown(index=False))
        else:
            lines.append("_No rows yet._")

    show_cols = [
        "analysis",
        "display_name",
        "model_family",
        "n_runs",
        "test_f1_mean",
        "test_f1_std",
        "test_ovlp_f1_mean",
        "test_taes_f1_mean",
        "full_recording_f1_mean",
        "full_recording_ovlp_f1_mean",
        "full_recording_taes_f1_mean",
        "full_recording_pred_events_lt_8s_fraction_mean",
        "forward_mean_ms_mean",
        "trainable_params_mean",
    ]
    existing = [col for col in show_cols if col in group.columns]
    lines.append(group[existing].to_markdown(index=False) if existing else "_No rows yet._")
    add_group_table(
        "## Window-Level Metrics",
        [
            "analysis",
            "display_name",
            "n_runs",
            "test_accuracy_mean",
            "test_precision_mean",
            "test_recall_mean",
            "test_f1_mean",
            "test_f1_std",
            "full_recording_accuracy_mean",
            "full_recording_precision_mean",
            "full_recording_recall_mean",
            "full_recording_f1_mean",
            "full_recording_f1_std",
        ],
    )
    add_group_table(
        "## Event-Level Metrics",
        [
            "analysis",
            "display_name",
            "n_runs",
            "test_ovlp_precision_mean",
            "test_ovlp_recall_mean",
            "test_ovlp_f1_mean",
            "test_taes_precision_mean",
            "test_taes_recall_mean",
            "test_taes_f1_mean",
            "full_recording_ovlp_precision_mean",
            "full_recording_ovlp_recall_mean",
            "full_recording_ovlp_f1_mean",
            "full_recording_taes_precision_mean",
            "full_recording_taes_recall_mean",
            "full_recording_taes_f1_mean",
        ],
    )
    add_group_table(
        "## Event Continuity Diagnostics",
        [
            "analysis",
            "display_name",
            "n_runs",
            "test_pred_events_lt_4s_fraction_mean",
            "test_pred_events_lt_8s_fraction_mean",
            "full_recording_pred_events_lt_4s_fraction_mean",
            "full_recording_pred_events_lt_8s_fraction_mean",
        ],
    )
    add_group_table(
        "## Model Size And Forward Latency",
        [
            "analysis",
            "display_name",
            "n_runs",
            "forward_mean_ms_mean",
            "forward_mean_ms_std",
            "trainable_params_mean",
            "macs_mean",
        ],
    )
    lines.extend(
        [
            "",
            "## Actual Model Parameters",
            "",
        ]
    )
    param_rows = []
    first_runs = per_run.sort_values(["analysis", "model_id", "seed"]).drop_duplicates(["analysis", "model_id"])
    for _, row in first_runs.iterrows():
        param_rows.append(
            {
                "analysis": row["analysis"],
                "model": row["display_name"],
                "backbone": row["backbone"],
                "params": format_params(row),
                "notes": row.get("model_notes", ""),
            }
        )
    lines.append(pd.DataFrame(param_rows).to_markdown(index=False))
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `per_run_metrics.csv`: one row per analysis/model/seed.",
            "- `group_summary.csv`: mean/std/min/max over seeds.",
            "- `configs/`: exact YAML for each run.",
            "- `train_runs/`: checkpoints and train predictions.",
            "- `online_eval/`: realtime OVLP/TAES outputs for test and full curated.",
            "- `latency/`: pure model forward latency JSON.",
            "",
        ]
    )
    (report_dir / "FAIR_MODEL_COMPARISON_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_status(result_root: Path, payload: dict[str, Any]) -> None:
    (result_root / "status_latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_all(args: argparse.Namespace) -> None:
    result_root = Path(args.result_root) if args.result_root else RESULT_ROOT
    config_dir = result_root / "configs"
    train_root = result_root / "train_runs"
    logs_dir = result_root / "logs"
    eval_root = result_root / "online_eval"
    latency_root = result_root / "latency"
    result_root.mkdir(parents=True, exist_ok=True)

    specs = [spec for spec in model_specs() if not args.models or spec.model_id in set(args.models)]
    analyses = args.analysis
    rows: list[dict[str, Any]] = []
    per_run_path = result_root / "per_run_metrics.csv"
    if per_run_path.exists() and not args.overwrite_summary:
        rows = pd.read_csv(per_run_path).to_dict("records")
    completed_keys = {(str(row["analysis"]), str(row["model_id"]), int(row["seed"])) for row in rows if "analysis" in row}
    start_time = time.perf_counter()

    run_plan = [(analysis, spec, seed) for analysis in analyses for spec in specs for seed in args.seeds]
    for index, (analysis, spec, seed) in enumerate(run_plan, start=1):
        if (analysis, spec.model_id, int(seed)) in completed_keys and not args.overwrite_runs:
            continue
        epochs = args.main_epochs if analysis == "main" else args.strict_epochs
        cfg = run_config(spec, analysis, int(seed), int(epochs), train_root)
        write_status(
            result_root,
            {
                "state": "running",
                "index": index,
                "total": len(run_plan),
                "analysis": analysis,
                "model_id": spec.model_id,
                "seed": int(seed),
                "elapsed_seconds": time.perf_counter() - start_time,
            },
        )
        run_dir = train_one(cfg, config_dir, train_root, logs_dir, overwrite=args.overwrite_runs)
        test_metrics = evaluate_online(
            run_dir / "predictions_test.csv",
            run_dir / "predictions_val.csv",
            None,
            None,
            eval_root / analysis / spec.model_id / f"seed{seed}" / "test",
            overwrite=args.overwrite_eval,
        )
        full_metrics = evaluate_online(
            None,
            run_dir / "predictions_val.csv",
            run_dir / "best.pt",
            FULL_DATASET,
            eval_root / analysis / spec.model_id / f"seed{seed}" / "full_recording",
            overwrite=args.overwrite_eval,
        )
        latency = benchmark_forward(
            run_dir,
            repeats=int(args.latency_repeats),
            overwrite=args.overwrite_latency,
            out_path=latency_root / analysis / spec.model_id / f"seed{seed}.json",
        )
        row = summarize_run(cfg, run_dir, test_metrics, full_metrics, latency)
        rows = [old for old in rows if not (str(old.get("analysis")) == analysis and str(old.get("model_id")) == spec.model_id and int(old.get("seed", -1)) == int(seed))]
        rows.append(row)
        per_run = pd.DataFrame(rows)
        per_run.to_csv(per_run_path, index=False)
        group = aggregate(per_run)
        group.to_csv(result_root / "group_summary.csv", index=False)
        write_report(per_run, group, result_root)
        completed_keys.add((analysis, spec.model_id, int(seed)))

    per_run = pd.DataFrame(rows)
    group = aggregate(per_run) if not per_run.empty else pd.DataFrame()
    per_run.to_csv(per_run_path, index=False)
    group.to_csv(result_root / "group_summary.csv", index=False)
    write_report(per_run, group, result_root)
    write_status(
        result_root,
        {
            "state": "complete",
            "n_rows": int(len(per_run)),
            "analyses": analyses,
            "models": [spec.model_id for spec in specs],
            "seeds": args.seeds,
            "elapsed_seconds": time.perf_counter() - start_time,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fair model comparison under final curated realtime protocol.")
    parser.add_argument("--analysis", nargs="+", choices=["main", "strict"], default=["main", "strict"])
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model_id values to run.")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--main-epochs", type=int, default=130)
    parser.add_argument("--strict-epochs", type=int, default=100)
    parser.add_argument("--latency-repeats", type=int, default=160)
    parser.add_argument("--result-root", default=None)
    parser.add_argument("--overwrite-runs", action="store_true")
    parser.add_argument("--overwrite-eval", action="store_true")
    parser.add_argument("--overwrite-latency", action="store_true")
    parser.add_argument("--overwrite-summary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_all(args)
    print(f"Wrote {Path(args.result_root) if args.result_root else RESULT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
