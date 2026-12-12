#!/usr/bin/env python3
# Usage examples:
#   python train.py --config mouse_train_eegnet.yml --dataset mouse_dataset/npz-5cv/fold_00 --project-name eegnet_fold00
#   python train.py --dataset mouse_dataset --backbone cnn2d_gru --fusion gated --epochs 30
"""Train a mouse EEG/EMG seizure detector."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_mouse_model
from utils.config import load_yaml_config, resolve_dataset_dir, resolve_path, write_json
from utils.event_eval import evaluate_events
from utils.logging_params import relevant_parameter_lines
from utils.manifest_timing import config_timing_warning_lines, manifest_timing_lines
from utils.metrics import prefix_metrics
from utils.model_profile import profile_model
from utils.training import (
    build_loaders,
    compute_class_weights,
    get_device,
    predict_to_dataframe,
    run_epoch,
    set_seed,
)


def write_lines(log_paths: Path | list[Path], lines: list[str] | str, also_print: bool = True) -> None:
    if isinstance(lines, str):
        lines = [lines]
    text = "\n".join(lines)
    if also_print and text:
        print(text)
    paths = [log_paths] if isinstance(log_paths, Path) else log_paths
    for log_path in paths:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")


def log_jsonl(log_paths: Path | list[Path], record: dict, also_print: bool = False) -> None:
    line = json.dumps(record, ensure_ascii=False)
    if also_print:
        print(line)
    paths = [log_paths] if isinstance(log_paths, Path) else log_paths
    for log_path in paths:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def summary_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def fmt_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_int(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{rem:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes):02d}m{rem:04.1f}s"


def format_metric_block(prefix: str, metrics: Any) -> str:
    data = asdict(metrics) if hasattr(metrics, "__dataclass_fields__") else dict(metrics)
    return (
        f"{prefix} Loss: {fmt_float(data.get('loss'))} | Acc: {fmt_float(data.get('accuracy'))} | "
        f"P: {fmt_float(data.get('precision'))} | R: {fmt_float(data.get('recall'))} | F1: {fmt_float(data.get('f1'))} | "
        f"PosRate: {fmt_float(data.get('positive_rate'))} | PredPosRate: {fmt_float(data.get('predicted_positive_rate'))} | "
        f"CM[TP={fmt_int(data.get('tp'))}, FP={fmt_int(data.get('fp'))}, TN={fmt_int(data.get('tn'))}, FN={fmt_int(data.get('fn'))}]"
    )


def format_event_block(prefix: str, metrics: dict[str, Any]) -> str:
    return (
        f"{prefix} Event P: {fmt_float(metrics.get('event_precision'))} | "
        f"R: {fmt_float(metrics.get('event_recall'))} | F1: {fmt_float(metrics.get('event_f1'))} | "
        f"Events true/pred/matched: {fmt_int(metrics.get('true_events'))}/{fmt_int(metrics.get('pred_events'))}/{fmt_int(metrics.get('matched_events'))} | "
        f"CM[TP={fmt_int(metrics.get('event_tp'))}, FP={fmt_int(metrics.get('event_fp'))}, "
        f"TN={fmt_int(metrics.get('event_tn'))}, FN={fmt_int(metrics.get('event_fn'))}]"
    )


def as_float_list(value: Any, default: list[float]) -> list[float]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [float(item) for item in value.replace(",", " ").split() if item]
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [float(value)]


def event_selection_key(metrics: dict[str, Any], min_duration: float, merge_gap: float) -> tuple[float, float, float, float, float, float]:
    return (
        float(metrics.get("event_f1", 0.0)),
        float(metrics.get("event_precision", 0.0)),
        float(metrics.get("event_recall", 0.0)),
        -float(metrics.get("event_fp", 0.0)),
        -float(min_duration),
        -float(merge_gap),
    )


def choose_val_event_settings(
    dataset_dir: Path,
    val_predictions: pd.DataFrame,
    thresholds: list[float],
    merge_gaps: list[float],
    min_durations: list[float],
    match_overlap: float,
) -> tuple[dict[str, float], dict[str, Any], pd.DataFrame]:
    rows = []
    best_settings: dict[str, float] | None = None
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[float, float, float, float, float, float] | None = None
    for threshold in thresholds:
        for merge_gap in merge_gaps:
            for min_duration in min_durations:
                metrics = evaluate_events(
                    dataset_dir,
                    val_predictions,
                    "val",
                    output_dir=None,
                    threshold=float(threshold),
                    merge_gap=float(merge_gap),
                    min_duration=float(min_duration),
                    match_overlap=float(match_overlap),
                )
                row = {
                    "threshold": float(threshold),
                    "merge_gap": float(merge_gap),
                    "min_duration": float(min_duration),
                    **metrics,
                }
                rows.append(row)
                key = event_selection_key(metrics, float(min_duration), float(merge_gap))
                if best_key is None or key > best_key:
                    best_key = key
                    best_settings = {
                        "threshold": float(threshold),
                        "merge_gap": float(merge_gap),
                        "min_duration": float(min_duration),
                        "match_overlap": float(match_overlap),
                    }
                    best_metrics = metrics
    if best_settings is None or best_metrics is None:
        raise ValueError("No validation event settings were evaluated")
    sweep = pd.DataFrame(rows).sort_values(
        ["event_f1", "event_precision", "event_recall", "event_fp", "min_duration", "merge_gap"],
        ascending=[False, False, False, True, True, True],
    )
    return best_settings, best_metrics, sweep


def checkpoint_score(metrics: Any, selection_metric: str, event_metrics: dict[str, Any] | None = None) -> float:
    if selection_metric == "val_f1":
        return float(metrics.f1)
    if selection_metric == "val_f1_precision_overcall":
        overcall_gap = max(0.0, float(metrics.predicted_positive_rate) - float(metrics.positive_rate))
        return float(metrics.f1) + 0.25 * float(metrics.precision) - 0.5 * overcall_gap
    if selection_metric == "val_window_f1_then_event_f1":
        if event_metrics is None:
            raise ValueError("val_window_f1_then_event_f1 requires event_metrics")
        overcall_gap = max(0.0, float(metrics.predicted_positive_rate) - float(metrics.positive_rate))
        event_f1 = float(event_metrics.get("event_f1", 0.0))
        event_precision = float(event_metrics.get("event_precision", 0.0))
        event_fp = float(event_metrics.get("event_fp", 0.0))
        return (
            1000.0 * float(metrics.f1)
            + event_f1
            + 0.10 * float(metrics.precision)
            + 0.05 * event_precision
            - 0.50 * overcall_gap
            - 0.01 * event_fp
        )
    if selection_metric == "val_event_f1_precision_overcall":
        if event_metrics is None:
            raise ValueError("val_event_f1_precision_overcall requires event_metrics")
        overcall_gap = max(0.0, float(metrics.predicted_positive_rate) - float(metrics.positive_rate))
        event_f1 = float(event_metrics.get("event_f1", 0.0))
        event_recall = float(event_metrics.get("event_recall", 0.0))
        event_fp = float(event_metrics.get("event_fp", 0.0))
        return (
            float(metrics.f1)
            + 0.25 * float(metrics.precision)
            + 0.60 * event_f1
            - 0.50 * overcall_gap
            - 0.05 * event_fp
            - 0.30 * max(0.0, 1.0 - event_recall)
        )
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


def selection_metric_needs_event(selection_metric: str) -> bool:
    return selection_metric in {"val_window_f1_then_event_f1", "val_event_f1_precision_overcall"}


def should_run_epoch_event_selection(args: argparse.Namespace, epoch: int, val_f1: float, best_val_f1: float) -> bool:
    """Return whether to run the expensive epoch-level validation event pass.

    The default interval is 1, which preserves the historical behavior exactly.
    Larger intervals are useful for broad sweeps: event selection still runs at
    epoch 1, at the final epoch, every N epochs, and whenever validation window
    F1 is a plausible checkpoint candidate.
    """

    if not selection_metric_needs_event(args.selection_metric):
        return False
    interval = max(1, int(args.selection_event_interval))
    if interval <= 1:
        return True
    if epoch in {1, int(args.epochs)} or epoch % interval == 0:
        return True
    if float(val_f1) > float(best_val_f1):
        return True
    margin = args.selection_event_val_f1_margin
    if margin is not None and float(best_val_f1) > -0.5:
        return float(val_f1) >= float(best_val_f1) - float(margin)
    return False


def placeholder_event_metrics() -> dict[str, float]:
    return {
        "event_f1": 0.0,
        "event_precision": 0.0,
        "event_recall": 0.0,
        "event_fp": 0.0,
    }


def complexity_lines(complexity: dict[str, Any]) -> list[str]:
    return [
        "Model Complexity:",
        f"  Trainable parameters: {complexity['trainable_params']}",
        f"  MACs: {complexity['macs']}",
        f"  FLOPs: {complexity['flops']}",
        f"  Profile input shape: {complexity.get('profile_input_shape')}",
    ]


def input_sampling_lines(args: argparse.Namespace, dataset: Any) -> list[str]:
    manifest = dataset.manifest
    source_fs_values = sorted({float(value) for value in manifest["fs"].dropna().unique()}) if "fs" in manifest else []
    source_fs_text = ", ".join(fmt_float(value, digits=2) for value in source_fs_values) if source_fs_values else "unknown"
    return [
        "Input Sampling:",
        f"  manifest/source fs: {source_fs_text} Hz",
        f"  model target_fs: {fmt_float(args.target_fs, digits=2)} Hz",
        f"  loader input shape: {dataset.profile_input_shape(args.num_channels)}",
    ]


def parameter_lines(args: argparse.Namespace) -> list[str]:
    return relevant_parameter_lines(args)


def manifest_summary(dataset_dir: Path) -> list[str]:
    lines = [f"Dataset dir: {dataset_dir}"]
    for split in ["train", "val", "test"]:
        manifest_path = dataset_dir / f"manifest_{split}.csv"
        if not manifest_path.exists():
            lines.append(f"{split.title()} manifest: missing")
            continue
        df = pd.read_csv(manifest_path)
        n_epochs = len(df)
        n_windows = int(df["n_windows"].sum()) if "n_windows" in df else 0
        n_pos_windows = int(df["n_positive_windows"].sum()) if "n_positive_windows" in df else 0
        n_recordings = int(df["recording"].nunique()) if "recording" in df else 0
        mice = ",".join(sorted(df["mouse"].astype(str).unique())) if "mouse" in df and not df.empty else ""
        recordings = ",".join(sorted(df["recording"].astype(str).unique())) if "recording" in df and not df.empty else ""
        first = df.iloc[0] if not df.empty else {}
        overlap_ratio = first.get("positive_overlap_ratio", "") if "positive_overlap_ratio" in df else ""
        effective_overlap = first.get("effective_positive_overlap_seconds", "") if "effective_positive_overlap_seconds" in df else ""
        lines.append(
            f"{split.title()} size = {n_epochs} epochs, {n_windows} windows, "
            f"{n_pos_windows} positive windows, {n_recordings} recordings"
        )
        if (overlap_ratio != "" and pd.notna(overlap_ratio)) or (effective_overlap != "" and pd.notna(effective_overlap)):
            lines.append(f"{split.title()} label threshold = ratio {overlap_ratio}, effective {effective_overlap}s")
        lines.append(f"{split.title()} mice = {mice}")
        lines.append(f"{split.title()} recordings = {recordings}")
    return lines


def fold_data_lines(dataset_dir: Path) -> list[str]:
    lines = ["Data Split:"]
    for split in ["train", "val", "test"]:
        manifest_path = dataset_dir / f"manifest_{split}.csv"
        if not manifest_path.exists():
            lines.append(f"  {split}: missing manifest")
            continue
        df = pd.read_csv(manifest_path)
        lines.append(f"  {split}:")
        if df.empty:
            lines.append("    <empty>")
            continue
        cols = [col for col in ["mouse", "recording", "stage", "session", "has_manual_seizure", "n_manual_events", "source_npy"] if col in df.columns]
        records = df[cols].drop_duplicates().sort_values([col for col in ["mouse", "recording"] if col in cols])
        for _, row in records.iterrows():
            source = Path(str(row["source_npy"])).name if "source_npy" in row else ""
            lines.append(
                "    "
                f"mouse={row.get('mouse', '')} | recording={row.get('recording', '')} | "
                f"stage={row.get('stage', '')} | session={row.get('session', '')} | "
                f"manual_seizure={row.get('has_manual_seizure', '')} | "
                f"manual_events={row.get('n_manual_events', '')} | file={source}"
            )
    return lines


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None, help="YAML config file. CLI arguments override YAML values.")
    pre_args, remaining = pre_parser.parse_known_args()
    defaults = load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Train mouse EEG/EMG seizure detector.", parents=[pre_parser])
    parser.add_argument("--dataset", default="mouse_dataset")
    parser.add_argument("--dataset-config", default=None, help="Dataset registry YAML. Used with --dataset-id.")
    parser.add_argument("--dataset-id", default=None, help="Dataset id in dataset.yml, e.g. fixed_qc_hardneg_a.")
    parser.add_argument("--include-aug", action="store_true", help="Include manifest_train_aug.csv in the training set when present.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--project-name", default="mouse_eegnet_lstm")
    parser.add_argument(
        "--backbone",
        choices=[
            "resnet_short",
            "eegnet",
            "eegnet_window",
            "eegnet_gru",
            "cnn2d_lstm",
            "cnn2d_gru",
            "psd_mlp",
            "psd_cnn",
            "convnext_lite",
            "dsainet_eeg",
            "shallowconvnet",
            "shallowconvnet_gru",
            "deepconvnet",
            "stft_small_cnn",
            "stft_resnet_lite",
            "stft_mobilenet_lite",
            "stft_alexnet_lite",
        ],
        default="eegnet",
    )
    parser.add_argument("--fusion", choices=["concat", "gated"], default="concat")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--class-weight-mode", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--positive-weight-scale", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--selection-metric",
        choices=["val_f1", "val_f1_precision_overcall", "val_window_f1_then_event_f1", "val_event_f1_precision_overcall"],
        default="val_f1",
        help="Metric used to save best.pt. Event-aware selection only uses val predictions, never test.",
    )
    parser.add_argument(
        "--selection-event-interval",
        type=int,
        default=1,
        help="For event-aware selection, run expensive val event selection every N epochs. 1 preserves the old every-epoch behavior.",
    )
    parser.add_argument(
        "--selection-event-val-f1-margin",
        type=float,
        default=None,
        help="Also run event selection when val window F1 is within this margin of the current best val F1.",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--emg-hidden-dim", type=int, default=None, help="Optional separate hidden size for gated EMG recurrent branch.")
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--num-channels", type=int, default=7)
    parser.add_argument("--epoch-seconds", type=float, default=30.0, help="Recorded for reproducibility; dataset manifests define actual slicing.")
    parser.add_argument("--window-seconds", type=float, default=4.0, help="Recorded for reproducibility; dataset manifests define actual slicing.")
    parser.add_argument("--window-step-seconds", type=float, default=1.0, help="Recorded for reproducibility; dataset manifests define actual slicing.")
    parser.add_argument("--target-fs", type=float, default=128.0, help="Downsample model input windows to this sampling rate before batching.")
    parser.add_argument("--cache-mode", choices=["none", "memory"], default="memory", help="Cache transformed dataset items in RAM to reduce CPU/disk stalls.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count. On Windows, memory cache with 0 workers is usually fastest for this small dataset.")
    parser.add_argument("--no-pin-memory", action="store_true", help="Disable DataLoader pin_memory.")
    parser.add_argument("--show-progress", action="store_true", help="Show tqdm progress bars during train epochs.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision for faster screening runs.")
    parser.add_argument("--init-checkpoint", default=None, help="Optional best.pt checkpoint used to initialize/fine-tune the model.")
    parser.add_argument(
        "--freeze-mode",
        choices=["none", "full", "freeze_eegnet", "recurrent_head", "classifier_head", "fusion_head"],
        default="none",
        help="Fine-tuning freeze strategy. 'none' and 'full' both leave every parameter trainable.",
    )
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--emg-feature-dim", type=int, default=32)
    parser.add_argument("--eegnet-temporal-filters", type=int, default=16)
    parser.add_argument("--eegnet-depth-multiplier", type=int, default=2)
    parser.add_argument("--eegnet-separable-filters", type=int, default=32)
    parser.add_argument("--eegnet-temporal-kernel", type=int, default=64)
    parser.add_argument("--cnn2d-eeg-filters", type=int, nargs=3, default=[64, 128, 256])
    parser.add_argument("--cnn2d-emg-filters", type=int, nargs=3, default=[16, 32, 64])
    parser.add_argument("--cnn2d-eeg-kernels", type=int, nargs=3, default=[51, 21, 9])
    parser.add_argument("--cnn2d-emg-kernels", type=int, nargs=3, default=[51, 21, 9])
    parser.add_argument("--cnn2d-eeg-feature-dim", type=int, default=None)
    parser.add_argument("--cnn2d-emg-feature-dim", type=int, default=None)
    parser.add_argument("--shallow-filters", type=int, default=40)
    parser.add_argument("--shallow-temporal-kernel", type=int, default=25)
    parser.add_argument("--shallow-pool-size", type=int, default=75)
    parser.add_argument("--shallow-pool-stride", type=int, default=15)
    parser.add_argument("--shallow-use-eeg-only", action="store_true")
    parser.add_argument("--stft-n-fft", type=int, default=256)
    parser.add_argument("--stft-win-length", type=int, default=20)
    parser.add_argument("--stft-hop-length", type=int, default=10)
    parser.add_argument("--stft-freq-bins", type=int, default=100)
    parser.add_argument("--stft-width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--event-threshold", type=float, default=0.5)
    parser.add_argument("--event-merge-gap", type=float, default=5.0)
    parser.add_argument("--event-min-duration", type=float, default=4.0)
    parser.add_argument("--event-match-overlap", type=float, default=1.0)
    parser.add_argument("--auto-event-threshold", action="store_true", help="After training, choose event threshold/post-processing on val and apply it to test.")
    parser.add_argument("--auto-event-thresholds", type=float, nargs="*", default=[0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
    parser.add_argument("--auto-event-merge-gaps", type=float, nargs="*", default=None)
    parser.add_argument("--auto-event-min-durations", type=float, nargs="*", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--normalization-mode",
        choices=[
            "none",
            "epoch_robust",
            "epoch_zscore",
            "window_robust",
            "window_zscore",
            "global_robust",
            "global_zscore",
        ],
        default="epoch_robust",
        help="Input normalization. global_* modes estimate stats on train manifest only and reuse them for val/test.",
    )
    parser.add_argument("--no-normalize", action="store_true")
    parser.set_defaults(**defaults)
    return parser.parse_args(remaining)


def model_kwargs(args: argparse.Namespace) -> dict:
    return {
        "backbone": args.backbone,
        "n_channels": args.num_channels,
        "n_classes": 2,
        "hidden_dim": args.hidden_dim,
        "emg_hidden_dim": args.emg_hidden_dim,
        "lstm_layers": args.lstm_layers,
        "gru_layers": args.gru_layers,
        "dropout": args.dropout,
        "fusion": args.fusion,
        "feature_dim": args.feature_dim,
        "emg_feature_dim": args.emg_feature_dim,
        "target_fs": args.target_fs,
        "window_seconds": args.window_seconds,
        "eegnet_temporal_filters": args.eegnet_temporal_filters,
        "eegnet_depth_multiplier": args.eegnet_depth_multiplier,
        "eegnet_separable_filters": args.eegnet_separable_filters,
        "eegnet_temporal_kernel": args.eegnet_temporal_kernel,
        "cnn2d_eeg_filters": args.cnn2d_eeg_filters,
        "cnn2d_emg_filters": args.cnn2d_emg_filters,
        "cnn2d_eeg_kernels": args.cnn2d_eeg_kernels,
        "cnn2d_emg_kernels": args.cnn2d_emg_kernels,
        "cnn2d_eeg_feature_dim": args.cnn2d_eeg_feature_dim,
        "cnn2d_emg_feature_dim": args.cnn2d_emg_feature_dim,
        "shallow_filters": args.shallow_filters,
        "shallow_temporal_kernel": args.shallow_temporal_kernel,
        "shallow_pool_size": args.shallow_pool_size,
        "shallow_pool_stride": args.shallow_pool_stride,
        "shallow_use_eeg_only": args.shallow_use_eeg_only,
        "stft_n_fft": args.stft_n_fft,
        "stft_win_length": args.stft_win_length,
        "stft_hop_length": args.stft_hop_length,
        "stft_freq_bins": args.stft_freq_bins,
        "stft_width": args.stft_width,
    }


def load_initial_checkpoint(model: nn.Module, checkpoint_path: str | None, device: torch.device) -> str:
    if not checkpoint_path:
        return "none"
    path = resolve_path(checkpoint_path)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    details = [f"loaded {path}"]
    if missing:
        details.append(f"missing={len(missing)}")
    if unexpected:
        details.append(f"unexpected={len(unexpected)}")
    return ", ".join(details)


def apply_freeze_mode(model: nn.Module, freeze_mode: str) -> list[str]:
    mode = str(freeze_mode or "none")
    if mode in {"none", "full"}:
        for param in model.parameters():
            param.requires_grad = True
        return [f"freeze_mode={mode}: all parameters trainable"]

    for param in model.parameters():
        param.requires_grad = False

    trainable_keywords: tuple[str, ...]
    if mode == "freeze_eegnet":
        trainable_keywords = ("emg_encoder", "head")
    elif mode == "recurrent_head":
        trainable_keywords = ("head",)
    elif mode == "classifier_head":
        trainable_keywords = ("classifier", "gate")
    elif mode == "fusion_head":
        trainable_keywords = ("head.gate", "head.eeg_classifier", "head.emg_classifier", "head.classifier")
    else:
        raise ValueError(f"Unknown freeze_mode={freeze_mode!r}")

    for name, param in model.named_parameters():
        if any(keyword in name for keyword in trainable_keywords):
            param.requires_grad = True

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    frozen = sum(param.numel() for param in model.parameters() if not param.requires_grad)
    return [
        f"freeze_mode={mode}",
        f"trainable_after_freeze={trainable}",
        f"frozen_after_freeze={frozen}",
        "trainable_keywords=" + ",".join(trainable_keywords),
    ]


def main() -> int:
    total_start = time.perf_counter()
    run_started = datetime.now()
    run_timestamp = run_started.strftime("%Y%m%d_%H%M%S")
    args = parse_args()
    set_seed(args.seed)

    dataset_dir = resolve_dataset_dir(args.dataset_config, args.dataset_id, fallback=args.dataset)
    args.dataset = str(dataset_dir)
    results_dir = resolve_path(args.results) / args.project_name
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "run_config.json", vars(args))
    jsonl_path = results_dir / "log.jsonl"
    text_log_path = resolve_path(args.results) / f"{args.project_name}_{run_timestamp}.log"
    latest_text_log_path = resolve_path(args.results) / f"{args.project_name}_latest.log"
    for log_path in [jsonl_path, latest_text_log_path]:
        if log_path.exists():
            log_path.unlink()

    device = get_device(args.cpu)
    if args.no_normalize:
        args.normalization_mode = "none"
    normalize = args.normalization_mode != "none"
    dataloader_start = time.perf_counter()
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_loaders(
        dataset_dir,
        batch_size=args.batch_size,
        normalize=normalize,
        normalization_mode=args.normalization_mode,
        expected_channels=args.num_channels,
        include_aug=args.include_aug,
        target_fs=args.target_fs,
        cache_mode=args.cache_mode,
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
    )
    train_eval_loader_kwargs = {
        "num_workers": int(args.num_workers),
        "pin_memory": not args.no_pin_memory,
        "persistent_workers": bool(args.num_workers > 0),
    }
    if int(args.num_workers) > 0:
        train_eval_loader_kwargs["prefetch_factor"] = 2
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, **train_eval_loader_kwargs)
    prediction_batch_size = int(args.batch_size)
    if device.type == "cuda":
        prediction_batch_size = min(prediction_batch_size, 4)
    prediction_loader_kwargs = {
        "num_workers": int(args.num_workers),
        "pin_memory": not args.no_pin_memory,
        "persistent_workers": bool(args.num_workers > 0),
    }
    if int(args.num_workers) > 0:
        prediction_loader_kwargs["prefetch_factor"] = 2
    train_prediction_loader = DataLoader(train_dataset, batch_size=prediction_batch_size, shuffle=False, **prediction_loader_kwargs)
    val_prediction_loader = DataLoader(val_dataset, batch_size=prediction_batch_size, shuffle=False, **prediction_loader_kwargs)
    test_prediction_loader = DataLoader(test_dataset, batch_size=prediction_batch_size, shuffle=False, **prediction_loader_kwargs)
    dataloader_seconds = time.perf_counter() - dataloader_start

    model_start = time.perf_counter()
    model = build_mouse_model(**model_kwargs(args)).to(device)
    init_checkpoint_status = load_initial_checkpoint(model, args.init_checkpoint, device=device)
    freeze_lines = apply_freeze_mode(model, args.freeze_mode)
    complexity = profile_model(model, n_channels=args.num_channels, device=device, input_shape=train_dataset.profile_input_shape(args.num_channels))
    trainable_params = int(complexity["trainable_params"])
    model_profile_seconds = time.perf_counter() - model_start

    optimizer_start = time.perf_counter()
    class_weights = compute_class_weights(
        train_dataset,
        device,
        mode=args.class_weight_mode,
        positive_scale=args.positive_weight_scale,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(args.label_smoothing))
    trainable_parameters = [param for param in model.parameters() if param.requires_grad]
    if not trainable_parameters:
        raise ValueError(f"freeze_mode={args.freeze_mode!r} left no trainable parameters")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)
    use_amp = bool(args.amp and device.type == "cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except TypeError:  # pragma: no cover - older PyTorch compatibility.
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    optimizer_seconds = time.perf_counter() - optimizer_start

    log_jsonl(jsonl_path, {"event": "run_start", "config": vars(args), **complexity})
    write_lines(
        [text_log_path, latest_text_log_path],
        [
            f"========== Single Training Run | {args.project_name} ==========",
            f"Run timestamp: {run_timestamp}",
            f"Started: {run_started.isoformat(timespec='seconds')}",
            f"Output dir: {results_dir}",
            f"Log file: {text_log_path}",
            f"Device: {device}",
            f"Initial checkpoint: {init_checkpoint_status}",
            *freeze_lines,
            *complexity_lines(complexity),
            *input_sampling_lines(args, train_dataset),
            *manifest_timing_lines(dataset_dir),
            *config_timing_warning_lines(vars(args), dataset_dir),
            *parameter_lines(args),
            *manifest_summary(dataset_dir),
            *fold_data_lines(dataset_dir),
            "Initial Timing:",
            f"  dataloader/build_loaders: {format_seconds(dataloader_seconds)}",
            f"  model/profile: {format_seconds(model_profile_seconds)}",
            f"  class_weights/optimizer: {format_seconds(optimizer_seconds)}",
            "========== Start Training ==========",
        ],
    )
    best_score = -1e18
    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    timing_totals = {
        "dataloader_seconds": dataloader_seconds,
        "model_profile_seconds": model_profile_seconds,
        "optimizer_seconds": optimizer_seconds,
        "train_epoch_seconds": 0.0,
        "val_epoch_seconds": 0.0,
        "test_epoch_seconds": 0.0,
        "event_selection_seconds": 0.0,
        "checkpoint_save_seconds": 0.0,
        "final_val_eval_seconds": 0.0,
        "final_test_eval_seconds": 0.0,
        "prediction_seconds": 0.0,
        "event_eval_seconds": 0.0,
    }
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_start = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            desc="train",
            show_progress=args.show_progress,
            use_amp=use_amp,
            scaler=scaler,
        )
        train_seconds = time.perf_counter() - train_start
        val_start = time.perf_counter()
        val_metrics = run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
        val_seconds = time.perf_counter() - val_start
        test_start = time.perf_counter()
        epoch_test_metrics = run_epoch(model, test_loader, criterion, device, use_amp=use_amp)
        test_seconds = time.perf_counter() - test_start
        val_event_metrics_for_selection = None
        event_metrics_for_score = None
        event_selection_seconds = 0.0
        run_event_selection = should_run_epoch_event_selection(args, epoch, val_metrics.f1, best_val_f1)
        if run_event_selection:
            event_selection_start = time.perf_counter()
            val_predictions_for_selection = predict_to_dataframe(model, val_dataset, val_loader, device)
            val_event_metrics_for_selection = evaluate_events(
                dataset_dir,
                val_predictions_for_selection,
                "val",
                output_dir=None,
                threshold=args.event_threshold,
                merge_gap=args.event_merge_gap,
                min_duration=args.event_min_duration,
                match_overlap=args.event_match_overlap,
            )
            event_selection_seconds = time.perf_counter() - event_selection_start
            event_metrics_for_score = val_event_metrics_for_selection
        elif selection_metric_needs_event(args.selection_metric):
            event_metrics_for_score = placeholder_event_metrics()
        epoch_seconds = time.perf_counter() - epoch_start
        timing_totals["train_epoch_seconds"] += train_seconds
        timing_totals["val_epoch_seconds"] += val_seconds
        timing_totals["test_epoch_seconds"] += test_seconds
        timing_totals["event_selection_seconds"] += event_selection_seconds
        row = {
            "epoch": epoch,
            "trainable_params": trainable_params,
            "macs": complexity["macs"],
            "flops": complexity["flops"],
            "epoch_seconds": epoch_seconds,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "test_seconds": test_seconds,
            "event_selection_seconds": event_selection_seconds,
            **prefix_metrics("train", train_metrics),
            **prefix_metrics("val", val_metrics),
            **prefix_metrics("test", epoch_test_metrics),
        }
        row["selection_event_evaluated"] = bool(val_event_metrics_for_selection is not None)
        if val_event_metrics_for_selection is not None:
            row.update({f"val_event_{key}": value for key, value in val_event_metrics_for_selection.items() if isinstance(value, (int, float, str))})
        row["selection_metric"] = args.selection_metric
        row["selection_score"] = checkpoint_score(val_metrics, args.selection_metric, event_metrics_for_score)
        history.append(row)
        log_jsonl(jsonl_path, {"event": "epoch", **row})
        if row["selection_score"] > best_score:
            best_score = float(row["selection_score"])
            best_val_f1 = val_metrics.f1
            best_epoch = epoch
            checkpoint_start = time.perf_counter()
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "selection_metric": args.selection_metric,
                    "selection_score": best_score,
                    "val_metrics": asdict(val_metrics),
                    "val_event_metrics": val_event_metrics_for_selection,
                    "selection_event_evaluated": bool(val_event_metrics_for_selection is not None),
                    **complexity,
                },
                results_dir / "best.pt",
            )
            checkpoint_seconds = time.perf_counter() - checkpoint_start
            timing_totals["checkpoint_save_seconds"] += checkpoint_seconds
            write_lines(
                [text_log_path, latest_text_log_path],
                (
                    f"Valid {args.selection_metric}-Selected: Best Epoch {epoch}/{args.epochs} | "
                    f"score: {fmt_float(best_score)} | val_f1: {fmt_float(best_val_f1)}"
                    + (
                        f" | val_event_f1: {fmt_float(val_event_metrics_for_selection.get('event_f1'))} "
                        f"| val_event_fp: {fmt_int(val_event_metrics_for_selection.get('event_fp'))}"
                        if val_event_metrics_for_selection is not None
                        else ""
                    )
                ),
            )
        write_lines(
            [text_log_path, latest_text_log_path],
            (
                f"Epoch {epoch}/{args.epochs} | "
                f"{format_metric_block('train', train_metrics)} | "
                f"{format_metric_block('valid', val_metrics)} | "
                f"{format_metric_block('test', epoch_test_metrics)} | "
                f"Time[train={format_seconds(train_seconds)}, val={format_seconds(val_seconds)}, "
                f"test={format_seconds(test_seconds)}, event_select={format_seconds(event_selection_seconds)}, "
                f"total={format_seconds(epoch_seconds)}]"
            ),
        )

    pd.DataFrame(history).to_csv(results_dir / "history.csv", index=False)
    checkpoint = torch.load(results_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    final_train_start = time.perf_counter()
    train_metrics = run_epoch(model, train_eval_loader, criterion, device, use_amp=use_amp)
    final_train_seconds = time.perf_counter() - final_train_start
    timing_totals["final_train_eval_seconds"] = final_train_seconds
    write_json(results_dir / "train_metrics.json", asdict(train_metrics))

    final_val_start = time.perf_counter()
    val_metrics = run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
    final_val_seconds = time.perf_counter() - final_val_start
    timing_totals["final_val_eval_seconds"] = final_val_seconds
    write_json(results_dir / "val_metrics.json", asdict(val_metrics))

    final_test_start = time.perf_counter()
    test_metrics = run_epoch(model, test_loader, criterion, device, use_amp=use_amp)
    final_test_seconds = time.perf_counter() - final_test_start
    timing_totals["final_test_eval_seconds"] = final_test_seconds
    write_json(results_dir / "test_metrics.json", asdict(test_metrics))

    if device.type == "cuda":
        torch.cuda.empty_cache()
    prediction_start = time.perf_counter()
    train_predictions = predict_to_dataframe(model, train_dataset, train_prediction_loader, device)
    val_predictions = predict_to_dataframe(model, val_dataset, val_prediction_loader, device)
    predictions = predict_to_dataframe(model, test_dataset, test_prediction_loader, device)
    prediction_seconds = time.perf_counter() - prediction_start
    timing_totals["prediction_seconds"] = prediction_seconds
    train_predictions.to_csv(results_dir / "predictions_train.csv", index=False)
    val_predictions.to_csv(results_dir / "predictions_val.csv", index=False)
    predictions.to_csv(results_dir / "predictions_test.csv", index=False)
    event_eval_start = time.perf_counter()
    selected_event_settings = {
        "threshold": float(args.event_threshold),
        "merge_gap": float(args.event_merge_gap),
        "min_duration": float(args.event_min_duration),
        "match_overlap": float(args.event_match_overlap),
        "source": "fixed_config",
    }
    val_event_selection_metrics = None
    if bool(args.auto_event_threshold):
        thresholds = as_float_list(args.auto_event_thresholds, [args.event_threshold])
        merge_gaps = as_float_list(args.auto_event_merge_gaps, [args.event_merge_gap])
        min_durations = as_float_list(args.auto_event_min_durations, [args.event_min_duration])
        best_settings, val_event_selection_metrics, sweep = choose_val_event_settings(
            dataset_dir,
            val_predictions,
            thresholds=thresholds,
            merge_gaps=merge_gaps,
            min_durations=min_durations,
            match_overlap=float(args.event_match_overlap),
        )
        selected_event_settings = {**best_settings, "source": "val_auto"}
        sweep.to_csv(results_dir / "event_threshold_sweep_val.csv", index=False)
        write_json(results_dir / "selected_event_settings.json", selected_event_settings)
    val_event_metrics = evaluate_events(
        dataset_dir,
        val_predictions,
        "val",
        output_dir=results_dir / "event_val",
        threshold=float(selected_event_settings["threshold"]),
        merge_gap=float(selected_event_settings["merge_gap"]),
        min_duration=float(selected_event_settings["min_duration"]),
        match_overlap=float(selected_event_settings["match_overlap"]),
    )
    event_metrics = evaluate_events(
        dataset_dir,
        predictions,
        "test",
        output_dir=results_dir / "event_test",
        threshold=float(selected_event_settings["threshold"]),
        merge_gap=float(selected_event_settings["merge_gap"]),
        min_duration=float(selected_event_settings["min_duration"]),
        match_overlap=float(selected_event_settings["match_overlap"]),
    )
    train_event_metrics = evaluate_events(
        dataset_dir,
        train_predictions,
        "train",
        output_dir=results_dir / "event_train",
        threshold=float(selected_event_settings["threshold"]),
        merge_gap=float(selected_event_settings["merge_gap"]),
        min_duration=float(selected_event_settings["min_duration"]),
        match_overlap=float(selected_event_settings["match_overlap"]),
    )
    event_eval_seconds = time.perf_counter() - event_eval_start
    timing_totals["event_eval_seconds"] = event_eval_seconds
    timing_totals["total_seconds"] = time.perf_counter() - total_start
    final_summary = {
        "complexity": complexity,
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_selection_score": best_score,
        "best_val_f1": best_val_f1,
        "window_train": asdict(train_metrics),
        "window_val": asdict(val_metrics),
        "window_test": asdict(test_metrics),
        "event_train": train_event_metrics,
        "event_val": val_event_metrics,
        "event_test": event_metrics,
        "selected_event_settings": selected_event_settings,
        "val_event_selection_metrics": val_event_selection_metrics,
        "timing_seconds": timing_totals,
    }
    write_json(results_dir / "final_summary.json", final_summary)
    log_jsonl(jsonl_path, {"event": "run_complete", **final_summary})
    summary_lines = [
        "========== Training Summary ==========",
        (
            f"Best checkpoint: epoch {best_epoch}/{args.epochs}, "
            f"{args.selection_metric}={fmt_float(best_score)}, val_f1={fmt_float(best_val_f1)}"
        ),
        *complexity_lines(complexity),
        (
            "Selected Event Settings: "
            f"source={selected_event_settings['source']}, "
            f"threshold={fmt_float(selected_event_settings['threshold'])}, "
            f"merge_gap={fmt_float(selected_event_settings['merge_gap'])}s, "
            f"min_duration={fmt_float(selected_event_settings['min_duration'])}s, "
            f"match_overlap={fmt_float(selected_event_settings['match_overlap'])}s"
        ),
        format_metric_block("train Window", train_metrics),
        format_event_block("train Event", train_event_metrics),
        format_metric_block("val Window", val_metrics),
        format_event_block("val Event", val_event_metrics),
        format_metric_block("test Window", test_metrics),
        format_event_block("test Event", event_metrics),
        "Timing Summary:",
    ]
    for key, seconds in timing_totals.items():
        summary_lines.append(f"  {key}: {format_seconds(seconds)}")
    run_finished = datetime.now()
    summary_lines.append(f"Run timestamp: {run_timestamp}")
    summary_lines.append(f"Started: {run_started.isoformat(timespec='seconds')}")
    summary_lines.append(f"Finished: {run_finished.isoformat(timespec='seconds')}")
    summary_lines.append(f"Human-readable log: {text_log_path}")
    write_lines([text_log_path, latest_text_log_path], summary_lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


