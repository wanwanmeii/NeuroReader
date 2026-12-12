#!/usr/bin/env python3
# Usage:
#   python test/evaluate_split.py --config configs/benchmark_snapshot/main_shallowconvnet_gru_seed2026.yml --dataset ../../data/fig2/derived_datasets/core_hard_future --checkpoint result/fig2/main_benchmark/rerun/shallowconvnet_gru/seed_777/best.pt --split test --threshold 0.85 --output-dir result/fig2/main_benchmark/evaluation

"""Evaluate one split, including evaluation-only datasets.

Unlike test/mouse_predict.py, this entrypoint does not require train/val
manifests to exist. It is intended for all-data QC datasets that only contain
manifest_test.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_mouse_model  # noqa: E402
from utils.config import load_yaml_config, resolve_dataset_dir, resolve_path  # noqa: E402
from utils.dataset import MouseSliceDataset  # noqa: E402
from utils.event_eval import evaluate_events  # noqa: E402
from utils.metrics import metrics_from_counts  # noqa: E402
from utils.training import get_device, predict_to_dataframe  # noqa: E402


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    defaults = load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Evaluate a single mouse EEG/EMG dataset split.", parents=[pre_parser])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--event-threshold", type=float, default=None)
    parser.add_argument("--event-merge-gap", type=float, default=None)
    parser.add_argument("--event-min-duration", type=float, default=None)
    parser.add_argument("--event-match-overlap", type=float, default=None)
    parser.add_argument(
        "--selected-event-settings",
        default=None,
        help="Optional selected_event_settings.json. Defaults to checkpoint parent when present.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.set_defaults(**defaults)
    return parser.parse_args(remaining)


def model_kwargs(args: dict) -> dict:
    return {
        "backbone": args.get("backbone", "eegnet"),
        "n_channels": int(args.get("num_channels", 7)),
        "n_classes": 2,
        "hidden_dim": int(args.get("hidden_dim", 128)),
        "emg_hidden_dim": args.get("emg_hidden_dim"),
        "lstm_layers": int(args.get("lstm_layers", 1)),
        "gru_layers": int(args.get("gru_layers", 1)),
        "dropout": float(args.get("dropout", 0.1)),
        "fusion": args.get("fusion", "concat"),
        "feature_dim": int(args.get("feature_dim", 128)),
        "emg_feature_dim": int(args.get("emg_feature_dim", 32)),
        "target_fs": float(args.get("target_fs", 128.0)),
        "window_seconds": float(args.get("window_seconds", 4.0)),
        "eegnet_temporal_filters": int(args.get("eegnet_temporal_filters", 16)),
        "eegnet_depth_multiplier": int(args.get("eegnet_depth_multiplier", 2)),
        "eegnet_separable_filters": int(args.get("eegnet_separable_filters", 32)),
        "eegnet_temporal_kernel": int(args.get("eegnet_temporal_kernel", 64)),
        "cnn2d_eeg_filters": args.get("cnn2d_eeg_filters", [64, 128, 256]),
        "cnn2d_emg_filters": args.get("cnn2d_emg_filters", [16, 32, 64]),
        "cnn2d_eeg_kernels": args.get("cnn2d_eeg_kernels", [51, 21, 9]),
        "cnn2d_emg_kernels": args.get("cnn2d_emg_kernels", [51, 21, 9]),
        "cnn2d_eeg_feature_dim": args.get("cnn2d_eeg_feature_dim"),
        "cnn2d_emg_feature_dim": args.get("cnn2d_emg_feature_dim"),
        "shallow_filters": int(args.get("shallow_filters", 40)),
        "shallow_temporal_kernel": int(args.get("shallow_temporal_kernel", 25)),
        "shallow_pool_size": int(args.get("shallow_pool_size", 75)),
        "shallow_pool_stride": int(args.get("shallow_pool_stride", 15)),
        "shallow_use_eeg_only": bool(args.get("shallow_use_eeg_only", False)),
        "stft_n_fft": int(args.get("stft_n_fft", 256)),
        "stft_win_length": int(args.get("stft_win_length", 20)),
        "stft_hop_length": int(args.get("stft_hop_length", 10)),
        "stft_freq_bins": int(args.get("stft_freq_bins", 100)),
        "stft_width": int(args.get("stft_width", 32)),
    }


def window_metrics(predictions) -> dict:
    target = predictions["target"].astype(int)
    pred = predictions["prediction"].astype(int)
    tp = int(((pred == 1) & (target == 1)).sum())
    fp = int(((pred == 1) & (target == 0)).sum())
    tn = int(((pred == 0) & (target == 0)).sum())
    fn = int(((pred == 0) & (target == 1)).sum())
    metrics = metrics_from_counts(0.0, int(len(predictions)), tp=tp, fp=fp, tn=tn, fn=fn)
    return metrics.__dict__


def load_event_settings(args: argparse.Namespace, checkpoint_path: Path) -> dict:
    settings_path = Path(args.selected_event_settings) if args.selected_event_settings else checkpoint_path.parent / "selected_event_settings.json"
    settings = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    return {
        "threshold": float(args.event_threshold if args.event_threshold is not None else settings.get("threshold", args.threshold)),
        "merge_gap": float(args.event_merge_gap if args.event_merge_gap is not None else settings.get("merge_gap", 5.0)),
        "min_duration": float(args.event_min_duration if args.event_min_duration is not None else settings.get("min_duration", 4.0)),
        "match_overlap": float(args.event_match_overlap if args.event_match_overlap is not None else settings.get("match_overlap", 1.0)),
        "source": str(settings_path) if settings_path.exists() else "cli/default",
    }


def main() -> int:
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.dataset_config, args.dataset_id, fallback=args.dataset)
    checkpoint_path = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.cpu)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    model = build_mouse_model(**model_kwargs(ckpt_args)).to(device)
    model.load_state_dict(checkpoint["model"])

    normalization_mode = str(ckpt_args.get("normalization_mode", "epoch_robust"))
    if bool(ckpt_args.get("no_normalize", False)):
        normalization_mode = "none"
    dataset = MouseSliceDataset(
        dataset_dir,
        f"manifest_{args.split}.csv",
        normalize=normalization_mode != "none",
        normalization_mode=normalization_mode,
        expected_channels=int(ckpt_args.get("num_channels", 7)),
        target_fs=float(ckpt_args.get("target_fs", 128.0)),
        cache_mode=str(ckpt_args.get("cache_mode", "memory")),
    )
    event_settings = load_event_settings(args, checkpoint_path)
    decision_threshold = float(args.threshold if args.threshold is not None else event_settings["threshold"])
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0, pin_memory=True)
    predictions = predict_to_dataframe(model, dataset, loader, device, threshold=decision_threshold)
    event_metrics = evaluate_events(
        dataset_dir,
        predictions,
        args.split,
        output_dir=output_dir,
        threshold=float(event_settings["threshold"]),
        merge_gap=float(event_settings["merge_gap"]),
        min_duration=float(event_settings["min_duration"]),
        match_overlap=float(event_settings["match_overlap"]),
    )
    metrics = {
        "dataset": str(dataset_dir),
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "threshold": decision_threshold,
        "event_settings": event_settings,
        "n_epochs": int(len(dataset)),
        "n_windows": int(len(predictions)),
        **window_metrics(predictions),
        **event_metrics,
    }

    predictions.to_csv(output_dir / f"predictions_{args.split}.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
