#!/usr/bin/env python3
"""Evaluate seizure predictions with realtime-compatible event metrics.

Preferred use for existing experiments:

    python test/evaluate_online_realtime.py \
      --predictions path/to/predictions_test.csv \
      --val-predictions path/to/predictions_val.csv \
      --output-dir path/to/realtime_eval/test

If predictions are not available, pass --dataset and --checkpoint to generate
them first. Threshold selection is always based on validation window F1 when
--val-predictions is supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_mouse_model  # noqa: E402
from utils.config import load_yaml_config, resolve_dataset_dir, resolve_path  # noqa: E402
from utils.dataset import MouseSliceDataset  # noqa: E402
from utils.online_event_eval import choose_threshold_by_window_f1, evaluate_online_events  # noqa: E402
from utils.training import get_device, predict_to_dataframe  # noqa: E402


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    defaults = load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Realtime-compatible seizure metrics.", parents=[pre_parser])
    parser.add_argument("--predictions", default=None, help="Existing predictions CSV to evaluate.")
    parser.add_argument("--val-predictions", default=None, help="Validation predictions CSV used to choose threshold by window F1.")
    parser.add_argument("--threshold", type=float, default=None, help="Fixed decision threshold. Overrides --val-predictions selection.")
    parser.add_argument("--threshold-grid", type=float, nargs="*", default=None)
    parser.add_argument("--dataset", default=None, help="Dataset directory used when predictions need to be generated.")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=64)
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


def generate_predictions(args: argparse.Namespace, threshold: float) -> pd.DataFrame:
    if not args.dataset or not args.checkpoint:
        raise ValueError("--dataset and --checkpoint are required when --predictions is not supplied")
    dataset_dir = resolve_dataset_dir(args.dataset_config, args.dataset_id, fallback=args.dataset)
    checkpoint_path = resolve_path(args.checkpoint)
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
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    return predict_to_dataframe(model, dataset, loader, device, threshold=threshold)


def main() -> int:
    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold_source = "fixed"
    if args.threshold is not None:
        threshold = float(args.threshold)
        threshold_metrics = None
    elif args.val_predictions:
        val_predictions = pd.read_csv(resolve_path(args.val_predictions))
        grid = args.threshold_grid if args.threshold_grid else np.round(np.arange(0.05, 0.951, 0.01), 4)
        threshold, threshold_metrics, sweep = choose_threshold_by_window_f1(val_predictions, grid)
        threshold_source = "val_window_f1"
        sweep.to_csv(output_dir / "threshold_sweep_val_window_f1.csv", index=False)
    else:
        threshold = 0.5
        threshold_metrics = None
        threshold_source = "default_0.5"

    if args.predictions:
        predictions = pd.read_csv(resolve_path(args.predictions))
    else:
        predictions = generate_predictions(args, threshold)
    predictions["prediction"] = (pd.to_numeric(predictions["probability"], errors="coerce").fillna(0.0) >= threshold).astype(int)

    metrics = evaluate_online_events(predictions, threshold=threshold, output_dir=output_dir)
    metrics.update(
        {
            "threshold_source": threshold_source,
            "val_threshold_metrics": threshold_metrics,
            "predictions": str(resolve_path(args.predictions)) if args.predictions else "generated",
            "split": args.split,
        }
    )
    predictions.to_csv(output_dir / f"predictions_{args.split}.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

