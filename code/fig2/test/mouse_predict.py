#!/usr/bin/env python3
# Usage examples:
#   python test/mouse_predict.py --dataset mouse_dataset/npz-5cv/fold_00 --checkpoint results/eegnet_fold00/best.pt --split test
#   python test/mouse_predict.py --config mouse_train_eegnet.yml --checkpoint results/mouse_eegnet_lstm/best.pt --output results/predictions_test.csv
"""Predict seizure windows for a sliced mouse dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_mouse_model
from utils.config import load_yaml_config, resolve_dataset_dir, resolve_path
from utils.training import build_loaders, get_device, predict_to_dataframe


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None, help="YAML config file. CLI arguments override YAML values.")
    pre_args, remaining = pre_parser.parse_known_args()
    defaults = load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Predict seizure windows for mouse EEG/EMG slices.", parents=[pre_parser])
    parser.add_argument("--dataset", default="mouse_dataset")
    parser.add_argument("--dataset-config", default=None, help="Dataset registry YAML. Used with --dataset-id.")
    parser.add_argument("--dataset-id", default=None, help="Dataset id in dataset.yml.")
    parser.add_argument("--checkpoint", default="results/mouse_eegnet_lstm/best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    parser.set_defaults(**defaults)
    return parser.parse_args(remaining)


def model_kwargs_from_checkpoint(args: dict) -> dict:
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
        "target_fs": float(args.get("target_fs", 128.0)),
        "window_seconds": float(args.get("window_seconds", 4.0)),
        "feature_dim": int(args.get("feature_dim", 128)),
        "emg_feature_dim": int(args.get("emg_feature_dim", 32)),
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
    }


def main() -> int:
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.dataset_config, args.dataset_id, fallback=args.dataset)
    checkpoint_path = resolve_path(args.checkpoint)
    output_path = resolve_path(args.output) if args.output else checkpoint_path.parent / f"predictions_{args.split}.csv"

    device = get_device(args.cpu)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    model = build_mouse_model(**model_kwargs_from_checkpoint(ckpt_args)).to(device)
    model.load_state_dict(checkpoint["model"])

    normalization_mode = str(ckpt_args.get("normalization_mode", "epoch_robust"))
    if bool(ckpt_args.get("no_normalize", False)):
        normalization_mode = "none"
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_loaders(
        dataset_dir,
        batch_size=args.batch_size,
        normalize=normalization_mode != "none",
        normalization_mode=normalization_mode,
        expected_channels=int(ckpt_args.get("num_channels", 7)),
        include_aug=bool(ckpt_args.get("include_aug", False)),
        target_fs=float(ckpt_args.get("target_fs", 128.0)),
        cache_mode=str(ckpt_args.get("cache_mode", "memory")),
        num_workers=0,
        pin_memory=True,
    )
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    datasets = {"train": train_dataset, "val": val_dataset, "test": test_dataset}
    loaders = {"train": train_eval_loader, "val": val_loader, "test": test_loader}
    dataset = datasets[args.split]
    loader = loaders[args.split]
    predictions = predict_to_dataframe(model, dataset, loader, device, threshold=args.threshold)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
