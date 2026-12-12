#!/usr/bin/env python3
# Usage examples:
#   python test/mouse_seiz_test.py --dataset mouse_dataset/npz-5cv/fold_00 --predictions results/eegnet_fold00/predictions_test.csv --split test
#   python test/mouse_seiz_test.py --predictions results/mouse_eegnet_lstm/predictions_test.csv --threshold 0.5 --merge-gap 5
"""Event-level seizure evaluation for mouse EEG window predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_yaml_config, resolve_dataset_dir, resolve_path
from utils.event_eval import evaluate_events


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None, help="YAML config file. CLI arguments override YAML values.")
    pre_args, remaining = pre_parser.parse_known_args()
    defaults = load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Event-level seizure evaluation for mouse EEG predictions.", parents=[pre_parser])
    parser.add_argument("--dataset", default="mouse_dataset")
    parser.add_argument("--dataset-config", default=None, help="Dataset registry YAML. Used with --dataset-id.")
    parser.add_argument("--dataset-id", default=None, help="Dataset id in dataset.yml.")
    parser.add_argument("--predictions", default="results/mouse_eegnet_lstm/predictions_test.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--merge-gap", type=float, default=5.0)
    parser.add_argument("--min-duration", type=float, default=4.0)
    parser.add_argument("--match-overlap", type=float, default=1.0)
    parser.set_defaults(**defaults)
    return parser.parse_args(remaining)


def main() -> int:
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.dataset_config, args.dataset_id, fallback=args.dataset)
    pred_path = resolve_path(args.predictions)
    output_dir = resolve_path(args.output) if args.output else pred_path.parent / f"event_{args.split}"
    predictions = pd.read_csv(pred_path)
    metrics = evaluate_events(
        dataset_dir,
        predictions,
        split=args.split,
        output_dir=output_dir,
        threshold=args.threshold,
        merge_gap=args.merge_gap,
        min_duration=args.min_duration,
        match_overlap=args.match_overlap,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
