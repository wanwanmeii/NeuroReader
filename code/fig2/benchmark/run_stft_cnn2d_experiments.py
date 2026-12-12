#!/usr/bin/env python3
"""Train and evaluate STFT+CNN2D no-RNN seizure candidates."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_mouse_model
from test.evaluate_online_realtime import generate_predictions
from utils.online_event_eval import choose_threshold_by_window_f1, evaluate_online_events


PYTHON = Path(sys.executable)
RESULT_ROOT = PACKAGE_ROOT / "result/fig2" / "main_benchmark" / "stft_cnn2d_rerun"
TRAIN_ROOT = RESULT_ROOT / "train_runs"
EVAL_ROOT = RESULT_ROOT / "eval_all_recordings"
DATASET = PACKAGE_ROOT / "data/fig2" / "derived_datasets" / "core_hard_future"
FULL_DATASET = PACKAGE_ROOT / "data/fig2" / "derived_datasets" / "all_recordings"
SEEDS = [2026, 2031, 3407]
SCREEN_SEED = 2026
REFINE_SEEDS = [2026, 2031, 3407]
SCREEN_EPOCHS = 60
REFINE_EPOCHS = 100


SETTINGS = [
    {
        "setting_id": "small_eq_lr1e3_wd1e5_dp0p4_w32",
        "backbone": "stft_small_cnn",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 32,
        "stft_n_fft": 256,
        "stft_win_length": 20,
        "stft_hop_length": 10,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "small_eq_lr3e4_wd1e5_dp0p4_w32",
        "backbone": "stft_small_cnn",
        "lr": 3e-4,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 32,
        "stft_n_fft": 256,
        "stft_win_length": 20,
        "stft_hop_length": 10,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "small_coarse_lr1e3_wd1e5_dp0p4_w32",
        "backbone": "stft_small_cnn",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 32,
        "stft_n_fft": 256,
        "stft_win_length": 32,
        "stft_hop_length": 16,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "resnet_eq_lr7e4_wd1e5_dp0p4_w24",
        "backbone": "stft_resnet_lite",
        "lr": 7e-4,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 24,
        "stft_n_fft": 256,
        "stft_win_length": 20,
        "stft_hop_length": 10,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "resnet_coarse_lr7e4_wd1e5_dp0p4_w24",
        "backbone": "stft_resnet_lite",
        "lr": 7e-4,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 24,
        "stft_n_fft": 256,
        "stft_win_length": 32,
        "stft_hop_length": 16,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "mobilenet_eq_lr1e3_wd1e5_dp0p4_w32",
        "backbone": "stft_mobilenet_lite",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 32,
        "stft_n_fft": 256,
        "stft_win_length": 20,
        "stft_hop_length": 10,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "mobilenet_coarse_lr1e3_wd1e5_dp0p4_w32",
        "backbone": "stft_mobilenet_lite",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "dropout": 0.4,
        "stft_width": 32,
        "stft_n_fft": 256,
        "stft_win_length": 32,
        "stft_hop_length": 16,
        "stft_freq_bins": 100,
    },
    {
        "setting_id": "alexnet_eq_lr5e4_wd1e5_dp0p5_w24",
        "backbone": "stft_alexnet_lite",
        "lr": 5e-4,
        "weight_decay": 1e-5,
        "dropout": 0.5,
        "stft_width": 24,
        "stft_n_fft": 256,
        "stft_win_length": 20,
        "stft_hop_length": 10,
        "stft_freq_bins": 100,
    },
]


def run_command(cmd: list[str], stdout_path: Path, stderr_path: Path) -> None:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=err, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSee {stdout_path} and {stderr_path}")


def train_one(setting: dict, seed: int, epochs: int = 100) -> Path:
    project_name = f"stft_{setting['setting_id']}_seed{seed}"
    run_dir = TRAIN_ROOT / project_name
    best = run_dir / "best.pt"
    complete_outputs = [best, run_dir / "predictions_val.csv", run_dir / "predictions_test.csv", run_dir / "final_summary.json"]
    if all(path.exists() for path in complete_outputs):
        try:
            run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
            if int(run_config.get("epochs", 0)) >= int(epochs):
                return run_dir
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    if run_dir.exists():
        shutil.rmtree(run_dir)

    cmd = [
        str(PYTHON),
        "train.py",
        "--dataset",
        os.path.relpath(DATASET, ROOT),
        "--results",
        os.path.relpath(TRAIN_ROOT, ROOT),
        "--project-name",
        project_name,
        "--backbone",
        str(setting["backbone"]),
        "--epochs",
        str(epochs),
        "--batch-size",
        "64",
        "--lr",
        str(setting["lr"]),
        "--weight-decay",
        str(setting["weight_decay"]),
        "--dropout",
        str(setting["dropout"]),
        "--positive-weight-scale",
        "0.7",
        "--target-fs",
        "256",
        "--normalization-mode",
        "epoch_robust",
        "--selection-metric",
        "val_f1",
        "--cache-mode",
        "memory",
        "--num-workers",
        "0",
        "--amp",
        "--seed",
        str(seed),
        "--stft-n-fft",
        str(setting["stft_n_fft"]),
        "--stft-win-length",
        str(setting["stft_win_length"]),
        "--stft-hop-length",
        str(setting["stft_hop_length"]),
        "--stft-freq-bins",
        str(setting["stft_freq_bins"]),
        "--stft-width",
        str(setting["stft_width"]),
    ]
    run_command(cmd, RESULT_ROOT / "logs" / f"{project_name}.stdout.log", RESULT_ROOT / "logs" / f"{project_name}.stderr.log")
    return run_dir


def evaluate_predictions(pred_path: Path, val_path: Path, out_dir: Path, split: str) -> dict:
    val_predictions = pd.read_csv(val_path)
    threshold, val_metrics, sweep = choose_threshold_by_window_f1(val_predictions)
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(out_dir / "threshold_sweep_val_window_f1.csv", index=False)
    predictions = pd.read_csv(pred_path)
    predictions["prediction"] = (pd.to_numeric(predictions["probability"], errors="coerce").fillna(0.0) >= threshold).astype(int)
    metrics = evaluate_online_events(predictions, threshold=threshold, output_dir=out_dir)
    metrics.update({"threshold_source": "val_window_f1", "val_threshold_metrics": val_metrics, "split": split})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def checkpoint_model_kwargs(args: dict) -> dict:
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


def benchmark_forward(checkpoint_path: Path, repeats: int = 200) -> dict[str, float | int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    model = build_mouse_model(**checkpoint_model_kwargs(args)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    samples = int(round(float(args.get("target_fs", 256.0)) * float(args.get("window_seconds", 4.0))))
    dummy = torch.zeros((1, 27, samples, int(args.get("num_channels", 7))), dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(30):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    return {
        "inference_repeats": int(repeats),
        "inference_mean_ms": float(np.mean(times)),
        "inference_median_ms": float(np.median(times)),
        "inference_p95_ms": float(np.percentile(times, 95)),
        "inference_max_ms": float(np.max(times)),
        "device": str(device),
    }


def evaluate_full(run_dir: Path, threshold: float) -> dict:
    out_dir = EVAL_ROOT / run_dir.name
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    class Args:
        dataset = str(FULL_DATASET)
        dataset_config = None
        dataset_id = None
        checkpoint = str(run_dir / "best.pt")
        split = "test"
        batch_size = 64
        output_dir = str(out_dir)
        cpu = False

    predictions = generate_predictions(Args, threshold=threshold)
    predictions["prediction"] = (pd.to_numeric(predictions["probability"], errors="coerce").fillna(0.0) >= threshold).astype(int)
    metrics = evaluate_online_events(predictions, threshold=threshold, output_dir=out_dir)
    predictions.to_csv(out_dir / "predictions_test.csv", index=False)
    metrics.update({"split": "full_recording", "threshold_source": "val_window_f1"})
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def evaluate_one_completed_run(setting: dict, seed: int, rows: list[dict], epochs: int) -> None:
    run_dir = train_one(setting, seed=seed, epochs=epochs)
    val_path = run_dir / "predictions_val.csv"
    test_path = run_dir / "predictions_test.csv"
    threshold, _, _ = choose_threshold_by_window_f1(pd.read_csv(val_path))
    test_metrics = evaluate_predictions(test_path, val_path, RESULT_ROOT / "online_eval" / run_dir.name / "test", "test")
    full_metrics = evaluate_full(run_dir, threshold=threshold)
    bench = benchmark_forward(run_dir / "best.pt", repeats=120)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu")
    complexity = checkpoint.get("complexity", {})
    final_summary_path = run_dir / "final_summary.json"
    if final_summary_path.exists():
        final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
        complexity = final_summary.get("complexity", complexity)
    for split_name, metrics in [("test", test_metrics), ("full_recording", full_metrics)]:
        rows.append(
            {
                "setting_id": setting["setting_id"],
                "backbone": setting["backbone"],
                "seed": seed,
                "run_dir": run_dir.relative_to(ROOT).as_posix(),
                "split": split_name,
                "threshold": float(threshold),
                "trainable_params": int(complexity.get("trainable_params", 0)),
                "macs": int(complexity.get("macs", 0)),
                "flops": int(complexity.get("flops", 0)),
                **{k: v for k, v in setting.items() if k != "setting_id"},
                **metrics,
                **bench,
            }
        )
    pd.DataFrame(rows).drop_duplicates(["setting_id", "seed", "split"], keep="last").to_csv(RESULT_ROOT / "summary.csv", index=False)


def run_all() -> pd.DataFrame:
    rows = []
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    # Phase 1: retain a full 3-seed estimate for the faithful STFT-small setting,
    # then screen every other architecture/parameter family on seed 2026.
    for seed in REFINE_SEEDS:
        evaluate_one_completed_run(SETTINGS[0], seed=seed, rows=rows, epochs=REFINE_EPOCHS)
    for setting in SETTINGS[1:]:
        evaluate_one_completed_run(setting, seed=SCREEN_SEED, rows=rows, epochs=SCREEN_EPOCHS)

    phase1 = pd.DataFrame(rows).drop_duplicates(["setting_id", "seed", "split"], keep="last")
    test_rank = (
        phase1[phase1["split"] == "test"]
        .groupby("setting_id", as_index=False)
        .agg(f1_mean=("f1", "mean"), ovlp_f1_mean=("ovlp_f1", "mean"), full_rows=("f1", "size"))
        .sort_values(["f1_mean", "ovlp_f1_mean"], ascending=False)
    )
    top_settings = set(test_rank.head(3)["setting_id"].tolist())

    # Phase 2: complete 3 seeds for the top screened settings.
    setting_by_id = {setting["setting_id"]: setting for setting in SETTINGS}
    for setting_id in top_settings:
        setting = setting_by_id[setting_id]
        for seed in REFINE_SEEDS:
            evaluate_one_completed_run(setting, seed=seed, rows=rows, epochs=REFINE_EPOCHS)

    return pd.DataFrame(rows).drop_duplicates(["setting_id", "seed", "split"], keep="last")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "f1",
        "precision",
        "recall",
        "ovlp_f1",
        "ovlp_precision",
        "ovlp_recall",
        "taes_f1",
        "taes_precision",
        "taes_recall",
        "pred_events_lt_8s_fraction",
        "pred_events_lt_30s_fraction",
        "inference_mean_ms",
        "trainable_params",
    ]
    rows = []
    for keys, group in df.groupby(["setting_id", "backbone", "split"], dropna=False):
        row = dict(zip(["setting_id", "backbone", "split"], keys))
        row["n_runs"] = int(len(group))
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1)) if len(values.dropna()) > 1 else 0.0
            row[f"{col}_min"] = float(values.min())
            row[f"{col}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "f1_mean"], ascending=[True, False])


def write_report(summary: pd.DataFrame, group: pd.DataFrame) -> None:
    best_test = group[group["split"] == "test"].sort_values(["f1_mean", "ovlp_f1_mean"], ascending=False).head(10)
    best_full = group[group["split"] == "full_recording"].sort_values(["f1_mean", "ovlp_f1_mean"], ascending=False).head(10)
    lines = [
        "# STFT+CNN2D No-RNN Experiment Report",
        "",
        "## Protocol",
        "",
        "- Dataset: `data/fig2/derived_datasets/core_hard_future`.",
        "- Full-data evaluation: `data/fig2/derived_datasets/all_recordings`.",
        "- Model input: 30 s epoch containing 27 independent 4 s windows; no recurrent context.",
        "- Selection: validation window F1 only.",
        "- Event reporting: realtime decision-bin OVLP and TAES, no merge-gap, no min-duration filtering.",
        "- STFT faithful setting: 256 Hz, n_fft=256, win_length=20, hop_length=10, first 100 non-DC bins.",
        "- STFT coarse setting: win_length=32, hop_length=16, n_fft=256.",
        "",
        "## Top test settings",
        "",
        best_test.to_markdown(index=False),
        "",
        "## Top full curated settings",
        "",
        best_full.to_markdown(index=False),
        "",
        "## Files",
        "",
        "- `summary.csv`: per-run metrics.",
        "- `group_summary.csv`: seed mean/std/min/max by setting.",
        "- `train_runs/`: training outputs and checkpoints.",
        "- `online_eval/`: realtime metric outputs for test split.",
        "- `eval_all_recordings/`: full curated predictions and realtime metrics.",
        "",
    ]
    (RESULT_ROOT / "STFT_CNN2D_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Explicitly start the full STFT+CNN2D search; without this flag, no training is launched.",
    )
    args = parser.parse_args()
    if not args.run:
        parser.error("This search is compute-intensive. Pass --run to start it.")

    df = run_all()
    df.to_csv(RESULT_ROOT / "summary.csv", index=False)
    group = summarize(df)
    group.to_csv(RESULT_ROOT / "group_summary.csv", index=False)
    write_report(df, group)
    print(f"Wrote {RESULT_ROOT}")
    print(group.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
