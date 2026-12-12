#!/usr/bin/env python3
"""Rank 60 s seizure-H5 segments for a clean architecture illustration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal


CHANNEL_NAMES = ("V1", "S1", "M1", "M2", "S2", "V2")


def load_h5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        values = np.asarray(h5["eeg_channels"], dtype=np.float32)
    valid = np.isfinite(times) & np.all(np.isfinite(values), axis=1)
    times, values = times[valid], values[valid]
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    keep = np.r_[True, np.diff(times) > 1e-9]
    return times[keep], values[keep]


def robust_z(values: np.ndarray) -> np.ndarray:
    center = np.median(values, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(values - center), axis=0, keepdims=True)
    mad = np.where(mad > 1e-6, mad, 1.0)
    return (values - center) / mad


def artifact_metrics(eeg: np.ndarray, fs: float) -> dict[str, float]:
    z = robust_z(eeg)
    abs_z = np.abs(z)
    extreme_fraction = float(np.mean(abs_z > 8.0))
    common_extreme_fraction = float(np.mean(np.sum(abs_z > 8.0, axis=1) >= 3))
    peak_z_q9999 = float(np.quantile(np.max(abs_z, axis=1), 0.9999))

    lowpass = signal.butter(3, 0.5, btype="lowpass", fs=fs, output="sos")
    slow = signal.sosfiltfilt(lowpass, eeg, axis=0)
    slow_rms = np.sqrt(np.mean(slow**2, axis=0))
    total_rms = np.sqrt(np.mean(eeg**2, axis=0))
    drift_ratio = float(np.median(slow_rms / np.maximum(total_rms, 1e-6)))

    n_seconds = len(eeg) // int(fs)
    seconds = eeg[: n_seconds * int(fs)].reshape(n_seconds, int(fs), eeg.shape[1])
    second_rms = np.sqrt(np.mean(seconds**2, axis=1))
    amplitude_cv = float(np.median(np.std(second_rms, axis=0) / np.maximum(np.mean(second_rms, axis=0), 1e-6)))

    artifact_score = (
        4.0 * drift_ratio
        + 150.0 * extreme_fraction
        + 300.0 * common_extreme_fraction
        + 0.025 * peak_z_q9999
        + 0.5 * amplitude_cv
    )
    return {
        "artifact_score": float(artifact_score),
        "drift_ratio": drift_ratio,
        "extreme_fraction": extreme_fraction,
        "common_extreme_fraction": common_extreme_fraction,
        "peak_z_q9999": peak_z_q9999,
        "amplitude_cv": amplitude_cv,
    }


def plot_candidates(records: pd.DataFrame, output: Path, regularize_to_grid, filter_raw_8ch, cfg) -> None:
    selected = records.head(12).reset_index(drop=True)
    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 1.65 * len(selected)), squeeze=False)
    for row_index, item in selected.iterrows():
        path = Path(item["h5"])
        times, raw = load_h5(path)
        start = float(item["device_start_s"])
        grid, regular = regularize_to_grid(times, raw, cfg.source_fs, start, start + 60.0)
        eeg = filter_raw_8ch(regular, cfg.source_fs, cfg)[:, 1:7]
        z = robust_z(eeg)
        shown = np.clip(z / 4.0, -1.3, 1.3)
        stride = 8
        offsets = np.arange(5, -1, -1) * 2.0
        ax = axes[row_index, 0]
        for channel, offset in zip(shown.T, offsets):
            ax.plot((grid[::stride] - start), channel[::stride] + offset, color="#26323D", lw=0.35)
        ax.axvspan(15, 45, color="#BFE3DA", alpha=0.3)
        ax.set_xlim(0, 60)
        ax.set_yticks([])
        ax.set_title(
            f"#{row_index + 1} {path.parent.parent.name}/{path.stem} @ {start:.1f}s | "
            f"artifact={item['artifact_score']:.3f}, positive={item['positive_window_fraction']:.2f}",
            fontsize=8,
            loc="left",
        )
    fig.tight_layout()
    fig.savefig(output / "top_clean_positive_candidates.png", dpi=220)
    plt.close(fig)


def main() -> int:
    package_root = Path(__file__).resolve().parents[3]
    figure_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=package_root)
    parser.add_argument("--step-s", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=package_root / "result/fig2" / "assets" / "architecture_segment_screen")
    parser.add_argument("--max-positive-window-fraction", type=float, default=0.0)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    gui = repo / "code/fig2" / "gui_live"
    sys.path.insert(0, str(gui))
    from seizure_runtime.config import runtime_config_from_profile
    from seizure_runtime.model_loader import SeizureModelRunner
    from seizure_runtime.preprocessing import build_model_input_from_raw, filter_raw_8ch, regularize_to_grid

    cfg = runtime_config_from_profile("seizure_detector_SOTA", gui / "seizure_model" / "runtime_profiles.yml")
    runner = SeizureModelRunner(cfg)
    args.output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    for path in sorted((repo / "data/fig2" / "inputs" / "eeg").rglob("*seizure*.h5")):
        try:
            times, raw = load_h5(path)
        except Exception as exc:
            errors.append({"h5": str(path.resolve()), "device_start_s": np.nan, "error": repr(exc)})
            continue
        if len(times) < 2 or times[-1] - times[0] < 60.0:
            continue
        starts = np.arange(np.ceil(times[0]) + 1.0, np.floor(times[-1] - 60.0), args.step_s)
        for start in starts:
            try:
                grid, regular = regularize_to_grid(times, raw, cfg.source_fs, start, start + 60.0)
                filtered = filter_raw_8ch(regular, cfg.source_fs, cfg)
                metrics = artifact_metrics(filtered[:, 1:7], cfg.source_fs)
                middle = (times >= start + 15.0) & (times <= start + 45.0)
                windows, quality, _, _ = build_model_input_from_raw(
                    times[middle], raw[middle], cfg, end_time=start + 45.0
                )
                last_probability, _, probabilities = runner.predict_last_window(windows)
                positive_fraction = float(np.mean(np.asarray(probabilities) >= cfg.threshold_on))
                rows.append(
                    {
                        "h5": str(path.resolve()),
                        "mouse": path.parent.parent.name,
                        "recording": path.stem,
                        "device_start_s": float(start),
                        "device_end_s": float(start + 60.0),
                        "middle_context_start_s": float(start + 15.0),
                        "middle_context_end_s": float(start + 45.0),
                        "positive_window_fraction": positive_fraction,
                        "last_probability": float(last_probability),
                        "quality_state": quality.quality_state,
                        **metrics,
                    }
                )
            except Exception as exc:
                errors.append(
                    {
                        "h5": str(path.resolve()),
                        "device_start_s": float(start),
                        "error": repr(exc),
                    }
                )
                continue

    result = pd.DataFrame(rows)
    pd.DataFrame(errors).to_csv(args.output / "candidate_errors.csv", index=False)
    if result.empty:
        preview = "; ".join(str(item["error"]) for item in errors[:3])
        raise RuntimeError(f"No candidate was scored successfully. First errors: {preview}")
    result.to_csv(args.output / "all_candidate_scores.csv", index=False)
    eligible = result[
        (result["quality_state"] == "good")
        & (result["positive_window_fraction"] <= args.max_positive_window_fraction)
    ].copy()
    eligible = eligible.sort_values(["artifact_score", "positive_window_fraction"], ascending=[True, True])
    eligible.to_csv(args.output / "clean_positive_candidates.csv", index=False)
    plot_candidates(eligible, args.output, regularize_to_grid, filter_raw_8ch, cfg)
    print(eligible.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
