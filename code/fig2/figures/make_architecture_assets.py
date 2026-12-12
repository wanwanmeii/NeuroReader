#!/usr/bin/env python3
"""Create data-backed assets for the hand-drawn Fig2 model architecture.

The default source is mouse4/0512_4_seizure.h5 at device timestamps
72-132 s. The middle 30 s (87-117 s) is passed through the current GUI
preprocessing implementation to obtain the exact 27 x 4 s model windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


CHANNEL_NAMES = ("V1", "S1", "M1", "M2", "S2", "V2")
INK = "#25313C"
FUTURE = "#B9C1C9"
CONTEXT = "#BFE3DA"
CARD_EDGE = "#8996A3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_h5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        times = np.asarray(h5["eeg_timestamps"], dtype=np.float64)
        values = np.asarray(h5["eeg_channels"], dtype=np.float64)
    valid = np.isfinite(times) & np.all(np.isfinite(values), axis=1)
    times = times[valid]
    values = values[valid]
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    values = values[order]
    keep = np.r_[True, np.diff(times) > 1e-9]
    return times[keep], values[keep]


def display_normalize(raw_eeg: np.ndarray) -> np.ndarray:
    """Normalize each channel only for drawing; this is not model preprocessing."""
    center = np.nanmedian(raw_eeg, axis=0, keepdims=True)
    centered = raw_eeg - center
    scale = np.nanquantile(np.abs(centered), 0.995, axis=0, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return np.clip(centered / scale, -1.25, 1.25)


def plot_stage1(
    time_s: np.ndarray,
    raw_eeg: np.ndarray,
    output: Path,
    context_start_s: float,
    context_end_s: float,
    annotated: bool,
    stem: str = "stage1_buffer_60s",
) -> None:
    shown = display_normalize(raw_eeg)
    stride = max(1, int(round(len(time_s) / 15000)))
    time_s = time_s[::stride]
    shown = shown[::stride]
    split = time_s <= 45.0
    offsets = np.arange(len(CHANNEL_NAMES) - 1, -1, -1, dtype=float) * 2.15

    fig, ax = plt.subplots(figsize=(5.0, 3.7))
    if annotated:
        ax.axvspan(context_start_s, context_end_s, color=CONTEXT, alpha=0.42, zorder=0)
        ax.axvline(context_start_s, color="#6AAE9B", linewidth=0.8, alpha=0.9)
        ax.axvline(context_end_s, color="#6AAE9B", linewidth=0.8, alpha=0.9)
        ax.text(
            (context_start_s + context_end_s) / 2,
            offsets[0] + 1.12,
            "30 s model context",
            ha="center",
            va="bottom",
            color="#447D70",
            fontsize=9,
        )

    for channel, offset, name in zip(shown.T, offsets, CHANNEL_NAMES):
        ax.plot(time_s[split], channel[split] + offset, color=INK, linewidth=0.62, solid_capstyle="round")
        ax.plot(
            time_s[~split],
            channel[~split] + offset,
            color=FUTURE,
            linewidth=0.66,
            linestyle=(0, (3.0, 2.2)),
            dash_capstyle="round",
            alpha=0.78,
        )
        ax.text(-1.15, offset, name, ha="right", va="center", fontsize=9, color=INK)

    ax.axvline(45.0, color=FUTURE, linewidth=0.7, linestyle=(0, (3, 3)), alpha=0.68)
    ax.set_xlim(-2.8, 60.3)
    ax.set_ylim(-1.35, offsets[0] + 1.5)
    ax.set_yticks([])
    ax.set_xticks([0, 15, 30, 45, 60])
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8, length=3, color="#69737D")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#89939D")
    ax.spines["bottom"].set_linewidth(0.75)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.92, bottom=0.19)

    suffix = "annotated" if annotated else "clean"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"{stem}_{suffix}.{extension}",
            dpi=400,
            transparent=(extension != "pdf"),
        )
    plt.close(fig)


def draw_window(ax: plt.Axes, window: np.ndarray, show_labels: bool = False) -> None:
    t = np.linspace(0.0, 4.0, window.shape[0], endpoint=False)
    stride = max(1, window.shape[0] // 300)
    offsets = np.arange(5, -1, -1, dtype=float) * 2.05
    for idx, offset in enumerate(offsets):
        y = np.clip(window[:, idx], -1.35, 1.35)
        ax.plot(t[::stride], y[::stride] + offset, color=INK, linewidth=0.42)
        if show_labels:
            ax.text(-0.14, offset, CHANNEL_NAMES[idx], ha="right", va="center", fontsize=5.0, color=INK)
    ax.set_xlim(-0.25 if show_labels else 0.0, 4.0)
    ax.set_ylim(-1.35, offsets[0] + 1.35)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(CARD_EDGE)
        spine.set_linewidth(0.55)


def plot_window_stack(windows: np.ndarray, output: Path, annotated: bool) -> None:
    fig = plt.figure(figsize=(10.0, 4.5))
    fig.patch.set_facecolor("white")
    card_w, card_h = 0.205, 0.39
    selected = (
        (0, 0.035, 0.555),
        (1, 0.195, 0.445),
        (2, 0.355, 0.335),
        (25, 0.625, 0.175),
        (26, 0.785, 0.065),
    )
    for zorder, (idx, x, y) in enumerate(selected):
        ax = fig.add_axes((x, y, card_w, card_h), zorder=zorder)
        ax.set_facecolor("white")
        draw_window(ax, windows[idx], show_labels=False)
        ax.text(
            0.04,
            0.94,
            f"W{idx + 1:02d}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            color="#596672",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.88},
        )
    fig.text(0.575, 0.43, "...", ha="center", va="center", fontsize=26, color="#64717D")
    if annotated:
        fig.text(
            0.50,
            0.015,
            "27 windows total · 4 s/window · 1 s step · 6 EEG × 1024 samples",
            ha="center",
            fontsize=9,
            color=INK,
        )
    suffix = "_annotated" if annotated else ""
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"stage3_27_window_stack{suffix}.{extension}",
            dpi=400,
            facecolor="white",
            transparent=False,
        )
    plt.close(fig)


def plot_contact_sheet(windows: np.ndarray, output: Path) -> None:
    fig, axes = plt.subplots(3, 9, figsize=(15.5, 5.8))
    for idx, ax in enumerate(axes.flat):
        draw_window(ax, windows[idx], show_labels=(idx % 9 == 0))
        ax.set_title(f"W{idx + 1:02d}  {idx:02d}-{idx + 4:02d} s", fontsize=6.5, pad=2)
    fig.suptitle("Middle 30 s split into 27 overlapping model windows", fontsize=11, y=0.995)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.92, bottom=0.035, wspace=0.13, hspace=0.28)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"stage3_27_window_contact_sheet.{extension}", dpi=300)
    plt.close(fig)


def write_individual_windows(windows: np.ndarray, output: Path) -> None:
    directory = output / "individual_windows_svg"
    directory.mkdir(parents=True, exist_ok=True)
    for idx, window in enumerate(windows):
        fig, ax = plt.subplots(figsize=(3.2, 2.4))
        draw_window(ax, window, show_labels=True)
        fig.subplots_adjust(left=0.13, right=0.99, top=0.99, bottom=0.01)
        fig.savefig(directory / f"window_{idx + 1:02d}_{idx:02d}-{idx + 4:02d}s.svg", transparent=True)
        plt.close(fig)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    figure_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--h5",
        type=Path,
        default=repo_root / "data/fig2" / "inputs" / "eeg" / "mouse4" / "0512_4_seizure.h5",
    )
    parser.add_argument("--segment-start-s", type=float, default=72.0)
    parser.add_argument("--output", type=Path, default=repo_root / "result/fig2" / "assets" / "architecture_assets")
    args = parser.parse_args()

    gui_root = repo_root / "code/fig2" / "gui_live"
    sys.path.insert(0, str(gui_root))
    from seizure_runtime.config import runtime_config_from_profile
    from seizure_runtime.preprocessing import build_model_input_from_raw, filter_raw_8ch, regularize_to_grid

    mpl.rcParams.update({
        "font.family": "Arial",
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })

    args.output.mkdir(parents=True, exist_ok=True)
    times, raw = read_h5(args.h5.resolve())
    segment_start = float(args.segment_start_s)
    segment_end = segment_start + 60.0
    context_start = segment_start + 15.0
    context_end = segment_start + 45.0
    mask = (times >= segment_start) & (times < segment_end)
    if mask.sum() < 50000:
        raise RuntimeError(f"Selected 60 s segment has too few samples: {mask.sum()}")
    segment_times = times[mask]
    segment_raw = raw[mask]
    relative_times = segment_times - segment_start
    raw_eeg = segment_raw[:, 1:7]

    cfg = runtime_config_from_profile(
        "seizure_detector_SOTA",
        gui_root / "seizure_model" / "runtime_profiles.yml",
    )
    filtered_grid, regularized_raw = regularize_to_grid(
        times,
        raw,
        cfg.source_fs,
        segment_start,
        segment_end,
    )
    filtered_eeg = filter_raw_8ch(regularized_raw, cfg.source_fs, cfg)[:, 1:7]
    filtered_relative_times = filtered_grid - segment_start
    context_mask = (times >= context_start) & (times <= context_end)
    windows, quality, timings, debug = build_model_input_from_raw(
        times[context_mask],
        raw[context_mask],
        cfg,
        end_time=context_end,
    )
    model_windows = windows[0, :, :, :6]
    if model_windows.shape != (27, 1024, 6):
        raise RuntimeError(f"Unexpected model window shape: {model_windows.shape}")

    plot_stage1(relative_times, raw_eeg, args.output, 15.0, 45.0, annotated=False)
    plot_stage1(relative_times, raw_eeg, args.output, 15.0, 45.0, annotated=True)
    plot_stage1(
        filtered_relative_times,
        filtered_eeg,
        args.output,
        15.0,
        45.0,
        annotated=False,
        stem="stage1_buffer_60s_display_filtered",
    )
    plot_stage1(
        filtered_relative_times,
        filtered_eeg,
        args.output,
        15.0,
        45.0,
        annotated=True,
        stem="stage1_buffer_60s_display_filtered",
    )
    plot_window_stack(model_windows, args.output, annotated=False)
    plot_window_stack(model_windows, args.output, annotated=True)
    plot_contact_sheet(model_windows, args.output)
    write_individual_windows(model_windows, args.output)

    np.savez_compressed(
        args.output / "architecture_source_data.npz",
        raw_time_s=relative_times,
        raw_eeg_6ch=raw_eeg.astype(np.float32),
        display_filtered_time_s=filtered_relative_times,
        display_filtered_eeg_6ch=filtered_eeg.astype(np.float32),
        model_windows_27x1024x6=model_windows.astype(np.float32),
        channel_names=np.asarray(CHANNEL_NAMES),
        source_h5=np.asarray(args.h5.resolve().relative_to(repo_root.resolve()).as_posix()),
        segment_device_time_s=np.asarray([segment_start, segment_end]),
        context_device_time_s=np.asarray([context_start, context_end]),
    )
    metadata = {
        "source_h5": args.h5.resolve().relative_to(repo_root.resolve()).as_posix(),
        "source_h5_sha256": sha256(args.h5.resolve()),
        "source_recording": args.h5.stem,
        "segment_device_timestamp_s": [segment_start, segment_end],
        "segment_duration_s": 60.0,
        "solid_relative_time_s": [0.0, 45.0],
        "dashed_relative_time_s": [45.0, 60.0],
        "model_context_relative_time_s": [15.0, 45.0],
        "model_context_device_timestamp_s": [context_start, context_end],
        "channel_names": list(CHANNEL_NAMES),
        "raw_samples_in_60s": int(len(relative_times)),
        "model_window_shape": list(model_windows.shape),
        "runtime_profile": "seizure_detector_SOTA",
        "preprocessing": {
            "regularization": "1000 Hz regular grid with linear interpolation",
            "filter": "rolling_filtfilt, 0.1 Hz high-pass, 50 Hz-only notch Q=35",
            "resample": "1000 Hz to 256 Hz",
            "window": "4 s",
            "step": "1 s",
            "normalization": "epoch_robust across all 27 windows and time samples per channel",
        },
        "quality_state": quality.quality_state,
        "preprocessing_timings_ms": {key: value for key, value in timings.items() if isinstance(value, (int, float))},
        "stage1_raw_note": "The strict Stage I asset uses H5 samples before regularization and filtering; channels are only median-centered and robust-scaled for drawing.",
        "stage1_display_filtered_note": "The optional display-filtered asset uses the current GUI high-pass and 50 Hz notch after timestamp regularization. It is for visual legibility and must be identified as display-filtered if used.",
        "stage3_data_note": "All windows are the exact normalized model inputs produced by the current GUI preprocessing code.",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Wrote architecture assets to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
