#!/usr/bin/env python3
r"""Create a waveform demo for EEG and differential EMG using the pastel comparison style.

The script scores representative windows and saves their EEG and differential EMG
in a candidate grid. It accepts raw H5 and preprocessed NPZ/NPY recordings.
The release entry point export_waveform_demo.py saves the two standalone demos.

Examples
--------
python code/fig1/waveform_demo.py --output result/fig1/waveform_candidates
python code/fig1/waveform_demo.py --input data/fig2/inputs/eeg/mouse4/0512_4_before_1.h5 --window-seconds 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parents[1]
DEFAULT_H5 = PROJECT_ROOT / "data/fig2/inputs/eeg/mouse4/0512_4_before_1.h5"

sys.path.insert(0, str(SCRIPTS_DIR.parent / "fig2"))
from eeg_io import EEG_CHANNEL_NAMES, load_eeg_emg_parts

PALETTE = {
    "eeg": "#A1A9D0",
    "eeg_alt": "#6F7397",
    "emg": "#F0988C",
    "emg_alt": "#B8836B",
    "grid": "#D9DEEA",
    "text": "#222222",
    "spine": "#333333",
}
DEMO_HIGHPASS_HZ = 1.0
DEMO_DISPLAY_FS = 200.0
EEG_DISPLAY_LOW_HZ = 1.0
EEG_DISPLAY_HIGH_HZ = 40.0
EMG_DISPLAY_LOW_HZ = 10.0
EMG_DISPLAY_HIGH_HZ = 120.0


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": PALETTE["text"],
        "axes.titlecolor": PALETTE["text"],
        "xtick.color": PALETTE["text"],
        "ytick.color": PALETTE["text"],
        "text.color": PALETTE["text"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


def estimate_fs_from_timestamps(timestamps: np.ndarray) -> float:
    timestamps = np.asarray(timestamps, dtype=float).ravel()
    diffs = np.diff(timestamps)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(diffs) == 0:
        raise ValueError("Cannot estimate sampling rate from timestamps")
    return float(1.0 / np.median(diffs))


def read_fs_from_npz(path: Path, default: float = 500.0) -> float:
    if path.suffix.lower() != ".npz":
        return float(default)
    try:
        with np.load(path) as loaded:
            if "fs" not in loaded:
                return float(default)
            fs = float(np.asarray(loaded["fs"]).reshape(-1)[0])
            return fs if np.isfinite(fs) and fs > 0 else float(default)
    except Exception:
        return float(default)


def load_recording(path: Path) -> tuple[np.ndarray, np.ndarray, float, list[str], str]:
    suffix = path.suffix.lower()
    if suffix == ".h5":
        with h5py.File(path, "r") as h5:
            if "eeg_channels" not in h5 or "eeg_timestamps" not in h5:
                raise KeyError("Expected eeg_channels and eeg_timestamps datasets in the H5 file")
            timestamps = np.asarray(h5["eeg_timestamps"], dtype=float)
            raw = np.asarray(h5["eeg_channels"], dtype=float)
        if raw.ndim != 2 or raw.shape[1] < 8:
            raise ValueError(f"Expected at least 8 raw channels, got shape {raw.shape}")
        eeg = raw[:, 1:7]
        emg = raw[:, [0]] - raw[:, [7]]
        fs = estimate_fs_from_timestamps(timestamps)
        time = timestamps - timestamps[np.flatnonzero(np.isfinite(timestamps))[0]]
        eeg_names = EEG_CHANNEL_NAMES[: eeg.shape[1]]
        return time, eeg, emg, fs, eeg_names, "raw H5"

    if suffix in {".npz", ".npy"}:
        eeg, emg_diff, emg_raw = load_eeg_emg_parts(path)
        fs = read_fs_from_npz(path)
        if emg_diff.size:
            emg = emg_diff
        elif emg_raw.size and emg_raw.shape[1] >= 2:
            emg = emg_raw[:, [0]] - emg_raw[:, [1]]
        else:
            emg = np.empty((len(eeg), 0), dtype=np.float32)
        time = np.arange(len(eeg), dtype=float) / fs
        eeg_names = EEG_CHANNEL_NAMES[: eeg.shape[1]]
        return time, eeg, emg, fs, eeg_names, suffix.lstrip(".").upper()

    raise ValueError(f"Unsupported input type: {path.suffix}")


def robust_center(segment: np.ndarray) -> np.ndarray:
    return segment - np.nanmedian(segment, axis=0, keepdims=True)


def highpass_demo(segment: np.ndarray, fs: float, cutoff_hz: float = DEMO_HIGHPASS_HZ) -> np.ndarray:
    if segment.ndim != 2 or len(segment) == 0:
        return segment
    if fs <= 0 or cutoff_hz <= 0:
        return segment
    sos = signal.butter(4, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, segment, axis=0)


def bandpass_demo(segment: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    if segment.ndim != 2 or len(segment) == 0:
        return segment
    if fs <= 0:
        return segment
    nyquist = fs / 2.0
    low_hz = max(0.01, float(low_hz))
    high_hz = min(float(high_hz), nyquist * 0.95)
    if high_hz <= low_hz:
        return segment
    sos = signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, segment, axis=0)


def resample_for_display(segment: np.ndarray, fs: float, target_fs: float = DEMO_DISPLAY_FS) -> tuple[np.ndarray, float]:
    if segment.ndim != 2 or len(segment) == 0 or fs <= 0 or target_fs <= 0 or fs <= target_fs:
        return segment, fs
    down = max(1, int(round(fs / target_fs)))
    display = signal.resample_poly(segment, up=1, down=down, axis=0)
    return display, fs / down


def window_score(eeg_segment: np.ndarray, emg_segment: np.ndarray) -> float:
    eeg_centered = robust_center(eeg_segment)
    emg_centered = robust_center(emg_segment)

    eeg_amp = float(np.nanmedian(np.nanstd(eeg_centered, axis=0)))
    emg_amp = float(np.nanmedian(np.nanstd(emg_centered, axis=0)))

    eeg_diff = float(np.nanmedian(np.nanstd(np.diff(eeg_centered, axis=0), axis=0))) if len(eeg_centered) > 1 else 0.0
    emg_diff = float(np.nanmedian(np.nanstd(np.diff(emg_centered, axis=0), axis=0))) if len(emg_centered) > 1 else 0.0

    eeg_clip = float(np.mean(np.abs(eeg_centered) > np.nanquantile(np.abs(eeg_centered), 0.995)))
    emg_clip = float(np.mean(np.abs(emg_centered) > np.nanquantile(np.abs(emg_centered), 0.995)))

    score = (1.0 * eeg_amp + 0.85 * emg_amp) - (0.45 * eeg_diff + 0.25 * emg_diff) - (500.0 * (eeg_clip + emg_clip))
    return score


def rank_windows(
    time: np.ndarray,
    eeg: np.ndarray,
    emg: np.ndarray,
    window_seconds: float,
    step_seconds: float,
    start_seconds: float | None,
) -> list[tuple[float, int, int, float]]:
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if step_seconds <= 0:
        raise ValueError(f"step_seconds must be positive, got {step_seconds}")

    duration = float(time[-1] - time[0]) if len(time) else 0.0
    if duration <= 0:
        raise ValueError("Recording duration must be positive")

    if start_seconds is not None:
        start_seconds = max(0.0, min(float(start_seconds), max(0.0, duration - window_seconds)))
        start_idx = int(np.searchsorted(time, time[0] + start_seconds, side="left"))
        approx_fs = float((len(time) - 1) / duration) if duration > 0 else 1.0
        end_idx = min(len(time), start_idx + max(1, int(round(window_seconds * approx_fs))))
        score = window_score(eeg[start_idx:end_idx], emg[start_idx:end_idx])
        return [(score, start_idx, end_idx, float(start_seconds))]

    approx_fs = float((len(time) - 1) / duration) if duration > 0 else 1.0
    window_samples = max(1, int(round(window_seconds * approx_fs)))
    step_samples = max(1, int(round(step_seconds * approx_fs)))
    last_start = max(0, len(time) - window_samples)
    candidates: list[tuple[float, int, int, float]] = []

    for start in range(0, last_start + 1, step_samples):
        end = start + window_samples
        if end > len(time):
            break
        score = window_score(eeg[start:end], emg[start:end])
        candidates.append((score, start, end, float(time[start] - time[0])))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def channel_offsets(segment: np.ndarray) -> np.ndarray:
    centered = robust_center(segment)
    scales = np.nanquantile(np.abs(centered), 0.95, axis=0)
    fallback = np.nanmax(np.abs(centered), axis=0)
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, fallback)
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, 1.0)
    return centered / scales


def style_panel(ax, title: str, time_min: float, time_max: float) -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis="x", alpha=0.55)
    ax.grid(False, axis="y")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(PALETTE["spine"])
        spine.set_linewidth(0.8)
    ax.set_xlim(time_min, time_max)
    ax.set_title(title, loc="left", pad=6, fontsize=11, fontweight="bold")
    ax.tick_params(axis="both", labelsize=8, width=0.8, length=3, pad=2)


def plot_group_panel(
    ax,
    time: np.ndarray,
    data: np.ndarray,
    channel_names: list[str],
    *,
    color: str,
    accent: str,
    title: str,
    ylabel: str,
    show_xlabels: bool,
) -> None:
    normalized = channel_offsets(data)
    n_channels = normalized.shape[1]
    if n_channels == 0:
        raise ValueError(f"No channels available for {title}")

    spacing = 1.85
    offsets = np.arange(n_channels - 1, -1, -1, dtype=float) * spacing
    for idx in range(n_channels):
        y = normalized[:, idx] + offsets[idx]
        ax.plot(time, y, color=color, linewidth=1.05, alpha=0.95, solid_capstyle="round")
        ax.text(time[0] - 0.01 * (time[-1] - time[0]), offsets[idx], channel_names[idx], ha="right", va="center", fontsize=9, color=accent)

    ax.set_ylim(-0.7, offsets[0] + 0.9)
    ax.set_ylabel(ylabel, rotation=90, labelpad=14, fontsize=10)
    style_panel(ax, title, float(time[0]), float(time[-1]))
    ax.set_yticks([])
    if not show_xlabels:
        ax.set_xticklabels([])


def save_figure(fig, path: Path, *, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_output_path(output_dir: Path, source: Path, suffix: str) -> Path:
    stem = source.stem if source.suffix else source.name
    return output_dir / f"{stem}_{suffix}.png"


def prepare_display(eeg: np.ndarray, emg: np.ndarray, fs: float):
    eeg = bandpass_demo(eeg, fs, EEG_DISPLAY_LOW_HZ, EEG_DISPLAY_HIGH_HZ)
    emg = bandpass_demo(emg, fs, EMG_DISPLAY_LOW_HZ, EMG_DISPLAY_HIGH_HZ)
    eeg, eeg_fs = resample_for_display(eeg, fs)
    emg, emg_fs = resample_for_display(emg, fs)
    return np.arange(len(eeg), dtype=float) / min(eeg_fs, emg_fs), eeg, emg


def plot_candidate_grid(
    output_path: Path,
    windows: list[tuple[float, int, int, float]],
    time: np.ndarray,
    eeg: np.ndarray,
    emg: np.ndarray,
    eeg_names: list[str],
    input_name: str,
    source_kind: str,
    window_seconds: float,
    dpi: int,
) -> None:
    approx_fs = float(len(time) - 1) / max(time[-1] - time[0], 1e-12)
    panels = [(score, start_seconds, *prepare_display(eeg[start:end], emg[start:end], approx_fs))
              for score, start, end, start_seconds in windows]
    draw_candidate_grid(output_path, panels, eeg_names, input_name, source_kind, window_seconds, dpi)


def draw_candidate_grid(output_path, panels, eeg_names, input_name, source_kind, window_seconds, dpi):
    if not panels:
        raise ValueError("No candidate windows available to plot")

    n_rows = len(panels)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(18.0, 3.1 * n_rows),
        constrained_layout=True,
        sharex=False,
    )
    if n_rows == 1:
        axes = np.asarray([axes])

    for row_idx, (score, start_seconds, candidate_time, eeg_window, emg_window) in enumerate(panels):
        end_seconds = float(candidate_time[-1]) if len(candidate_time) else float(window_seconds)

        plot_group_panel(
            axes[row_idx, 0],
            candidate_time,
            eeg_window,
            eeg_names,
            color=PALETTE["eeg"],
            accent=PALETTE["eeg_alt"],
            title=f"EEG candidate {row_idx + 1} | score={score:.2f}",
            ylabel="EEG",
            show_xlabels=True,
        )
        axes[row_idx, 0].set_xlabel("Time within window (s)")

        plot_group_panel(
            axes[row_idx, 1],
            candidate_time,
            emg_window,
            ["EMG ch1-ch8"],
            color=PALETTE["emg"],
            accent=PALETTE["emg_alt"],
            title=f"EMG candidate {row_idx + 1} | score={score:.2f}",
            ylabel="EMG",
            show_xlabels=True,
        )
        axes[row_idx, 1].set_xlabel("Time within window (s)")

        for col in range(2):
            axes[row_idx, col].text(
                0.99,
                1.08,
                f"{start_seconds:.1f}-{start_seconds + end_seconds:.1f} s",
                transform=axes[row_idx, col].transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color=PALETTE["eeg_alt"] if col == 0 else PALETTE["emg_alt"],
            )

    first_start_seconds = panels[0][1]
    first_end_seconds = first_start_seconds + window_seconds
    title = f"{input_name} | {source_kind} | {first_start_seconds:.1f}-{first_end_seconds:.1f} s"
    fig.suptitle(f"Top {n_rows} waveform candidates | {title}", y=1.01, fontsize=13, fontweight="bold")
    save_figure(fig, output_path, dpi=dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create pastel-style EEG and EMG waveform demo figures.")
    parser.add_argument("--input", default=DEFAULT_H5, help="Raw H5 file or preprocessed NPZ/NPY file.")
    parser.add_argument("--output", default="waveform-demo", help="Output directory for the demo figures.")
    parser.add_argument("--window-seconds", type=float, default=10.0, help="Window length to crop for the demo.")
    parser.add_argument("--step-seconds", type=float, default=2.0, help="Window scan step when auto-selecting a segment.")
    parser.add_argument("--start-seconds", type=float, default=None, help="Manually choose the window start time.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of candidate windows to plot.")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    set_style()
    input_path = resolve_path(args.input)
    output_dir = resolve_path(args.output)

    time, eeg, emg, fs, eeg_names, source_kind = load_recording(input_path)
    eeg = highpass_demo(eeg, fs)
    emg = highpass_demo(emg, fs)
    windows = rank_windows(
        time,
        eeg,
        emg,
        window_seconds=args.window_seconds,
        step_seconds=args.step_seconds,
        start_seconds=args.start_seconds,
    )
    if args.top_k <= 0:
        raise ValueError(f"--top-k must be positive, got {args.top_k}")
    windows = windows[: args.top_k]

    candidate_path = build_output_path(output_dir, input_path, f"top{len(windows)}_candidates")
    plot_candidate_grid(
        candidate_path,
        windows,
        time,
        eeg,
        emg,
        eeg_names,
        input_path.name,
        source_kind,
        args.window_seconds,
        args.dpi,
    )

    best_score, best_start, best_end, best_start_seconds = windows[0]
    best_end_seconds = float(time[best_end - 1] - time[best_start]) if best_end > best_start else float(args.window_seconds)
    print(f"Best window: {best_start_seconds:.1f}-{best_start_seconds + best_end_seconds:.1f} s (score={best_score:.2f}) from {input_path.name}")
    print(f"Wrote {candidate_path}")
    print(f"Sampling rate: {fs:g} Hz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
