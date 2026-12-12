#!/usr/bin/env python3
"""Shorted-input noise test for an 8-channel electrophysiology HDF5 recording.

Outputs: a 10-s raw trace, 0.5-100 Hz PSD, RMS boxplot, narrow RMS barplot,
CSV summary and a short report. Bluetooth packet-loss gaps are never interpolated.

Examples
--------
# Values in microvolts:
python shorted_noise_test.py --h5 shorted_noise.h5 --fs 1000

# Raw ADS1299 24-bit counts, Vref = 4.5 V, gain = 24:
python shorted_noise_test.py --h5 shorted_noise.h5 --fs 1000 \
    --input-unit counts --vref 4.5 --gain 24

# Explicit dataset paths, if auto-detection is not correct:
python shorted_noise_test.py --h5 shorted_noise.h5 --fs 1000 \
    --data-dataset /recording/eeg --timestamp-dataset /recording/timestamp
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy.signal import butter, sosfiltfilt, welch

# Pastel scientific palette shared with the comparison figures.
PALETTE = [
    "#A1A9D0", "#F0988C", "#B883D3", "#9E9E9E",
    "#CFEAF1", "#C4A5DE", "#F6CAE5", "#96CCCB",
]
TEXT_COLOR = "#222222"
GRID = "#D9DEEA"
MEDIAN_COLOR = "#333333"
PSD_COLOR = "#A1A9D0"
PSD_FILL = "#A1A9D0"
BAR_EDGE = "#333333"
RMS_COLORS = ["#A1A9D0", "#F0988C"]


def format_decimal_log_ticks(value, _pos):
    if value <= 0:
        return ""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text


def format_sci_log_ticks(value, _pos):
    if value <= 0:
        return ""
    return f"{value:.0e}"


def style_log_yaxis(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(FuncFormatter(format_decimal_log_ticks))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))


def smooth_1d(y: np.ndarray, window_bins: int) -> np.ndarray:
    if window_bins <= 1:
        return y
    if window_bins % 2 == 0:
        window_bins += 1
    pad = window_bins // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window_bins, dtype=float) / window_bins
    return np.convolve(y_pad, kernel, mode="valid")


def summarize_psd_band(f: np.ndarray, p: np.ndarray, low: float, high: float, smooth_hz: float):
    mask = (f >= low) & (f <= high)
    f_band = f[mask]
    band = np.asarray(p[mask], dtype=float)
    band = np.maximum(band, np.finfo(float).tiny)

    # Use robust log-domain statistics to reduce channel outlier influence.
    log_band = np.log10(band)
    log_center = np.median(log_band, axis=1)
    log_q25 = np.percentile(log_band, 25, axis=1)
    log_q75 = np.percentile(log_band, 75, axis=1)

    if len(f_band) > 1:
        df = float(np.median(np.diff(f_band)))
        window_bins = max(1, int(round(max(smooth_hz, 0.0) / max(df, 1e-12))))
    else:
        window_bins = 1

    log_center = smooth_1d(log_center, window_bins)
    log_q25 = smooth_1d(log_q25, window_bins)
    log_q75 = smooth_1d(log_q75, window_bins)

    center = 10 ** log_center
    lower = 10 ** log_q25
    upper = 10 ** log_q75
    return f_band, center, lower, upper


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "axes.edgecolor": TEXT_COLOR,
        "axes.linewidth": 0.7,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "savefig.dpi": 300,
    })


def style_axes(ax, *, grid: bool = False) -> None:
    ax.set_facecolor("white")
    ax.grid(grid)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_COLOR)
        spine.set_linewidth(0.7)
    ax.tick_params(axis="both", labelsize=6.5, width=0.7, length=2.5, pad=1.5)


def save_figure(fig, path: Path, *, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if not PNG_ONLY:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def list_numeric_datasets(h5: h5py.File):
    out = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim in (1, 2):
            if np.issubdtype(obj.dtype, np.number):
                out.append(("/" + name.lstrip("/"), obj))

    h5.visititems(visitor)
    return out


def choose_data_dataset(h5: h5py.File, requested: Optional[str], n_channels: int) -> str:
    if requested is not None:
        if requested not in h5:
            raise KeyError(f"Data dataset not found: {requested}")
        return requested

    candidates = []
    for path, ds in list_numeric_datasets(h5):
        if ds.ndim != 2 or n_channels not in ds.shape:
            continue
        name = path.lower()
        score = math.log10(max(1, int(np.prod(ds.shape)))) + 100.0
        if any(k in name for k in ("eeg", "ecog", "emg", "ecg", "signal", "data", "record")):
            score += 10.0
        candidates.append((score, path))
    if not candidates:
        raise RuntimeError(
            "Cannot automatically find a 2D data dataset with the requested channel count. "
            "Specify --data-dataset explicitly."
        )
    return max(candidates)[1]


def choose_timestamp_dataset(h5: h5py.File, requested: Optional[str], n_samples: int) -> Optional[str]:
    if requested is not None:
        if requested not in h5:
            raise KeyError(f"Timestamp dataset not found: {requested}")
        return requested
    candidates = []
    for path, ds in list_numeric_datasets(h5):
        if ds.ndim != 1 or ds.shape[0] != n_samples:
            continue
        if any(k in path.lower() for k in ("timestamp", "time", "clock", "sample_index", "ts")):
            candidates.append(path)
    return candidates[0] if candidates else None


def orient_data(x: np.ndarray, n_channels: int) -> np.ndarray:
    if x.ndim != 2:
        raise ValueError("Data must be a 2D HDF5 dataset.")
    if x.shape[1] == n_channels:
        return x
    if x.shape[0] == n_channels:
        return x.T
    raise ValueError(f"Data shape {x.shape} does not contain {n_channels} channels.")


def to_uv(x: np.ndarray, input_unit: str, lsb_uv: Optional[float], vref: float, gain: float) -> np.ndarray:
    if input_unit == "uv":
        return x.astype(float)
    if input_unit == "mv":
        return x.astype(float) * 1_000.0
    if input_unit == "v":
        return x.astype(float) * 1_000_000.0
    if input_unit != "counts":
        raise ValueError(f"Unknown input unit: {input_unit}")

    # Sign-extend ADS1299-style unsigned 24-bit words if needed.
    if np.issubdtype(x.dtype, np.unsignedinteger) and np.nanmax(x) <= 2**24 - 1:
        signed = x.astype(np.int64)
        signed[signed >= 2**23] -= 2**24
        x = signed
    scale = lsb_uv if lsb_uv is not None else (vref / gain) / (2**23 - 1) * 1e6
    return x.astype(float) * scale


def convert_timestamps_to_seconds(ts: np.ndarray, fs: float, unit: str):
    ts = np.asarray(ts, dtype=float).ravel()
    good = np.isfinite(ts)
    if good.sum() < 3:
        raise ValueError("Timestamp dataset contains too few finite values.")
    ts = ts - ts[np.flatnonzero(good)[0]]

    scale_map = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "samples": 1.0 / fs}
    if unit != "auto":
        return ts * scale_map[unit], unit

    dt = np.diff(ts)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    median_dt = np.median(dt)
    expected = 1.0 / fs
    selected = min(
        ((abs(math.log10(max(median_dt * sc, 1e-15) / expected)), name, sc)
         for name, sc in scale_map.items()),
        key=lambda z: z[0],
    )
    return ts * selected[2], selected[1]


def continuous_segments(data_uv: np.ndarray, times_s: Optional[np.ndarray], fs: float, gap_factor: float):
    """Split data at NaNs and timestamp discontinuities. No gap is interpolated."""
    n = data_uv.shape[0]
    valid = np.all(np.isfinite(data_uv), axis=1)
    gap_start = np.zeros(n, dtype=bool)
    if times_s is not None:
        dt = np.diff(times_s)
        gap_start[1:] = (~np.isfinite(dt)) | (dt <= 0) | (dt > gap_factor / fs)

    segments = []
    start = None
    for i in range(n):
        if not valid[i]:
            if start is not None:
                segments.append((start, i))
                start = None
        elif start is None:
            start = i
        elif gap_start[i]:
            segments.append((start, i))
            start = i
    if start is not None:
        segments.append((start, n))
    return [(a, b) for a, b in segments if b - a >= 2], valid, int(gap_start.sum())


def bp_sos(fs: float, low: float, high: float) -> np.ndarray:
    nyq = fs / 2.0
    high = min(high, 0.98 * nyq)
    if not (0 < low < high < nyq):
        raise ValueError(f"Invalid band {low}-{high} Hz at fs={fs} Hz")
    return butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")


def safe_filter(x: np.ndarray, sos: np.ndarray) -> Optional[np.ndarray]:
    if x.shape[0] < max(100, 6 * sos.shape[0] * 3):
        return None
    try:
        return sosfiltfilt(sos, x, axis=0)
    except ValueError:
        return None


def rms_metrics(data_uv, segments, fs, low, high, window_s):
    sos = bp_sos(fs, low, high)
    win = int(round(window_s * fs))
    n_ch = data_uv.shape[1]
    sum_sq = np.zeros(n_ch)
    count = 0
    window_values = []

    for lo, hi in segments:
        y = safe_filter(data_uv[lo:hi], sos)
        if y is None:
            continue
        sum_sq += np.sum(y**2, axis=0)
        count += len(y)
        for left in range(0, len(y) - win + 1, win):
            window_values.append(np.sqrt(np.mean(y[left:left + win] ** 2, axis=0)))

    if count == 0 or not window_values:
        raise RuntimeError("No clean continuous segments long enough for RMS analysis.")
    return np.sqrt(sum_sq / count), np.asarray(window_values)


def mean_psd(data_uv, segments, fs, requested_nperseg):
    max_len = max(hi - lo for lo, hi in segments)
    nperseg = min(int(requested_nperseg), int(max_len))
    if nperseg < 256:
        raise RuntimeError("No continuous segment is long enough for PSD estimation.")
    usable = [(lo, hi) for lo, hi in segments if hi - lo >= nperseg]
    if not usable:
        raise RuntimeError("No continuous segment is long enough for PSD estimation.")

    weighted = None
    f = None
    weight_total = 0.0
    for lo, hi in usable:
        block = data_uv[lo:hi]
        p_block = []
        for ch in range(block.shape[1]):
            f, p = welch(block[:, ch], fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                         detrend="constant", scaling="density")
            p_block.append(p)
        p_block = np.column_stack(p_block)
        weight = float(len(block))
        if weighted is None:
            weighted = np.zeros_like(p_block)
        weighted += weight * p_block
        weight_total += weight
    return f, weighted / weight_total


def plot_raw_trace(trace, fs, seconds, path, colors):
    n, n_ch = trace.shape
    t = np.arange(n) / fs
    robust_ptp = np.percentile(trace, 99, axis=0) - np.percentile(trace, 1, axis=0)
    offset = max(float(np.median(robust_ptp) * 1.7), 1.0)
    fig, ax = plt.subplots(figsize=(5.8, 3.2), facecolor="white")
    for ch in range(n_ch):
        ax.plot(t, trace[:, ch] + ch * offset, color=colors[ch], lw=0.45, alpha=0.92)
    ax.set_title(f"Raw shorted-input noise ({seconds:g} s)", fontsize=7.5, pad=2)
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel("Channel offset (µV)", fontsize=7)
    ax.set_yticks(np.arange(n_ch) * offset)
    ax.set_yticklabels([f"Ch {i + 1}" for i in range(n_ch)])
    style_axes(ax, grid=False)
    ax.text(0.99, 0.02, "No interpolation across packet-loss gaps", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.8, color="#626B80")
    fig.tight_layout(pad=0.45)
    save_figure(fig, path)


def plot_psd(f, p, low, high, path, colors, smooth_hz):
    f_band, center, lower, upper = summarize_psd_band(f, p, low, high, smooth_hz)

    fig, ax = plt.subplots(figsize=(4.9, 2.3), facecolor="white")
    ax.fill_between(f_band, lower, upper, color=PSD_FILL, alpha=0.16, linewidth=0,
                    label="Channel IQR (log-domain)")
    ax.plot(f_band, center, color=PSD_COLOR, lw=1.25, label="Median PSD")
    ax.set_yscale("log")
    style_log_yaxis(ax)
    ax.set_xlim(low, high)
    ax.set_title("Shorted-input noise PSD", fontsize=7.5, pad=2)
    ax.set_xlabel("Frequency (Hz)", fontsize=7)
    ax.set_ylabel("PSD (µV²/Hz)", fontsize=7)
    style_axes(ax, grid=False)
    ax.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.4)
    ax.text(0.02, 0.04, f"{smooth_hz:g} Hz display smoothing, {low:g}-{high:g} Hz",
            transform=ax.transAxes, fontsize=5.6, color="#626B80")
    fig.tight_layout(pad=0.45)
    save_figure(fig, path)


def plot_rms_box(rms_windows, low, high, path, colors):
    n_win, n_ch = rms_windows.shape
    fig, ax = plt.subplots(figsize=(4.9, 2.45), facecolor="white")
    box = ax.boxplot([rms_windows[:, c] for c in range(n_ch)], widths=0.46, patch_artist=True,
                     showfliers=False,
                     medianprops={"color": MEDIAN_COLOR, "linewidth": 0.9},
                     whiskerprops={"color": MEDIAN_COLOR, "linewidth": 0.75},
                     capprops={"color": MEDIAN_COLOR, "linewidth": 0.75},
                     boxprops={"edgecolor": MEDIAN_COLOR, "linewidth": 0.7})
    for b, color in zip(box["boxes"], colors):
        b.set_facecolor(color)
        b.set_alpha(0.26)
    for ch in range(n_ch):
        offsets = np.linspace(-0.08, 0.08, n_win) if n_win > 1 else np.array([0.0])
        ax.scatter(np.full(n_win, ch + 1) + offsets, rms_windows[:, ch],
                   s=5, color="#59627A", alpha=0.32, linewidths=0, zorder=3)
    ax.set_title(f"Windowed RMS ({low:g}-{high:g} Hz)", fontsize=7.5, pad=2)
    ax.set_xlabel("Channel", fontsize=7)
    ax.set_ylabel("RMS noise (µV)", fontsize=7)
    ax.set_xticks(np.arange(1, n_ch + 1))
    ax.set_xticklabels([f"Ch {i + 1}" for i in range(n_ch)])
    style_axes(ax, grid=False)
    ax.text(0.99, 0.02, f"{n_win} clean windows; packet-loss boundaries excluded", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5, color="#626B80")
    fig.tight_layout(pad=0.45)
    save_figure(fig, path)


def plot_rms_bar(rms_windows, low, high, path, colors):
    rms_mean = np.mean(rms_windows, axis=0)
    rms_sd = np.std(rms_windows, axis=0, ddof=1) if rms_windows.shape[0] > 1 else np.zeros(rms_windows.shape[1])
    x = np.arange(1, len(rms_mean) + 1)
    fig, ax = plt.subplots(figsize=(4.9, 2.35), facecolor="white")
    bars = ax.bar(x, rms_mean, width=0.36, color=colors, edgecolor=colors, linewidth=0.45, alpha=0.28,
                  yerr=rms_sd, capsize=4,
                  error_kw={"ecolor": MEDIAN_COLOR, "elinewidth": 0.9, "capthick": 0.9})
    pad = max(float(np.max(rms_mean) * 0.02), 0.01)
    for b, value in zip(bars, rms_mean):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, f"{value:.2f}",
                ha="center", va="bottom", fontsize=5.5, color=TEXT_COLOR)
    ax.set_title(f"Per-channel RMS ({low:g}-{high:g} Hz)", fontsize=7.5, pad=2)
    ax.set_xlabel("Channel", fontsize=7)
    ax.set_ylabel("Median RMS noise (µV)", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Ch {i}" for i in x])
    style_axes(ax, grid=False)
    ax.text(0.99, 0.02, "Narrow bars: median; error bars: 25th-75th percentile", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5, color="#626B80")
    fig.tight_layout(pad=0.45)
    save_figure(fig, path)


def plot_summary_figure(f, p, rms_windows, low, high, path, smooth_hz):
    f_band, center, lower, upper = summarize_psd_band(f, p, low, high, smooth_hz)

    psd_center = -np.log(center)
    psd_lower = -np.log(upper)
    psd_upper = -np.log(lower)

    rms_plot_values = []
    for channel_index in range(rms_windows.shape[1]):
        values = rms_windows[:, channel_index]
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            mask = (values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)
            filtered = values[mask]
            values = filtered if filtered.size else values
        rms_plot_values.append(values)

    rms_mean = np.asarray([np.mean(values) for values in rms_plot_values])
    rms_sd = np.asarray([
        np.std(values, ddof=1) if len(values) > 1 else 0.0
        for values in rms_plot_values
    ])
    x = np.arange(1, len(rms_mean) + 1)

    fig = plt.figure(figsize=(3.65, 2.75), facecolor="white")
    # One shared drawing area: top/left axes show PSD vs frequency;
    # bottom/right axes show RMS by channel.
    rect = [0.21, 0.23, 0.63, 0.58]
    ax_psd = fig.add_axes(rect)
    ax_rms = fig.add_axes(rect, frameon=False)
    ax_rms.set_frame_on(True)
    ax_rms.patch.set_alpha(0.0)
    ax_rms.patch.set_visible(False)

    ax_psd.fill_between(f_band, psd_lower, psd_upper, color=PSD_FILL, alpha=0.16,
                        linewidth=0, label="Channel IQR (-ln)")
    ax_psd.plot(f_band, psd_center, color=PSD_COLOR, lw=1.25,
                label="Median PSD")
    ax_psd.set_ylim(7.7, 8.1)
    psd_ticks = np.arange(7.7, 8.1 + 0.000001, 0.1)
    ax_psd.set_yticks(psd_ticks)
    ax_psd.set_yticklabels([f"{tick:.1f}" for tick in psd_ticks], fontsize=5.4)
    ax_psd.set_xlim(low, high)
    ax_psd.set_xlabel("Frequency (Hz)", fontsize=7, labelpad=2)
    ax_psd.set_ylabel("PSD (µV²/Hz)", fontsize=7, labelpad=18)
    ax_psd.set_ylabel(r"PSD (-ln $\mu V^2/Hz$)", fontsize=7, labelpad=8)
    ax_psd.xaxis.set_label_position("top")
    ax_psd.xaxis.tick_top()
    ax_psd.tick_params(
        axis="x", top=True, labeltop=True, bottom=False, labelbottom=False,
        labelsize=6.2, width=0.7, length=2.5, pad=1.2,
    )
    ax_psd.tick_params(axis="y", labelsize=6.2, width=0.7, length=2.5, pad=1.2)
    ax_psd.grid(False)
    ax_psd.spines["left"].set_visible(True)
    ax_psd.spines["top"].set_visible(True)
    ax_psd.spines["right"].set_visible(False)
    ax_psd.spines["bottom"].set_visible(False)
    for side in ("left", "top"):
        ax_psd.spines[side].set_color(TEXT_COLOR)
        ax_psd.spines[side].set_linewidth(0.7)
    ax_psd.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=1.2)

    rms_box_colors = [RMS_COLORS[index % len(RMS_COLORS)] for index in range(rms_windows.shape[1])]
    ax_rms.bar(
        x,
        rms_mean,
        width=0.38,
        color=rms_box_colors,
        edgecolor=rms_box_colors,
        linewidth=0.55,
        alpha=0.22,
        zorder=1,
    )
    ax_rms.errorbar(
        x,
        rms_mean,
        yerr=rms_sd,
        fmt="none",
        ecolor=MEDIAN_COLOR,
        elinewidth=1.75,
        capsize=4.0,
        capthick=1.75,
        zorder=6,
    )
    for channel_index in range(rms_windows.shape[1]):
        values = rms_plot_values[channel_index]
        if len(values) > 1:
            base = np.asarray([-0.145, 0.145, -0.085, 0.085, -0.025, 0.025, -0.115, 0.115], dtype=float)
            offsets = np.resize(base, len(values))
            offsets = offsets - float(np.mean(offsets))
        else:
            offsets = np.array([0.0])
        ax_rms.scatter(
            np.full(len(values), x[channel_index]) + offsets,
            values,
            s=4.2,
            color=("#6f7397" if channel_index % 2 == 0 else "#b8746b"),
            alpha=0.58,
            edgecolors="white",
            linewidths=0.08,
            zorder=3,
        )
    ax_rms.set_xlabel("Channel", fontsize=7)
    ax_rms.set_ylabel("RMS (µV)", fontsize=7)
    ax_rms.set_ylabel("RMS (uV)", fontsize=7, labelpad=7)
    ax_rms.yaxis.set_label_position("right")
    ax_rms.yaxis.tick_right()
    ax_rms.set_xlim(0.45, len(rms_mean) + 0.55)
    ax_rms.set_ylim(0.15, 0.25)
    ax_rms.set_yticks(np.arange(0.15, 0.25 + 0.000001, 0.025))
    ax_rms.set_xticks(x)
    ax_rms.set_xticklabels([f"Ch {i}" for i in x], fontsize=5.8, rotation=35, ha="right")
    ax_rms.tick_params(axis="x", bottom=True, labelbottom=True, top=False, labeltop=False,
                       labelsize=5.8, width=0.7, length=2.5, pad=1.0)
    ax_rms.tick_params(axis="y", right=True, labelright=True, left=False, labelleft=False,
                       labelsize=6.2, width=0.7, length=2.5, pad=1.2)
    ax_rms.grid(False)
    ax_rms.spines["bottom"].set_visible(True)
    ax_rms.spines["right"].set_visible(True)
    ax_rms.spines["right"].set_position(("axes", 1.0))
    ax_rms.spines["right"].set_zorder(10)
    ax_rms.spines["left"].set_visible(False)
    ax_rms.spines["top"].set_visible(False)
    for side in ("bottom", "right"):
        ax_rms.spines[side].set_color(TEXT_COLOR)
        ax_rms.spines[side].set_linewidth(0.7)

    fig.text(0.21, 0.055, "Bars: RMS mean; error bars: SD; outliers removed",
             fontsize=5.2, color="#626B80")
    save_figure(fig, path)


def export_plot_data(out, frequency, psd, windows, low, high, smooth_hz):
    import pandas as pd
    pd.DataFrame(np.column_stack([frequency, psd]),
                 columns=['frequency_hz'] + [f'Ch{i+1}_psd_uv2_per_hz' for i in range(psd.shape[1])]).to_csv(out/'psd_channels.csv', index=False)
    f, center, lower, upper = summarize_psd_band(frequency, psd, low, high, smooth_hz)
    pd.DataFrame(dict(frequency_hz=f, median_psd=center, q25_psd=lower, q75_psd=upper,
                     plotted_center=-np.log(center), plotted_lower=-np.log(upper),
                     plotted_upper=-np.log(lower))).to_csv(out/'psd_plot.csv', index=False)
    rows=[]; summary=[]
    for ch in range(windows.shape[1]):
        x=windows[:,ch]; q1,q3=np.percentile(x,[25,75]); iqr=q3-q1
        keep=(x>=q1-1.5*iqr)&(x<=q3+1.5*iqr) if iqr>0 else np.ones(len(x),bool)
        if not keep.any(): keep[:]=True
        for i,value in enumerate(x): rows.append(dict(channel=f'Ch {ch+1}',window_index=i,rms_uv=value,retained_for_plot=bool(keep[i])))
        summary.append(dict(channel=f'Ch {ch+1}',mean_uv=x[keep].mean(),sample_sd_uv=x[keep].std(ddof=1) if keep.sum()>1 else 0,n=int(keep.sum())))
    pd.DataFrame(rows).to_csv(out/'rms_windows.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'rms_plot.csv',index=False)


def write_csv(path, full_rms, windows, valid_fraction, n_gaps):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["channel", "whole_record_rms_uv", "median_window_rms_uv", "q25_window_rms_uv",
                    "q75_window_rms_uv", "mean_window_rms_uv", "std_window_rms_uv", "n_clean_windows",
                    "valid_sample_fraction_all_channels", "detected_timestamp_gaps"])
        for ch in range(len(full_rms)):
            x = windows[:, ch]
            w.writerow([f"Ch {ch + 1}", f"{full_rms[ch]:.6f}", f"{np.median(x):.6f}",
                        f"{np.percentile(x, 25):.6f}", f"{np.percentile(x, 75):.6f}",
                        f"{np.mean(x):.6f}", f"{np.std(x, ddof=1) if len(x) > 1 else 0:.6f}",
                        len(x), f"{valid_fraction:.6f}", n_gaps])


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate shorted-input noise from an 8-channel HDF5 recording.")
    p.add_argument("--h5", type=Path, required=True)
    p.add_argument("--fs", type=float, default=1000.0)
    p.add_argument("--output-dir", type=Path, default=Path("shorted_noise_results"))
    p.add_argument("--data-dataset", default=None, help="Explicit HDF5 path to EEG/ECoG data if needed.")
    p.add_argument("--timestamp-dataset", default=None, help="Explicit HDF5 path to timestamps if available.")
    p.add_argument("--ignore-timestamps", action="store_true",
                   help="Analyze stored samples on a uniform sample grid and do not split at timestamp gaps.")
    p.add_argument("--timestamp-unit", choices=["auto", "s", "ms", "us", "ns", "samples"], default="auto")
    p.add_argument("--channels", type=int, default=8)
    p.add_argument("--input-unit", choices=["uv", "mv", "v", "counts"], default="uv")
    p.add_argument("--lsb-uv", type=float, default=None, help="Optional conversion factor in µV/count.")
    p.add_argument("--vref", type=float, default=4.5)
    p.add_argument("--gain", type=float, default=24.0)
    p.add_argument("--lowcut", type=float, default=0.5)
    p.add_argument("--highcut", type=float, default=100.0)
    p.add_argument("--trace-seconds", type=float, default=10.0)
    p.add_argument("--rms-window-seconds", type=float, default=5.0)
    p.add_argument("--psd-nperseg", type=int, default=4096)
    p.add_argument("--psd-smooth-hz", type=float, default=16.0,
                   help="Frequency smoothing width for PSD curve in Hz.")
    p.add_argument("--gap-factor", type=float, default=1.8)
    p.add_argument("--png-only", action="store_true")
    return p.parse_args()


PNG_ONLY = False


def main():
    global PNG_ONLY
    args = parse_args()
    PNG_ONLY = args.png_only
    set_style()
    if not args.h5.exists():
        raise FileNotFoundError(args.h5)
    if args.fs <= 0:
        raise ValueError("--fs must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.h5, "r") as h5:
        data_path = choose_data_dataset(h5, args.data_dataset, args.channels)
        raw = orient_data(np.asarray(h5[data_path][...]), args.channels)
        if args.ignore_timestamps:
            timestamp_path = None
            raw_timestamps = None
        else:
            timestamp_path = choose_timestamp_dataset(h5, args.timestamp_dataset, len(raw))
            raw_timestamps = np.asarray(h5[timestamp_path][...]) if timestamp_path else None

    data_uv = to_uv(raw, args.input_unit, args.lsb_uv, args.vref, args.gain)
    timestamps_s = None
    timestamp_unit = None
    if raw_timestamps is not None:
        timestamps_s, timestamp_unit = convert_timestamps_to_seconds(raw_timestamps, args.fs, args.timestamp_unit)

    segments, valid, n_gaps = continuous_segments(data_uv, timestamps_s, args.fs, args.gap_factor)
    if not segments:
        raise RuntimeError("No valid continuous segments were found.")

    trace_n_requested = int(round(args.trace_seconds * args.fs))
    longest_segment = max(hi - lo for lo, hi in segments)
    trace_n = min(trace_n_requested, longest_segment)
    if trace_n < 2:
        raise RuntimeError("No continuous segment is long enough for a raw trace plot.")
    if trace_n < trace_n_requested:
        print(f"Requested trace length is unavailable; using longest continuous segment ({trace_n / args.fs:g} s).")
    possible = [(hi - lo, lo, hi) for lo, hi in segments if hi - lo >= trace_n]
    _, trace_lo, _ = max(possible)
    trace = data_uv[trace_lo:trace_lo + trace_n]

    frequency, psd = mean_psd(data_uv, segments, args.fs, args.psd_nperseg)
    rms_window_seconds = min(args.rms_window_seconds, max(0.1, (longest_segment / args.fs) / 4.0))
    if rms_window_seconds < args.rms_window_seconds:
        print(f"Requested RMS window is unavailable; using {rms_window_seconds:g} s based on the file's longest continuous segment.")
    full_rms, rms_windows = rms_metrics(data_uv, segments, args.fs, args.lowcut, args.highcut,
                                        rms_window_seconds)
    colors = [PALETTE[i % len(PALETTE)] for i in range(args.channels)]

    export_plot_data(args.output_dir, frequency, psd, rms_windows,
                     args.lowcut, args.highcut, args.psd_smooth_hz)
    plot_summary_figure(frequency, psd, rms_windows, args.lowcut, args.highcut,
                        args.output_dir / "summary_figure.png", args.psd_smooth_hz)
    write_csv(args.output_dir / "rms_summary.csv", full_rms, rms_windows, float(valid.mean()), n_gaps)

    report = [
        "Shorted-input noise test report", "=" * 34,
        f"Input file: {args.h5}",
        f"Data dataset: {data_path}",
        f"Timestamp dataset: {timestamp_path or 'not found / not used'}",
        f"Timestamp handling: {'ignored; uniform sample grid' if args.ignore_timestamps else 'used when available'}",
        f"Timestamp unit: {timestamp_unit or 'not applicable'}",
        f"Sampling rate: {args.fs:g} Hz", f"Channels: {args.channels}",
        f"RMS band: {args.lowcut:g}-{args.highcut:g} Hz",
        f"Valid sample fraction: {valid.mean():.4%}",
        f"Detected timestamp gaps: {n_gaps}",
        f"Continuous segments used: {len(segments)}", "",
        "Whole-record band-limited RMS (uV):",
    ]
    report.extend([f"  Ch {i + 1}: {v:.4f}" for i, v in enumerate(full_rms)])
    report.extend(["", "No samples were interpolated across packet-loss gaps.",
                   "Without timestamps/sequence counters, packet loss removed from the stored array cannot be reconstructed."])
    (args.output_dir / "report.txt").write_text("\n".join(report), encoding="utf-8")

    print(f"Finished. Results saved to: {args.output_dir.resolve()}")
    print("Whole-record RMS (uV, band-limited):")
    for i, val in enumerate(full_rms, start=1):
        print(f"  Ch {i}: {val:.4f}")


if __name__ == "__main__":
    main()
