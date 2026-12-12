from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.signal import butter, decimate, detrend, filtfilt, iirnotch, sosfiltfilt, welch
from specparam import SpectralModel


# Repository-relative defaults; the analysis-project absolute paths used in the
# original working copy were replaced. Analysis parameters are unchanged. Only
# `001-...` from RELEASE_RECORDINGS is released, so the batch run covers one of
# the seven originally processed recordings.
REPRO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPRO_ROOT / "data/fig5" / "inputs" / "ssvep"
OUTPUT_ROOT = REPRO_ROOT / "result/fig5" / "batch_ch7_split_subplots_000_to_006_4s_welch"
RECORDING_DIRS = (
    "000-20260520_182022_5_before",
    "001-20260520_182913_5_full_sparkle_1min_5Hz",
    "002-20260520_183518_5_fullsparkle_1min_1Hz",
    "003-20260520_184955_5_verticalsparkle_1min_5Hz",
    "004-20260520_184701_5_horizonsparkle_5Hz",
    "005-20260520_184124_5_verticalswitch_1min_5Hz",
    "006-20260520_185654_5_15Hz",
)

CHANNEL_LABELS = ("Ch1-Ch8", "Ch2", "Ch3", "Ch4", "Ch5", "Ch6", "Ch7")
CH7_INDEX = CHANNEL_LABELS.index("Ch7")
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
FILTER_ORDER = 4
ARTIFACT_THRESHOLD = 700.0
WELCH_SEGMENT_SECONDS = 4.0
WELCH_OVERLAP = 0.5
PSD_RANGE_HZ = (1.0, 40.0)
TARGET_HARMONICS_HZ = (5.25, 10.50, 15.75, 21.00, 26.25, 31.50)
PEAK_HALF_WIDTH_HZ = 0.05
PEAK_SEARCH_HALF_WIDTH_HZ = 0.4
NOISE_HALF_WIDTH_HZ = 0.25
STACK_CYCLE_COUNT = 5
CLEAN_START_OFFSET_SECONDS = 2.0
EDGE_TRIM_SECONDS = 10.0
EDGE_TRIM_PAD_SECONDS = 0.5
EDGE_ROBUST_SIGMA = 12.0
EDGE_MIN_THRESHOLD = 150.0
STACK_PLOT_SAMPLE_RATE_HZ = 500.0
DECIMATED_SAMPLE_RATE_HZ = 500.0
SCI_BLUE = "#a1a9d0"
SCI_CORAL = "#f0988c"
SCI_PURPLE = "#b883d3"
SCI_GRAY = "#9e9e9e"
SCI_CYAN_LIGHT = "#cfeaf1"
SCI_LAVENDER = "#c4a5de"
SCI_PINK = "#f6cae5"
SCI_TEAL = "#96cccb"


def estimate_sample_rate(timestamps: np.ndarray) -> float:
    diffs = np.diff(np.asarray(timestamps, dtype=float))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("No positive timestamp intervals were found.")
    return float(1.0 / np.median(diffs))


def load_h5(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with h5py.File(path, "r") as h5_file:
        eeg = np.asarray(h5_file["eeg_channels"], dtype=float)
        timestamps = np.asarray(h5_file["eeg_timestamps"], dtype=float)
    if eeg.ndim != 2 or eeg.shape[1] < 8:
        raise ValueError(f"Expected EEG data with at least 8 channels, got {eeg.shape}.")
    return eeg, timestamps, estimate_sample_rate(timestamps)


def make_analysis_channels(eeg: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            eeg[:, 0] - eeg[:, 7],
            eeg[:, 1],
            eeg[:, 2],
            eeg[:, 3],
            eeg[:, 4],
            eeg[:, 5],
            eeg[:, 6],
        )
    )


def notch_filter(data: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    if NOTCH_HZ >= sample_rate_hz / 2.0:
        return data
    b, a = iirnotch(w0=NOTCH_HZ, Q=NOTCH_Q, fs=sample_rate_hz)
    return filtfilt(b, a, data, axis=0)


def bandpass_filter(data: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    high = min(HIGHCUT_HZ, sample_rate_hz * 0.475)
    sos = butter(
        FILTER_ORDER,
        [LOWCUT_HZ, high],
        btype="bandpass",
        fs=sample_rate_hz,
        output="sos",
    )
    return sosfiltfilt(sos, data, axis=0)


def interpolate_artifacts(data: np.ndarray) -> np.ndarray:
    cleaned = data.copy()
    x = np.arange(cleaned.shape[0])
    for channel_index in range(cleaned.shape[1]):
        channel = cleaned[:, channel_index]
        valid = np.isfinite(channel) & (np.abs(channel) < ARTIFACT_THRESHOLD)
        if np.all(valid):
            continue
        if not np.any(valid):
            cleaned[:, channel_index] = 0.0
            continue
        cleaned[:, channel_index] = np.interp(x, x[valid], channel[valid])
    return cleaned


def preprocess(analysis_channels: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    filtered = bandpass_filter(notch_filter(analysis_channels, sample_rate_hz), sample_rate_hz)
    artifact_mask = np.isfinite(filtered) & (np.abs(filtered) < ARTIFACT_THRESHOLD)
    return interpolate_artifacts(filtered), artifact_mask


def longest_clean_interval(clean_mask: np.ndarray) -> tuple[int, int]:
    clean = np.asarray(clean_mask, dtype=bool)
    if not np.any(clean):
        return 0, clean.size
    padded = np.concatenate(([False], clean, [False]))
    changes = np.diff(padded.astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    idx = int(np.argmax(ends - starts))
    return int(starts[idx]), int(ends[idx])


def trim_edge_extremes(
    signal: np.ndarray,
    clean_start: int,
    clean_end: int,
    sample_rate_hz: float,
) -> tuple[int, int]:
    segment = signal[clean_start:clean_end]
    finite = segment[np.isfinite(segment)]
    if finite.size < 4:
        return clean_start, clean_end

    center = float(np.nanmedian(finite))
    abs_dev = np.abs(finite - center)
    mad_sigma = 1.4826 * float(np.nanmedian(abs_dev))
    threshold = min(
        ARTIFACT_THRESHOLD,
        max(EDGE_MIN_THRESHOLD, float(np.nanmedian(abs_dev)) + EDGE_ROBUST_SIGMA * mad_sigma),
    )
    centered = np.abs(segment - center)
    edge_samples = min(segment.size, int(round(EDGE_TRIM_SECONDS * sample_rate_hz)))
    if edge_samples <= 0:
        return clean_start, clean_end
    pad_samples = int(round(EDGE_TRIM_PAD_SECONDS * sample_rate_hz))

    head_bad = np.flatnonzero(centered[:edge_samples] > threshold)
    if head_bad.size:
        clean_start += int(head_bad[-1]) + 1 + pad_samples
        segment = signal[clean_start:clean_end]
        centered = np.abs(segment - center)
        edge_samples = min(segment.size, edge_samples)

    tail_bad = np.flatnonzero(centered[-edge_samples:] > threshold)
    if tail_bad.size:
        clean_end = clean_end - edge_samples + int(tail_bad[0]) - pad_samples

    if clean_end <= clean_start:
        return clean_start, clean_start + max(1, segment.size)
    return clean_start, clean_end


def decimate_to_500hz(
    signal: np.ndarray,
    time_s: np.ndarray,
    sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    decimation_factor = sample_rate_hz / DECIMATED_SAMPLE_RATE_HZ
    rounded_factor = int(round(decimation_factor))
    if rounded_factor < 1 or not np.isclose(decimation_factor, rounded_factor, rtol=0.0, atol=1e-3):
        raise ValueError(
            f"Expected an integer decimation factor from {sample_rate_hz:.6f} Hz "
            f"to {DECIMATED_SAMPLE_RATE_HZ:.1f} Hz, got {decimation_factor:.6f}."
        )
    if rounded_factor == 1:
        return signal, time_s, sample_rate_hz
    decimated_signal = decimate(
        signal,
        q=rounded_factor,
        ftype="fir",
        zero_phase=True,
    )
    decimated_time_s = time_s[0] + np.arange(decimated_signal.size, dtype=float) / DECIMATED_SAMPLE_RATE_HZ
    return decimated_signal, decimated_time_s, DECIMATED_SAMPLE_RATE_HZ


def compute_welch(signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(signal.size, int(round(WELCH_SEGMENT_SECONDS * sample_rate_hz)))
    nperseg = max(256, nperseg)
    noverlap = int(round(nperseg * WELCH_OVERLAP))
    freqs, psd = welch(
        signal,
        fs=sample_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    keep = (freqs >= PSD_RANGE_HZ[0]) & (freqs <= PSD_RANGE_HZ[1])
    return freqs[keep], psd[keep]


def fit_specparam(freqs: np.ndarray, psd: np.ndarray) -> SpectralModel:
    model = SpectralModel(
        aperiodic_mode="fixed",
        peak_width_limits=(0.2, 4.0),
        max_n_peaks=12,
        min_peak_height=0.05,
        verbose=False,
    )
    model.fit(freqs, psd)
    return model


def periodic_components(
    psd: np.ndarray,
    model: SpectralModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log_psd = np.log10(np.maximum(psd, np.finfo(float).tiny))
    aperiodic_log10 = np.asarray(model.results.model._ap_fit, dtype=float)
    modeled_log10 = np.asarray(model.results.model.modeled_spectrum, dtype=float)
    periodic_log10 = log_psd - aperiodic_log10
    periodic_linear = psd - np.power(10.0, aperiodic_log10)
    return log_psd, aperiodic_log10, modeled_log10, periodic_linear, periodic_log10


def harmonic_rows(freqs: np.ndarray, periodic_linear: np.ndarray) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    freq_step = float(np.nanmedian(np.diff(freqs))) if freqs.size > 1 else 0.0
    bin_tolerance_hz = max(freq_step * 0.1, 1e-9)
    for harmonic_index, target_hz in enumerate(TARGET_HARMONICS_HZ, start=1):
        peak_mask = np.abs(freqs - target_hz) <= PEAK_SEARCH_HALF_WIDTH_HZ
        if not np.any(peak_mask):
            nearest = int(np.argmin(np.abs(freqs - target_hz)))
            peak_mask = np.zeros_like(freqs, dtype=bool)
            peak_mask[nearest] = True
        peak_candidates = np.flatnonzero(peak_mask)
        peak_index = peak_candidates[int(np.nanargmax(periodic_linear[peak_candidates]))]
        peak_hz = float(freqs[peak_index])
        peak_value = float(periodic_linear[peak_index])
        noise_mask = (
            (np.abs(freqs - peak_hz) <= NOISE_HALF_WIDTH_HZ + bin_tolerance_hz)
            & (np.abs(freqs - peak_hz) > PEAK_HALF_WIDTH_HZ)
            & np.isfinite(periodic_linear)
        )
        noise_values = periodic_linear[noise_mask]
        noise_abs = float(np.nanmedian(np.abs(noise_values))) if noise_values.size else np.nan
        snr = float(peak_value / noise_abs) if np.isfinite(noise_abs) and noise_abs > 0 else np.nan
        snr_db = float(10.0 * np.log10(snr)) if np.isfinite(snr) and snr > 0 else np.nan
        rows.append(
            {
                "harmonic": float(harmonic_index),
                "target_hz": float(target_hz),
                "measured_hz": peak_hz,
                "absolute_periodic_psd": peak_value,
                "local_noise_abs_median": noise_abs,
                "snr_ratio": snr,
                "snr_db": snr_db,
            }
        )
    return rows


def non_overlapping_cycle_windows(
    data: np.ndarray,
    sample_rate_hz: float,
    frequency_hz: float,
    cycle_count: int = STACK_CYCLE_COUNT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window_seconds = cycle_count / frequency_hz
    window_samples = max(4, int(round(window_seconds * sample_rate_hz)))
    starts = np.arange(0, len(data) - window_samples + 1, window_samples, dtype=int)
    if starts.size == 0:
        time_s = np.arange(window_samples) / sample_rate_hz
        return time_s, np.empty((0, window_samples)), np.full(window_samples, np.nan)
    windows = np.vstack([data[start:start + window_samples] for start in starts])
    time_s = np.arange(window_samples) / sample_rate_hz
    return time_s, windows, windows.mean(axis=0)


def single_sided_fft(data: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 4:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    centered = detrend(finite - np.mean(finite), type="linear")
    window = np.hanning(centered.size)
    spectrum = np.fft.rfft(centered * window)
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / sample_rate_hz)
    amplitude = np.abs(spectrum) * 2.0 / np.sum(window)
    if amplitude.size:
        amplitude[0] /= 2.0
    return freqs, amplitude


def resample_stack_for_plot(
    time_s: np.ndarray,
    windows: np.ndarray,
    mean_waveform: np.ndarray,
    target_sample_rate_hz: float = STACK_PLOT_SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if time_s.size < 2 or windows.size == 0:
        return time_s, windows, mean_waveform
    duration_s = float(time_s[-1])
    sample_count = max(2, int(np.floor(duration_s * target_sample_rate_hz)) + 1)
    plot_time_s = np.arange(sample_count, dtype=float) / target_sample_rate_hz
    plot_time_s = plot_time_s[plot_time_s <= duration_s]
    if plot_time_s.size < 2:
        return time_s, windows, mean_waveform
    plot_windows = np.vstack(
        [
            np.interp(plot_time_s, time_s, window)
            for window in windows
        ]
    )
    plot_mean = np.interp(plot_time_s, time_s, mean_waveform)
    return plot_time_s, plot_windows, plot_mean


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def remove_box_spines(fig: plt.Figure) -> None:
    for ax in fig.axes:
        for name, spine in ax.spines.items():
            if name == "top":
                spine.set_visible(False)
            elif name == "right" and not ax.yaxis.get_ticks_position() == "right":
                spine.set_visible(False)
            else:
                spine.set_color(SCI_GRAY)
                spine.set_linewidth(0.8)


def save_figure(fig: plt.Figure, path: Path, dpi: int = 180) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    remove_box_spines(fig)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_combined_subplots(output_dir: Path, recording_name: str, subplot_paths: list[Path]) -> Path:
    fig, axes = plt.subplots(3, 3, figsize=(21, 16), constrained_layout=True)
    flat_axes = axes.ravel()
    for ax, image_path in zip(flat_axes, subplot_paths, strict=False):
        image = plt.imread(image_path)
        ax.imshow(image)
        ax.set_title(image_path.stem, fontsize=10)
        ax.set_axis_off()
    for ax in flat_axes[len(subplot_paths):]:
        ax.set_axis_off()
    fig.suptitle(f"{recording_name} | Ch7 split-subplot overview", fontsize=18)
    return save_figure(fig, output_dir / "00_Ch7_all_subplots_combined.png", dpi=160)


def remove_stale_peak_marked_outputs(output_dir: Path) -> None:
    for filename in (
        "04b_Ch7_5p25Hz_nonoverlap_5cycle_stack_peak_marked.png",
        "05b_Ch7_10p50Hz_nonoverlap_5cycle_stack_peak_marked.png",
        "Ch7_5p25Hz_stack_cycle_peaks.csv",
        "Ch7_10p50Hz_stack_cycle_peaks.csv",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()


def plot_time_signal(
    output_dir: Path,
    recording_name: str,
    segment_time: np.ndarray,
    segment: np.ndarray,
    sample_rate_hz: float,
) -> Path:
    fig, ax = plt.subplots(figsize=(14, 4.8), constrained_layout=True)
    ax.plot(segment_time, segment, color=SCI_BLUE, linewidth=0.55)
    ax.axhline(0, color=SCI_GRAY, linewidth=0.8, alpha=0.45)
    ax.set_title(f"{recording_name} | Ch7 continuous preprocessed analysis segment | fs={sample_rate_hz:.2f} Hz")
    ax.set_xlabel("Original recording time (s)")
    ax.set_ylabel("Ch7 amplitude")
    ax.grid(True, alpha=0.25)
    return save_figure(fig, output_dir / "01_Ch7_continuous_time_signal.png")


def plot_welch_specparam(
    output_dir: Path,
    recording_name: str,
    freqs: np.ndarray,
    log_psd: np.ndarray,
    aperiodic_log10: np.ndarray,
    modeled_log10: np.ndarray,
    periodic_linear: np.ndarray,
    rows: list[dict[str, float]],
    model: SpectralModel,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
    ax.plot(freqs, log_psd, color=SCI_BLUE, linewidth=1.15, label="Original Welch PSD")
    ax.plot(freqs, aperiodic_log10, color=SCI_GRAY, linewidth=1.1, label="1/f fit")
    ax.plot(freqs, modeled_log10, color=SCI_CORAL, linewidth=1.0, label="Full specparam model")
    periodic_axis = ax.twinx()
    periodic_axis.plot(freqs, periodic_linear, color=SCI_TEAL, linewidth=0.95, alpha=0.75, label="Periodic PSD")
    periodic_axis.axhline(0, color=SCI_TEAL, linewidth=0.75, alpha=0.35)
    for row in rows:
        ax.axvline(float(row["target_hz"]), color=SCI_CORAL, linewidth=0.8, alpha=0.35)
        periodic_axis.scatter(
            [float(row["measured_hz"])],
            [float(row["absolute_periodic_psd"])],
            color=SCI_PURPLE,
            s=28,
            zorder=3,
        )
    ax.set_xlim(PSD_RANGE_HZ)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("log10 PSD")
    periodic_axis.set_ylabel("Periodic PSD")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    right_handles, right_labels = periodic_axis.get_legend_handles_labels()
    ax.legend(handles + right_handles, labels + right_labels, loc="upper right")
    aperiodic = np.asarray(model.get_params("aperiodic"), dtype=float)
    ax.set_title(
        f"{recording_name} | Welch PSD + specparam | "
        f"offset={aperiodic[0]:.3f}, exponent={aperiodic[1]:.3f}, "
        f"R2={float(model.get_metrics('gof')):.3f}, error={float(model.get_metrics('error')):.3f}"
    )
    return save_figure(fig, output_dir / "02_Ch7_welch_specparam_periodic_psd.png")


def plot_harmonic_snr(output_dir: Path, recording_name: str, rows: list[dict[str, float]]) -> Path:
    labels = [f"{int(row['harmonic'])}x\n{row['target_hz']:.2f} Hz" for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.bar(labels, [row["snr_db"] for row in rows], color=SCI_TEAL, alpha=0.9)
    ax.axhline(0.0, color=SCI_GRAY, linewidth=0.8, alpha=0.55)
    ax.set_title(f"{recording_name} | Ch7 harmonic SNR from periodic PSD")
    ax.set_ylabel("Periodic SNR (dB)")
    ax.grid(True, axis="y", alpha=0.25)
    return save_figure(fig, output_dir / "03_Ch7_periodic_harmonic_snr.png")


def plot_cycle_stack(
    output_dir: Path,
    recording_name: str,
    frequency_hz: float,
    time_s: np.ndarray,
    windows: np.ndarray,
    mean_waveform: np.ndarray,
    filename: str,
) -> Path:
    plot_time_s, plot_windows, plot_mean = resample_stack_for_plot(time_s, windows, mean_waveform)
    fig, ax = plt.subplots(figsize=(10.5, 5), constrained_layout=True)
    for window in plot_windows:
        ax.plot(plot_time_s, window, color=SCI_LAVENDER, linewidth=0.35, alpha=0.08)
    ax.axhline(0, color=SCI_GRAY, linewidth=0.8, alpha=0.45)
    ax.set_title(
        f"{recording_name} | Ch7 non-overlapping {STACK_CYCLE_COUNT}-cycle stack "
        f"at {frequency_hz:.2f} Hz, n={len(windows)}, plot fs={STACK_PLOT_SAMPLE_RATE_HZ:.0f} Hz"
    )
    ax.set_xlabel("Time within stack window")
    ax.set_ylabel("Ch7 windows")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, STACK_CYCLE_COUNT / frequency_hz)
    step = 0.2 if (STACK_CYCLE_COUNT / frequency_hz) > 0.7 else 0.1
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}s"))
    finite = plot_windows[np.isfinite(plot_windows)]
    if finite.size:
        low, high = np.percentile(finite, [1, 99])
        margin = max((float(high) - float(low)) * 0.12, 1.0)
        ax.set_ylim(float(low) - margin, float(high) + margin)
    mean_axis = ax.twinx()
    mean_axis.plot(plot_time_s, plot_mean, color=SCI_GRAY, linewidth=2.0)
    mean_axis.set_ylabel("Mean Ch7", color=SCI_GRAY)
    mean_axis.tick_params(axis="y", colors=SCI_GRAY)
    finite_mean = plot_mean[np.isfinite(plot_mean)]
    if finite_mean.size:
        low = float(np.min(finite_mean))
        high = float(np.max(finite_mean))
        margin = max((high - low) * 0.12, 0.25)
        mean_axis.set_ylim(low - margin, high + margin)
    return save_figure(fig, output_dir / filename)


def cycle_extrema_rows(
    time_s: np.ndarray,
    mean_waveform: np.ndarray,
    frequency_hz: float,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    cycle_seconds = 1.0 / frequency_hz
    for cycle_index in range(STACK_CYCLE_COUNT):
        start_s = cycle_index * cycle_seconds
        end_s = (cycle_index + 1) * cycle_seconds
        in_cycle = (time_s >= start_s) & (time_s < end_s) & np.isfinite(mean_waveform)
        candidates = np.flatnonzero(in_cycle)
        if candidates.size == 0:
            continue
        peak_index = candidates[int(np.nanargmax(mean_waveform[candidates]))]
        trough_index = candidates[int(np.nanargmin(mean_waveform[candidates]))]
        rows.append(
            {
                "cycle": float(cycle_index + 1),
                "cycle_start_s": float(start_s),
                "cycle_end_s": float(end_s),
                "peak_time_s": float(time_s[peak_index]),
                "peak_amplitude": float(mean_waveform[peak_index]),
                "trough_time_s": float(time_s[trough_index]),
                "trough_amplitude": float(mean_waveform[trough_index]),
            }
        )
    return rows


def plot_cycle_stack_with_peaks(
    output_dir: Path,
    recording_name: str,
    frequency_hz: float,
    time_s: np.ndarray,
    windows: np.ndarray,
    mean_waveform: np.ndarray,
    filename: str,
    csv_filename: str,
) -> Path:
    extrema_rows = cycle_extrema_rows(time_s, mean_waveform, frequency_hz)
    write_csv(output_dir / csv_filename, extrema_rows)

    fig, ax = plt.subplots(figsize=(10.5, 5), constrained_layout=True)
    for window in windows:
        ax.plot(time_s, window, color=SCI_BLUE, linewidth=0.35, alpha=0.08)
    mean_axis = ax.twinx()
    mean_axis.plot(time_s, mean_waveform, color=SCI_GRAY, linewidth=2.2, label="Mean Ch7")
    cycle_seconds = 1.0 / frequency_hz
    for cycle_index in range(STACK_CYCLE_COUNT + 1):
        ax.axvline(cycle_index * cycle_seconds, color=SCI_GRAY, linestyle=":", linewidth=0.8, alpha=0.35)
    if extrema_rows:
        peak_times = [row["peak_time_s"] for row in extrema_rows]
        peak_values = [row["peak_amplitude"] for row in extrema_rows]
        trough_times = [row["trough_time_s"] for row in extrema_rows]
        trough_values = [row["trough_amplitude"] for row in extrema_rows]
        mean_axis.scatter(peak_times, peak_values, color=SCI_CORAL, s=54, marker="o", zorder=4, label="Positive peak")
        mean_axis.scatter(trough_times, trough_values, color=SCI_PURPLE, s=58, marker="v", zorder=4, label="Negative peak")
    ax.axhline(0, color=SCI_GRAY, linewidth=0.8, alpha=0.45)
    ax.set_title(
        f"{recording_name} | Ch7 peak-marked non-overlapping {STACK_CYCLE_COUNT}-cycle stack "
        f"at {frequency_hz:.2f} Hz, n={len(windows)}"
    )
    ax.set_xlabel("Time within stack window")
    ax.set_ylabel("Ch7 windows")
    mean_axis.set_ylabel("Mean Ch7", color=SCI_GRAY)
    mean_axis.tick_params(axis="y", colors=SCI_GRAY)
    ax.set_xlim(0, STACK_CYCLE_COUNT / frequency_hz)
    step = 0.2 if (STACK_CYCLE_COUNT / frequency_hz) > 0.7 else 0.1
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}s"))
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    mean_handles, mean_labels = mean_axis.get_legend_handles_labels()
    mean_axis.legend(handles + mean_handles, labels + mean_labels, loc="upper right")
    finite = windows[np.isfinite(windows)]
    if finite.size:
        low, high = np.percentile(finite, [1, 99])
        margin = max((float(high) - float(low)) * 0.16, 1.0)
        ax.set_ylim(float(low) - margin, float(high) + margin)
    finite_mean = mean_waveform[np.isfinite(mean_waveform)]
    if finite_mean.size:
        low = float(np.min(finite_mean))
        high = float(np.max(finite_mean))
        margin = max((high - low) * 0.08, 0.25)
        mean_axis.set_ylim(low - margin, high + margin)
    return save_figure(fig, output_dir / filename)


def plot_direct_fft(
    output_dir: Path,
    recording_name: str,
    fft_freqs: np.ndarray,
    fft_amp: np.ndarray,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    visible = fft_freqs <= HIGHCUT_HZ
    ax.plot(fft_freqs[visible], fft_amp[visible], color=SCI_BLUE, linewidth=1.1)
    for target in TARGET_HARMONICS_HZ:
        ax.axvline(target, color=SCI_CORAL, linewidth=0.8, alpha=0.3)
    ax.set_title(f"{recording_name} | Ch7 direct FFT of final analysis segment")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, HIGHCUT_HZ)
    ax.grid(True, alpha=0.25)
    return save_figure(fig, output_dir / "06_Ch7_direct_segment_fft.png")


def plot_stack_fft(
    output_dir: Path,
    recording_name: str,
    main_fft_freqs: np.ndarray,
    main_fft_amp: np.ndarray,
    h2_fft_freqs: np.ndarray,
    h2_fft_amp: np.ndarray,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    main_visible = main_fft_freqs <= HIGHCUT_HZ
    h2_visible = h2_fft_freqs <= HIGHCUT_HZ
    ax.plot(
        main_fft_freqs[main_visible],
        main_fft_amp[main_visible],
        label=f"{TARGET_HARMONICS_HZ[0]:.2f} Hz stack average FFT",
        color=SCI_BLUE,
        linewidth=1.2,
    )
    ax.plot(
        h2_fft_freqs[h2_visible],
        h2_fft_amp[h2_visible],
        label=f"{TARGET_HARMONICS_HZ[1]:.2f} Hz stack average FFT",
        color=SCI_CORAL,
        linewidth=1.2,
    )
    for target in TARGET_HARMONICS_HZ:
        ax.axvline(target, color=SCI_CORAL, linewidth=0.8, alpha=0.3)
    ax.set_title(f"{recording_name} | Ch7 FFT after non-overlapping 5-cycle stack averaging")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, HIGHCUT_HZ)
    ax.grid(True, alpha=0.25)
    ax.legend()
    return save_figure(fig, output_dir / "07_Ch7_stack_average_fft.png")


def analyze_one(data_h5: Path, output_root: Path) -> list[Path]:
    eeg, timestamps, sample_rate_hz = load_h5(data_h5)
    recording_name = data_h5.parent.name
    output_dir = output_root / recording_name
    output_dir.mkdir(parents=True, exist_ok=True)
    remove_stale_peak_marked_outputs(output_dir)

    analysis_channels = make_analysis_channels(eeg)
    filtered_clean, clean_mask = preprocess(analysis_channels, sample_rate_hz)
    clean_start, clean_end = longest_clean_interval(clean_mask[:, CH7_INDEX])
    offset_samples = int(round(CLEAN_START_OFFSET_SECONDS * sample_rate_hz))
    if clean_start + offset_samples < clean_end:
        clean_start += offset_samples

    ch7_signal = filtered_clean[:, CH7_INDEX]
    clean_start, clean_end = trim_edge_extremes(ch7_signal, clean_start, clean_end, sample_rate_hz)
    time_s = timestamps - timestamps[0]
    segment_1000hz = ch7_signal[clean_start:clean_end]
    segment_time_1000hz = time_s[clean_start:clean_end]
    segment, segment_time, analysis_sample_rate_hz = decimate_to_500hz(
        segment_1000hz,
        segment_time_1000hz,
        sample_rate_hz,
    )

    freqs, psd = compute_welch(segment, analysis_sample_rate_hz)
    model = fit_specparam(freqs, psd)
    log_psd, aperiodic_log10, modeled_log10, periodic_linear, periodic_log10 = periodic_components(psd, model)
    rows = harmonic_rows(freqs, periodic_linear)

    main_t, main_windows, main_mean = non_overlapping_cycle_windows(segment, analysis_sample_rate_hz, TARGET_HARMONICS_HZ[0])
    h2_t, h2_windows, h2_mean = non_overlapping_cycle_windows(segment, analysis_sample_rate_hz, TARGET_HARMONICS_HZ[1])
    direct_fft_freqs, direct_fft_amp = single_sided_fft(segment, analysis_sample_rate_hz)
    main_fft_freqs, main_fft_amp = single_sided_fft(main_mean, analysis_sample_rate_hz)
    h2_fft_freqs, h2_fft_amp = single_sided_fft(h2_mean, analysis_sample_rate_hz)

    outputs = [
        plot_time_signal(output_dir, recording_name, segment_time, segment, analysis_sample_rate_hz),
        plot_welch_specparam(
            output_dir,
            recording_name,
            freqs,
            log_psd,
            aperiodic_log10,
            modeled_log10,
            periodic_linear,
            rows,
            model,
        ),
        plot_harmonic_snr(output_dir, recording_name, rows),
        plot_cycle_stack(
            output_dir,
            recording_name,
            TARGET_HARMONICS_HZ[0],
            main_t,
            main_windows,
            main_mean,
            "04_Ch7_5p25Hz_nonoverlap_5cycle_stack.png",
        ),
        plot_cycle_stack(
            output_dir,
            recording_name,
            TARGET_HARMONICS_HZ[1],
            h2_t,
            h2_windows,
            h2_mean,
            "05_Ch7_10p50Hz_nonoverlap_5cycle_stack.png",
        ),
        plot_direct_fft(output_dir, recording_name, direct_fft_freqs, direct_fft_amp),
        plot_stack_fft(output_dir, recording_name, main_fft_freqs, main_fft_amp, h2_fft_freqs, h2_fft_amp),
    ]
    outputs.append(plot_combined_subplots(output_dir, recording_name, outputs))

    decomposition_rows: list[dict[str, float | str]] = [
        {
            "frequency_hz": float(freq),
            "original_psd": float(raw),
            "aperiodic_fit_psd": float(10.0**ap),
            "periodic_psd": float(periodic),
            "log10_psd": float(log_value),
            "aperiodic_fit_log10": float(ap),
            "modeled_spectrum_log10": float(model_value),
            "periodic_log10": float(periodic_log_value),
        }
        for freq, raw, ap, periodic, log_value, model_value, periodic_log_value in zip(
            freqs,
            psd,
            aperiodic_log10,
            periodic_linear,
            log_psd,
            modeled_log10,
            periodic_log10,
            strict=True,
        )
    ]
    write_csv(output_dir / "Ch7_specparam_decomposition.csv", decomposition_rows)
    write_csv(output_dir / "Ch7_periodic_harmonic_snr.csv", rows)

    aperiodic = np.asarray(model.get_params("aperiodic"), dtype=float)
    summary_rows: list[dict[str, float | str]] = [
        {
            "recording": recording_name,
            "data_h5": str(data_h5),
            "original_sample_rate_hz": sample_rate_hz,
            "analysis_sample_rate_hz": analysis_sample_rate_hz,
            "decimation_factor": float(sample_rate_hz / analysis_sample_rate_hz),
            "decimation_method": "scipy.signal.decimate(q=2, ftype='fir', zero_phase=True)",
            "clean_start_s": float(segment_time[0]),
            "clean_end_s": float(segment_time[-1]),
            "clean_duration_s": float(segment.size / analysis_sample_rate_hz),
            "offset": float(aperiodic[0]),
            "exponent": float(aperiodic[1]),
            "r_squared": float(model.get_metrics("gof")),
            "error": float(model.get_metrics("error")),
        }
    ]
    write_csv(output_dir / "Ch7_analysis_summary.csv", summary_rows)
    return outputs


def analyze_all(data_root: Path, output_root: Path) -> list[Path]:
    outputs: list[Path] = []
    for recording_dir in RECORDING_DIRS:
        data_h5 = data_root / recording_dir / "data.h5"
        if not data_h5.exists():
            raise FileNotFoundError(f"Missing input file: {data_h5}")
        print(f"Analyzing {data_h5}")
        outputs.extend(analyze_one(data_h5, output_root))
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch analyze Ch7 from 000-006 SSVEP h5 files and save each subplot separately."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = analyze_all(args.data_root, args.output_root)
    print(f"Generated {len(outputs)} figures under {args.output_root}")


if __name__ == "__main__":
    main()
