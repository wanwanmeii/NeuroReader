from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from specparam import SpectralModel

from plot_filtered_vep import (
    ARTIFACT_THRESHOLD,
    HIGHCUT_HZ,
    LOWCUT_HZ,
    NOTCH_HZ,
    filter_and_clean_vep_signal,
)


# Defaults resolve against this repository; the analysis-project absolute paths
# used in the original working copy were replaced by repository-relative ones.
# No analysis parameter below is affected.
REPRO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDING_DIR = (
    REPRO_ROOT
    / "data/fig5"
    / "inputs"
    / "ssvep"
    / "001-20260520_182913_5_full_sparkle_1min_5Hz"
)
DEFAULT_DATA_ROOT = DEFAULT_RECORDING_DIR.parent
DEFAULT_OUTPUT_DIR = REPRO_ROOT / "result/fig5" / "from_recording"
DEFAULT_CHANNEL = 7
DEFAULT_SIGNAL_MODE = "raw"
DEFAULT_BATCH_IDS = tuple(f"{index:03d}" for index in range(7))
PSD_RANGE_HZ = (1.0, 40.0)
TARGET_FREQUENCY_HZ = 5.25
PEAK_HALF_WIDTH_HZ = 0.05
PEAK_SEARCH_HALF_WIDTH_HZ = 0.4
NOISE_GUARD_HALF_WIDTH_HZ = 0.2
LOCAL_HALF_WIDTH_HZ = 0.25
SIGNIFICANCE_HALF_WIDTH_HZ = 1.0
MAX_HARMONIC = 6
PHASE_RANDOM_SEED = 20260520
PHASE_MAX_EPOCHS_TO_PLOT = 60
PHASE_PERMUTATIONS = 500
PHASE_WINDOW_SECONDS = 0.6
PHASE_STEP_SECONDS = 0.2
WELCH_SEGMENT_SECONDS = 8.0
WELCH_OVERLAP = 0.5
PLOT_PALETTES = {
    "default": {
        "welch": "#1f77b4",
        "aperiodic": "#333333",
        "model": "#d62728",
        "periodic": "#2ca02c",
        "baseline": "#333333",
        "harmonic": "#9467bd",
        "marker": "#ff7f0e",
        "snr_bar": "#4c78a8",
        "absolute": "#f58518",
    },
    "sci": {
        "welch": "#a1a9d0",
        "aperiodic": "#9e9e9e",
        "model": "#f0988c",
        "periodic": "#96cccb",
        "baseline": "#9e9e9e",
        "harmonic": "#c4a5de",
        "marker": "#f0988c",
        "snr_bar": "#a1a9d0",
        "absolute": "#b883d3",
    },
}


def estimate_sample_rate(timestamps: np.ndarray) -> float:
    diffs = np.diff(np.asarray(timestamps, dtype=float))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("Timestamps do not contain positive intervals.")
    return float(1.0 / np.median(diffs))


def load_eeg_recording(recording_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    h5_path = recording_dir / "data.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"Missing data.h5: {h5_path}")

    with h5py.File(h5_path, "r") as h5_file:
        eeg = np.asarray(h5_file["eeg_channels"], dtype=float)
        timestamps = np.asarray(h5_file["eeg_timestamps"], dtype=float)

    return eeg, timestamps, estimate_sample_rate(timestamps)


def recording_id(recording_dir: Path) -> str:
    return recording_dir.name.split("-", 1)[0]


def infer_target_frequency_hz(recording_dir: Path) -> float:
    name = recording_dir.name.lower()
    if "15hz" in name:
        return 15.0
    if "1hz" in name:
        return 1.0
    if "5hz" in name:
        return 5.25
    return TARGET_FREQUENCY_HZ


def select_channel_signal(
    eeg: np.ndarray,
    channel_number: int,
    signal_mode: str = DEFAULT_SIGNAL_MODE,
) -> tuple[np.ndarray, np.ndarray, str]:
    if signal_mode == "ch2-minus-ch7":
        if eeg.shape[1] < 7:
            raise ValueError("Need at least 7 raw channels for Ch2-Ch7.")
        return eeg[:, 1] - eeg[:, 6], eeg[:, 1] - eeg[:, 6], "Ch2-Ch7"

    if not 1 <= channel_number <= eeg.shape[1]:
        raise ValueError(f"Channel must be between 1 and {eeg.shape[1]}, got {channel_number}.")
    return eeg[:, channel_number - 1], eeg[:, channel_number - 1], f"Ch{channel_number}"


def iter_batch_recording_dirs(
    data_root: Path,
    batch_ids: tuple[str, ...] = DEFAULT_BATCH_IDS,
) -> list[Path]:
    folders: list[Path] = []
    for batch_id in batch_ids:
        matches = sorted(
            folder
            for folder in data_root.iterdir()
            if folder.is_dir()
            and folder.name.startswith(f"{batch_id}-")
            and (folder / "data.h5").exists()
        )
        folders.extend(matches[:1])
    return folders


def compute_welch_psd(
    signal: np.ndarray,
    sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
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
        max_n_peaks=12,
        peak_width_limits=(0.2, 4.0),
        min_peak_height=0.05,
        verbose=False,
    )
    model.fit(freqs, psd)
    return model


def compute_target_snrs(
    freqs: np.ndarray,
    psd: np.ndarray,
    aperiodic_fit_log10: np.ndarray,
    target_frequency_hz: float,
) -> list[dict[str, float | int]]:
    log_psd = np.log10(np.maximum(psd, np.finfo(float).tiny))
    periodic_log10 = log_psd - aperiodic_fit_log10
    periodic_linear_ratio = np.power(10.0, periodic_log10)
    periodic_excess = np.maximum(periodic_linear_ratio - 1.0, 0.0)
    rows: list[dict[str, float | int]] = []

    harmonic = 1
    while harmonic <= MAX_HARMONIC and harmonic * target_frequency_hz <= PSD_RANGE_HZ[1]:
        center_hz = harmonic * target_frequency_hz
        peak_mask = np.abs(freqs - center_hz) <= PEAK_SEARCH_HALF_WIDTH_HZ
        if not np.any(peak_mask):
            nearest = int(np.argmin(np.abs(freqs - center_hz)))
            peak_mask = np.zeros_like(freqs, dtype=bool)
            peak_mask[nearest] = True

        peak_index = np.flatnonzero(peak_mask)[int(np.argmax(periodic_log10[peak_mask]))]
        peak_hz = float(freqs[peak_index])
        peak_log10 = float(periodic_log10[peak_index])
        peak_ratio = float(periodic_linear_ratio[peak_index])
        peak_excess = float(periodic_excess[peak_index])
        significance_mask = (
            (np.abs(freqs - center_hz) <= SIGNIFICANCE_HALF_WIDTH_HZ)
            & (np.abs(freqs - peak_hz) > NOISE_GUARD_HALF_WIDTH_HZ)
            & np.isfinite(periodic_log10)
        )
        noise_log10_values = periodic_log10[significance_mask]
        noise_ratio_values = periodic_linear_ratio[significance_mask]
        background_log10 = float(np.median(noise_log10_values)) if noise_log10_values.size else np.nan
        background_ratio = float(np.median(noise_ratio_values)) if noise_ratio_values.size else np.nan
        snr_db = float(10.0 * (peak_log10 - background_log10)) if np.isfinite(background_log10) else np.nan
        snr_ratio = float(peak_ratio / background_ratio) if np.isfinite(background_ratio) and background_ratio > 0 else np.nan

        noise_values = noise_log10_values
        if noise_values.size >= 2:
            noise_mean = float(np.mean(noise_values))
            noise_std = float(np.std(noise_values, ddof=1))
            z_score = (
                float((peak_log10 - noise_mean) / noise_std)
                if noise_std > 0
                else np.nan
            )
            empirical_p = float((np.sum(noise_values >= peak_log10) + 1) / (noise_values.size + 1))
        else:
            noise_mean = np.nan
            noise_std = np.nan
            z_score = np.nan
            empirical_p = np.nan
        rows.append(
            {
                "harmonic": harmonic,
                "target_hz": center_hz,
                "measured_hz": peak_hz,
                "periodic_log10": peak_log10,
                "periodic_ratio": peak_ratio,
                "periodic_excess_ratio": peak_excess,
                "local_background_log10": background_log10,
                "local_background_ratio": background_ratio,
                "snr_ratio": snr_ratio,
                "snr_db": snr_db,
                "noise_mean_log10": noise_mean,
                "noise_std_log10": noise_std,
                "z_score": z_score,
                "empirical_p_value": empirical_p,
            }
        )
        harmonic += 1

    return rows


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_decomposition_csv(
    path: Path,
    freqs: np.ndarray,
    psd: np.ndarray,
    aperiodic_fit: np.ndarray,
    modeled_spectrum: np.ndarray,
) -> None:
    log_psd = np.log10(np.maximum(psd, np.finfo(float).tiny))
    periodic_log10 = log_psd - aperiodic_fit
    periodic_linear_ratio = np.power(10.0, periodic_log10)
    periodic_excess = np.maximum(periodic_linear_ratio - 1.0, 0.0)
    rows = [
        {
            "frequency_hz": float(freq),
            "psd": float(psd_value),
            "log10_psd": float(log_value),
            "aperiodic_fit_log10": float(ap_value),
            "modeled_spectrum_log10": float(model_value),
            "periodic_log10": float(periodic_value),
            "periodic_excess_ratio": float(excess_value),
        }
        for freq, psd_value, log_value, ap_value, model_value, periodic_value, excess_value
        in zip(
            freqs,
            psd,
            log_psd,
            aperiodic_fit,
            modeled_spectrum,
            periodic_log10,
            periodic_excess,
            strict=True,
        )
    ]
    write_csv(path, rows)


def write_params_txt(
    path: Path,
    recording_dir: Path,
    signal_label: str,
    sample_rate_hz: float,
    model: SpectralModel,
) -> None:
    aperiodic = np.asarray(model.get_params("aperiodic"), dtype=float)
    peaks = np.asarray(model.get_params("periodic"), dtype=float)
    if peaks.size == 0:
        peaks = np.empty((0, 3), dtype=float)
    error = float(model.get_metrics("error"))
    r_squared = float(model.get_metrics("gof"))

    lines = [
        f"Recording: {recording_dir}",
        f"Signal: {signal_label}",
        f"Sample rate Hz: {sample_rate_hz:.6f}",
        f"Preprocessing: {NOTCH_HZ:g} Hz notch + {LOWCUT_HZ:g}-{HIGHCUT_HZ:g} Hz bandpass + |x|<{ARTIFACT_THRESHOLD:g} interpolation",
        f"PSD range Hz: {PSD_RANGE_HZ[0]:g}-{PSD_RANGE_HZ[1]:g}",
        f"Aperiodic offset: {aperiodic[0]:.6f}",
        f"Aperiodic exponent: {aperiodic[1]:.6f}",
        f"R squared: {r_squared:.6f}",
        f"Error: {error:.6f}",
        "Detected peaks: center_frequency_hz, peak_height_log10, bandwidth_hz",
    ]
    lines.extend(f"{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}" for row in peaks.reshape((-1, 3)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def find_harmonic_plot_peaks(
    freqs: np.ndarray,
    periodic_log10: np.ndarray,
    snr_rows: list[dict[str, float | int]],
    specparam_peaks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if specparam_peaks.size == 0:
        specparam_peaks = np.empty((0, 3), dtype=float)

    peak_freqs: list[float] = []
    peak_values: list[float] = []
    for row in snr_rows:
        target_hz = float(row["target_hz"])
        nearby_specparam = specparam_peaks[
            np.abs(specparam_peaks[:, 0] - target_hz) <= LOCAL_HALF_WIDTH_HZ
        ]
        if nearby_specparam.size:
            nearest_peak = nearby_specparam[
                int(np.argmin(np.abs(nearby_specparam[:, 0] - target_hz)))
            ]
            peak_hz = float(nearest_peak[0])
            peak_value = float(np.interp(peak_hz, freqs, periodic_log10))
        else:
            local_mask = np.abs(freqs - target_hz) <= LOCAL_HALF_WIDTH_HZ
            if not np.any(local_mask):
                continue
            local_indices = np.flatnonzero(local_mask)
            peak_index = local_indices[int(np.argmax(periodic_log10[local_mask]))]
            peak_hz = float(freqs[peak_index])
            peak_value = float(periodic_log10[peak_index])

        if peak_value > 0:
            peak_freqs.append(peak_hz)
            peak_values.append(peak_value)

    return np.asarray(peak_freqs, dtype=float), np.asarray(peak_values, dtype=float)


def collect_epochs(signal: np.ndarray, starts: np.ndarray, window_samples: int) -> np.ndarray:
    valid_starts = starts[(starts >= 0) & (starts + window_samples <= signal.size)]
    if valid_starts.size == 0:
        return np.empty((0, window_samples), dtype=float)
    return np.vstack([signal[start:start + window_samples] for start in valid_starts])


def peak_to_peak(values: np.ndarray) -> float:
    if values.size == 0:
        return np.nan
    return float(np.nanmax(values) - np.nanmin(values))


def find_longest_clean_interval(channel: np.ndarray) -> tuple[int, int]:
    clean_samples = np.isfinite(channel) & (np.abs(channel) < ARTIFACT_THRESHOLD)
    if not np.any(clean_samples):
        return 0, channel.size

    padded = np.concatenate(([False], clean_samples, [False]))
    changes = np.diff(padded.astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    longest_index = int(np.argmax(ends - starts))
    return int(starts[longest_index]), int(ends[longest_index])


def compute_phase_locking_control(
    signal: np.ndarray,
    artifact_reference: np.ndarray,
    sample_rate_hz: float,
    target_frequency_hz: float,
    permutations: int = PHASE_PERMUTATIONS,
    seed: int = PHASE_RANDOM_SEED,
) -> dict[str, np.ndarray | float | int]:
    window_samples = max(4, int(round(PHASE_WINDOW_SECONDS * sample_rate_hz)))
    step_samples = max(1, int(round(PHASE_STEP_SECONDS * sample_rate_hz)))
    clean_start, clean_end = find_longest_clean_interval(artifact_reference)
    clean_signal = signal[clean_start:clean_end]
    real_starts = np.arange(0, clean_signal.size - window_samples + 1, step_samples, dtype=int)
    real_epochs = collect_epochs(clean_signal, real_starts, window_samples)
    real_mean = np.mean(real_epochs, axis=0) if real_epochs.size else np.full(window_samples, np.nan)
    real_amplitude = peak_to_peak(real_mean)

    rng = np.random.default_rng(seed)
    max_start = max(0, clean_signal.size - window_samples)
    epoch_count = max(1, real_epochs.shape[0])
    pseudo_amplitudes = np.empty(permutations, dtype=float)
    pseudo_mean_example = np.full(window_samples, np.nan)
    for index in range(permutations):
        random_starts = rng.integers(0, max_start + 1, size=epoch_count)
        pseudo_epochs = collect_epochs(clean_signal, random_starts, window_samples)
        pseudo_mean = np.mean(pseudo_epochs, axis=0)
        pseudo_amplitudes[index] = peak_to_peak(pseudo_mean)
        if index == 0:
            pseudo_mean_example = pseudo_mean

    phase_p_value = float(
        (np.sum(pseudo_amplitudes >= real_amplitude) + 1) / (pseudo_amplitudes.size + 1)
    )
    time_ms = np.arange(window_samples, dtype=float) / sample_rate_hz * 1000.0
    return {
        "time_ms": time_ms,
        "real_epochs": real_epochs,
        "real_mean": real_mean,
        "real_amplitude": real_amplitude,
        "pseudo_mean": pseudo_mean_example,
        "pseudo_amplitudes": pseudo_amplitudes,
        "pseudo_mean_amplitude": float(np.mean(pseudo_amplitudes)),
        "pseudo_std_amplitude": float(np.std(pseudo_amplitudes, ddof=1)),
        "phase_p_value": phase_p_value,
        "window_samples": window_samples,
        "step_samples": step_samples,
        "clean_start": clean_start,
        "clean_end": clean_end,
        "epoch_count": int(real_epochs.shape[0]),
    }


def plot_results(
    recording_dir: Path,
    signal_label: str,
    freqs: np.ndarray,
    psd: np.ndarray,
    model: SpectralModel,
    snr_rows: list[dict[str, float | int]],
    phase_control: dict[str, np.ndarray | float | int],
    output_dir: Path,
    output_prefix: str = "",
    figure_suffix: str = "",
    palette_name: str = "default",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = PLOT_PALETTES[palette_name]

    log_psd = np.log10(np.maximum(psd, np.finfo(float).tiny))
    aperiodic_fit = np.asarray(model.results.model._ap_fit, dtype=float)
    modeled_spectrum = np.asarray(model.results.model.modeled_spectrum, dtype=float)
    periodic_log10 = log_psd - aperiodic_fit
    peaks = np.asarray(model.get_params("periodic"), dtype=float)
    if peaks.size == 0:
        peaks = np.empty((0, 3), dtype=float)
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(12, 16),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.25, 1.05, 0.8, 0.8, 1.05]},
    )

    axes[0].plot(freqs, log_psd, color=colors["welch"], linewidth=1.1, label="Welch PSD")
    axes[0].plot(freqs, aperiodic_fit, color=colors["aperiodic"], linewidth=1.2, label="Aperiodic fit")
    axes[0].plot(freqs, modeled_spectrum, color=colors["model"], linewidth=1.0, alpha=0.85, label="Full model")
    axes[0].set_ylabel("log10 PSD")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].plot(freqs, periodic_log10, color=colors["periodic"], linewidth=1.1)
    axes[1].axhline(0.0, color=colors["baseline"], linewidth=0.8, alpha=0.45)
    axes[1].set_ylabel("Periodic PSD\nlog10(original) - log10(1/f)")
    axes[1].grid(True, alpha=0.25)

    for row in snr_rows:
        target_hz = float(row["target_hz"])
        for ax in axes[:2]:
            ax.axvline(target_hz, color=colors["harmonic"], linestyle="--", linewidth=0.8, alpha=0.55)

    harmonic_peak_freqs, harmonic_peak_values = find_harmonic_plot_peaks(
        freqs,
        periodic_log10,
        snr_rows,
        peaks,
    )
    base_frequency_hz = float(snr_rows[0]["target_hz"]) if snr_rows else TARGET_FREQUENCY_HZ
    if harmonic_peak_freqs.size:
        axes[1].scatter(
            harmonic_peak_freqs,
            harmonic_peak_values,
            s=24,
            color=colors["marker"],
            zorder=3,
            label=f"{base_frequency_hz:g} Hz harmonics",
        )
        axes[1].legend(loc="upper right")

    harmonic_labels = [
        f"{int(row['harmonic'])}x\n{float(row['target_hz']):.2f}Hz" for row in snr_rows
    ]
    snr_db = [float(row["snr_db"]) for row in snr_rows]
    absolute_values = [float(row["periodic_excess_ratio"]) for row in snr_rows]
    axes[2].bar(harmonic_labels, snr_db, color=colors["snr_bar"], alpha=0.82, label="SNR")
    axes[2].axhline(0.0, color=colors["baseline"], linewidth=0.8)
    axes[2].set_ylabel("Periodic SNR (dB)")
    axes[2].set_xlabel(f"{base_frequency_hz:g} Hz harmonic")
    axes[2].grid(True, axis="y", alpha=0.25)
    abs_axis = axes[2].twinx()
    abs_axis.plot(
        harmonic_labels,
        absolute_values,
        color=colors["absolute"],
        marker="o",
        linewidth=1.8,
        label="Absolute periodic value",
    )
    abs_axis.set_ylabel("Absolute periodic excess ratio")
    handles, labels = axes[2].get_legend_handles_labels()
    abs_handles, abs_labels = abs_axis.get_legend_handles_labels()
    axes[2].legend(handles + abs_handles, labels + abs_labels, loc="upper right")

    z_scores = [float(row["z_score"]) for row in snr_rows]
    p_values = [float(row["empirical_p_value"]) for row in snr_rows]
    axes[3].bar(harmonic_labels, z_scores, color=colors["marker"], alpha=0.72, label="z-score")
    axes[3].axhline(0.0, color=colors["baseline"], linewidth=0.8)
    axes[3].axhline(1.96, color=colors["harmonic"], linestyle="--", linewidth=0.8, alpha=0.65)
    axes[3].set_ylabel("Local z-score")
    axes[3].set_xlabel(f"{base_frequency_hz:g} Hz harmonic")
    axes[3].grid(True, axis="y", alpha=0.25)
    sig_axis = axes[3].twinx()
    sig_axis.plot(
        harmonic_labels,
        p_values,
        color=colors["absolute"],
        marker="o",
        linewidth=1.8,
        label="empirical p",
    )
    sig_axis.axhline(0.05, color=colors["absolute"], linestyle=":", linewidth=1.0, alpha=0.75)
    sig_axis.set_ylabel("Empirical p-value")
    finite_p_values = [value for value in p_values if np.isfinite(value)]
    max_p_value = max(finite_p_values) if finite_p_values else 1.0
    sig_axis.set_ylim(0.0, min(1.0, max(0.1, max_p_value * 1.15)))
    handles, labels = axes[3].get_legend_handles_labels()
    sig_handles, sig_labels = sig_axis.get_legend_handles_labels()
    axes[3].legend(handles + sig_handles, labels + sig_labels, loc="upper right")

    time_ms = np.asarray(phase_control["time_ms"], dtype=float)
    real_epochs = np.asarray(phase_control["real_epochs"], dtype=float)
    real_mean = np.asarray(phase_control["real_mean"], dtype=float)
    pseudo_mean = np.asarray(phase_control["pseudo_mean"], dtype=float)
    if real_epochs.size:
        stride = max(1, real_epochs.shape[0] // PHASE_MAX_EPOCHS_TO_PLOT)
        for epoch in real_epochs[::stride][:PHASE_MAX_EPOCHS_TO_PLOT]:
            axes[4].plot(time_ms, epoch, color=colors["welch"], alpha=0.12, linewidth=0.7)
    axes[4].plot(time_ms, real_mean, color=colors["model"], linewidth=2.0, label="true phase average")
    axes[4].plot(time_ms, pseudo_mean, color=colors["aperiodic"], linewidth=1.7, linestyle="--", label="random-trigger average")
    axes[4].axhline(0.0, color=colors["baseline"], linewidth=0.8, alpha=0.45)
    mean_values = np.concatenate((real_mean[np.isfinite(real_mean)], pseudo_mean[np.isfinite(pseudo_mean)]))
    if mean_values.size:
        y_min = float(np.min(mean_values))
        y_max = float(np.max(mean_values))
        y_margin = max((y_max - y_min) * 0.12, 1.0)
        axes[4].set_ylim(y_min - y_margin, y_max + y_margin)
    axes[4].set_ylabel("Amplitude (uV)")
    axes[4].set_xlabel("Phase-locked window time (ms)")
    axes[4].grid(True, alpha=0.25)
    axes[4].legend(loc="upper left")
    scale_axis = axes[4].inset_axes([0.91, 0.16, 0.08, 0.68])
    pseudo_p2p = peak_to_peak(pseudo_mean)
    scale_axis.bar(
        [0, 1],
        [float(phase_control["real_amplitude"]), pseudo_p2p],
        color=[colors["model"], colors["aperiodic"]],
        alpha=0.8,
    )
    scale_axis.set_xticks([0, 1])
    scale_axis.set_xticklabels(["true", "pseudo"], rotation=45, ha="right")
    scale_axis.set_ylabel("p2p uV", fontsize=8)
    scale_axis.tick_params(axis="both", labelsize=7)
    scale_axis.grid(True, axis="y", alpha=0.2)
    axes[4].set_title(
        f"0.6s windows every 0.2s in longest clean segment vs pseudo-trigger | "
        f"epochs={int(phase_control['epoch_count'])}, "
        f"real p2p={float(phase_control['real_amplitude']):.3g}, "
        f"pseudo={float(phase_control['pseudo_mean_amplitude']):.3g}"
        f"+/-{float(phase_control['pseudo_std_amplitude']):.3g}, "
        f"p={float(phase_control['phase_p_value']):.4f}",
        fontsize=10,
    )

    for ax in axes[:2]:
        ax.set_xlim(PSD_RANGE_HZ)

    aperiodic = np.asarray(model.get_params("aperiodic"), dtype=float)
    error = float(model.get_metrics("error"))
    r_squared = float(model.get_metrics("gof"))
    fig.suptitle(
        f"{recording_dir.name} | {signal_label} | specparam periodic PSD\n"
        f"{NOTCH_HZ:g} Hz notch + {LOWCUT_HZ:g}-{HIGHCUT_HZ:g} Hz bandpass | "
        f"offset={aperiodic[0]:.3f}, exponent={aperiodic[1]:.3f}, "
        f"R2={r_squared:.3f}, error={error:.3f}",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.002,
        f"PSD: Welch hann, {WELCH_SEGMENT_SECONDS:g}s segment, {WELCH_OVERLAP:.0%} overlap, "
        f"{PSD_RANGE_HZ[0]:g}-{PSD_RANGE_HZ[1]:g} Hz fit | "
        f"SNR: periodic log10 peak within +/-{PEAK_SEARCH_HALF_WIDTH_HZ:g} Hz, "
        f"noise +/-{SIGNIFICANCE_HALF_WIDTH_HZ:g} Hz excluding +/-{NOISE_GUARD_HALF_WIDTH_HZ:g} Hz; "
        f"z/p from local noise bins | "
        f"Phase: {PHASE_WINDOW_SECONDS:g}s windows every {PHASE_STEP_SECONDS:g}s, "
        f"{PHASE_PERMUTATIONS} pseudo-trigger permutations, seed={PHASE_RANDOM_SEED}",
        ha="center",
        va="bottom",
        fontsize=8,
    )

    output_path = output_dir / f"{output_prefix}Ch7_specparam_periodic_psd{figure_suffix}.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def analyze_recording(
    recording_dir: Path,
    channel_number: int = DEFAULT_CHANNEL,
    target_frequency_hz: float = TARGET_FREQUENCY_HZ,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_prefix: str = "",
    figure_suffix: str = "",
    palette_name: str = "default",
    write_tables: bool = True,
    signal_mode: str = DEFAULT_SIGNAL_MODE,
) -> list[Path]:
    eeg, _timestamps, sample_rate_hz = load_eeg_recording(recording_dir)

    preprocessed = filter_and_clean_vep_signal(eeg, sample_rate_hz)
    channel_signal, _filtered_artifact_reference, signal_label = select_channel_signal(
        preprocessed,
        channel_number,
        signal_mode,
    )
    _raw_signal, artifact_reference, _raw_signal_label = select_channel_signal(
        eeg,
        channel_number,
        signal_mode,
    )
    freqs, psd = compute_welch_psd(channel_signal, sample_rate_hz)
    model = fit_specparam(freqs, psd)
    aperiodic_fit = np.asarray(model.results.model._ap_fit, dtype=float)
    snr_rows = compute_target_snrs(freqs, psd, aperiodic_fit, target_frequency_hz)
    phase_control = compute_phase_locking_control(
        channel_signal,
        artifact_reference,
        sample_rate_hz,
        target_frequency_hz,
    )

    peaks = np.asarray(model.get_params("periodic"), dtype=float)
    peak_rows = [
        {
            "center_frequency_hz": float(row[0]),
            "peak_height_log10": float(row[1]),
            "bandwidth_hz": float(row[2]),
        }
        for row in peaks.reshape((-1, 3))
    ] if peaks.size else []

    figure_path = plot_results(
        recording_dir,
        signal_label,
        freqs,
        psd,
        model,
        snr_rows,
        phase_control,
        output_dir,
        output_prefix,
        figure_suffix,
        palette_name,
    )
    if not write_tables:
        return [figure_path]

    output_dir.mkdir(parents=True, exist_ok=True)
    modeled_spectrum = np.asarray(model.results.model.modeled_spectrum, dtype=float)
    decomposition_path = output_dir / f"{output_prefix}Ch{channel_number}_specparam_decomposition.csv"
    params_path = output_dir / f"{output_prefix}Ch{channel_number}_specparam_params.txt"
    snr_path = output_dir / f"{output_prefix}Ch{channel_number}_periodic_snr.csv"
    peaks_path = output_dir / f"{output_prefix}Ch{channel_number}_specparam_peaks.csv"
    write_decomposition_csv(decomposition_path, freqs, psd, aperiodic_fit, modeled_spectrum)
    write_params_txt(params_path, recording_dir, signal_label, sample_rate_hz, model)
    write_csv(snr_path, snr_rows)
    write_csv(peaks_path, peak_rows)
    return [figure_path, decomposition_path, params_path, snr_path, peaks_path]


def analyze_batch(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    channel_number: int = DEFAULT_CHANNEL,
    figure_suffix: str = "",
    palette_name: str = "default",
    write_tables: bool = True,
    signal_mode: str = DEFAULT_SIGNAL_MODE,
) -> list[Path]:
    output_paths: list[Path] = []
    for folder in iter_batch_recording_dirs(data_root):
        batch_id = recording_id(folder)
        target_frequency_hz = infer_target_frequency_hz(folder)
        paths = analyze_recording(
            folder,
            channel_number=channel_number,
            target_frequency_hz=target_frequency_hz,
            output_dir=output_dir,
            output_prefix=f"{batch_id}_",
            figure_suffix=figure_suffix,
            palette_name=palette_name,
            write_tables=write_tables,
            signal_mode=signal_mode,
        )
        output_paths.extend(paths)
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot specparam/FOOOF-style periodic PSD and local SNR for one SSVEP recording."
    )
    parser.add_argument("--recording-dir", type=Path, default=DEFAULT_RECORDING_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--channel", type=int, default=DEFAULT_CHANNEL)
    parser.add_argument("--target-frequency", type=float, default=TARGET_FREQUENCY_HZ)
    parser.add_argument("--signal-mode", choices=("raw", "ch2-minus-ch7"), default=DEFAULT_SIGNAL_MODE)
    parser.add_argument("--palette", choices=tuple(PLOT_PALETTES), default="default")
    parser.add_argument("--figure-suffix", default="")
    parser.add_argument("--output-prefix", default="")
    parser.add_argument("--figure-only", action="store_true")
    parser.add_argument("--batch", action="store_true", help="Analyze Ch7 for 000-006 recordings.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch:
        paths = analyze_batch(
            args.data_root,
            args.output_dir,
            args.channel,
            args.figure_suffix,
            args.palette,
            not args.figure_only,
            args.signal_mode,
        )
    else:
        paths = analyze_recording(
            args.recording_dir,
            args.channel,
            args.target_frequency,
            args.output_dir,
            output_prefix=args.output_prefix,
            figure_suffix=args.figure_suffix,
            palette_name=args.palette,
            write_tables=not args.figure_only,
            signal_mode=args.signal_mode,
        )
    print("Specparam periodic PSD outputs:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
