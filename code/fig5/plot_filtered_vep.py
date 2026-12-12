from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

from data_io import DATA_ROOT, EegRecording, iter_recording_folders, load_recording


OUTPUT_DIR_NAME = "analysis_outputs"
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
ARTIFACT_THRESHOLD = 700.0
FILTER_ORDER = 4
MAX_SECONDS_TO_PLOT = None


def remove_large_amplitude_artifacts(
    data: np.ndarray,
    threshold: float = ARTIFACT_THRESHOLD,
) -> np.ndarray:
    cleaned = np.asarray(data, dtype=float).copy()
    sample_index = np.arange(cleaned.shape[0])

    for channel_index in range(cleaned.shape[1]):
        channel = cleaned[:, channel_index]
        valid = np.isfinite(channel) & (np.abs(channel) < threshold)
        if np.all(valid):
            continue
        if not np.any(valid):
            cleaned[:, channel_index] = 0.0
            continue

        cleaned[:, channel_index] = np.interp(
            sample_index,
            sample_index[valid],
            channel[valid],
        )

    return cleaned


def notch_filter_50hz(
    data: np.ndarray,
    sample_rate_hz: float,
    notch_hz: float = NOTCH_HZ,
    quality_factor: float = NOTCH_Q,
) -> np.ndarray:
    nyquist = sample_rate_hz / 2.0
    if notch_hz >= nyquist:
        return data

    b, a = iirnotch(w0=notch_hz, Q=quality_factor, fs=sample_rate_hz)
    return filtfilt(b, a, data, axis=0)


def bandpass_filter(
    data: np.ndarray,
    sample_rate_hz: float,
    lowcut_hz: float = LOWCUT_HZ,
    highcut_hz: float = HIGHCUT_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    nyquist = sample_rate_hz / 2.0
    high = min(highcut_hz, nyquist * 0.95)
    if not 0 < lowcut_hz < high:
        raise ValueError(
            f"Invalid bandpass range {lowcut_hz}-{highcut_hz} Hz for sample rate "
            f"{sample_rate_hz:.3f} Hz."
        )

    sos = butter(order, [lowcut_hz, high], btype="bandpass", fs=sample_rate_hz, output="sos")
    return sosfiltfilt(sos, data, axis=0)


def filter_vep_signal(data: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    notched = notch_filter_50hz(data, sample_rate_hz)
    return bandpass_filter(notched, sample_rate_hz)


def filter_and_clean_vep_signal(data: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    filtered = filter_vep_signal(data, sample_rate_hz)
    return remove_large_amplitude_artifacts(filtered)


def plot_filtered_recording(recording: EegRecording, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    filtered = filter_and_clean_vep_signal(recording.eeg, recording.sample_rate_hz)
    time_s = recording.timestamps - recording.timestamps[0]
    if MAX_SECONDS_TO_PLOT is None:
        keep = slice(None)
    else:
        keep = time_s <= MAX_SECONDS_TO_PLOT
        if not np.any(keep):
            keep = slice(None)

    channel_count = filtered.shape[1]
    fig, axes = plt.subplots(
        channel_count,
        1,
        figsize=(12, max(8, channel_count * 1.6)),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)

    for channel_index, ax in enumerate(axes):
        ax.plot(time_s[keep], filtered[keep, channel_index], linewidth=0.8)
        ax.set_ylabel(f"Ch {channel_index + 1}")
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(
        f"{recording.name} | {NOTCH_HZ:g} Hz notch + "
        f"{LOWCUT_HZ:g}-{HIGHCUT_HZ:g} Hz bandpass + |x|<{ARTIFACT_THRESHOLD:g} | "
        f"fs={recording.sample_rate_hz:.2f} Hz"
    )

    output_path = output_dir / f"{recording.name}_filtered_vep.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_all(data_root: Path = DATA_ROOT) -> list[Path]:
    output_dir = data_root / OUTPUT_DIR_NAME
    output_paths: list[Path] = []
    for folder in iter_recording_folders(data_root):
        recording = load_recording(folder)
        output_paths.append(plot_filtered_recording(recording, output_dir))
    return output_paths
