"""Shared I/O helpers for the wireless ECoG preprocessing format."""

from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOUSE_SUBDIRS = {"data", "data_npz", "seizure_tag", "videos", "misc"}
RAW_CHANNEL_NAMES = ["ch1", "V1", "S1", "M1", "M2", "S2", "V2", "ch8"]
EEG_CHANNEL_NAMES = ["V1", "S1", "M1", "M2", "S2", "V2"]
EEG_DISPLAY_NAMES = ["V(L)", "S(L)", "M(L)", "M(R)", "S(R)", "V(R)"]
PLOT_CHANNEL_NAMES = [*EEG_DISPLAY_NAMES, "EMG ch1", "EMG ch8", "EMG ch1-ch8"]
EMG_DIFF_CHANNEL_NAMES = ["EMG ch1-ch8"]
EMG_RAW_CHANNEL_NAMES = ["EMG ch1", "EMG ch8"]
EEG_INDICES = [1, 2, 3, 4, 5, 6]
EMG_RAW_INDICES = [0, 7]
IGNORED_SUFFIXES = (
    "_init",
    "_seizure_tag",
    "_seizure_tag-epochs",
    "_seizure_tag-features",
    "_epi-ai",
    "_epi-ai-epochs",
    "_epi-ai-features",
)


def is_mouse_dir(path: Path) -> bool:
    return path.is_dir() and path.name.lower().startswith("mouse")


def mouse_dirs_under(input_path: Path) -> list[Path]:
    """Return mouse folders for a data root or a single mouse folder."""
    input_path = Path(input_path)
    if is_mouse_dir(input_path):
        return [input_path]
    return sorted(path for path in input_path.glob("mouse*") if path.is_dir())


def mouse_dir_from_path(path: Path) -> Path:
    """Return the owning mouse folder for a recording or sidecar path."""
    path = Path(path)
    parent = path.parent
    if parent.name in MOUSE_SUBDIRS and parent.parent.name.lower().startswith("mouse"):
        return parent.parent
    if parent.name.lower().startswith("mouse"):
        return parent
    if path.name.lower().startswith("mouse"):
        return path
    return parent


def mouse_name_from_path(path: Path) -> str:
    return mouse_dir_from_path(path).name


def data_npz_dir_for(path: Path) -> Path:
    return mouse_dir_from_path(path) / "data_npz"


def seizure_tag_dir_for(path: Path) -> Path:
    return mouse_dir_from_path(path) / "seizure_tag"


def sidecar_path_for(path: Path, suffix: str, for_write: bool = False) -> Path:
    """Find or create a recording sidecar path in seizure_tag.

    For reads, the new structured location is preferred and the legacy
    same-folder location is still accepted.
    """
    path = Path(path)
    new_path = seizure_tag_dir_for(path) / f"{path.stem}{suffix}"
    if for_write:
        new_path.parent.mkdir(parents=True, exist_ok=True)
        return new_path
    if new_path.exists():
        return new_path
    return path.with_name(f"{path.stem}{suffix}")


def preprocessed_output_path_for(raw_h5_path: Path) -> Path:
    output_dir = data_npz_dir_for(raw_h5_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{raw_h5_path.stem}.npz"


def portable_path(path: Path) -> str:
    """Store paths relative to the project root when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _valid_recording_file(path: Path) -> bool:
    return not any(path.stem.endswith(suffix) for suffix in IGNORED_SUFFIXES)


def discover_h5_files(input_path: Path) -> list[Path]:
    """Find raw H5 recordings in structured or legacy mouse folders."""
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    if input_path.name == "data":
        return sorted(input_path.glob("*.h5"))

    files: list[Path] = []
    for mouse_dir in mouse_dirs_under(input_path):
        files.extend(sorted((mouse_dir / "data").glob("*.h5")))
        files.extend(sorted(mouse_dir.glob("*.h5")))
    return sorted(set(files))


def discover_preprocessed_files(input_path: Path) -> list[Path]:
    """Find preprocessed recordings, preferring NPZ over same-stem legacy NPY."""
    input_path = Path(input_path)
    if input_path.is_file():
        return [input_path]
    if input_path.name == "data_npz":
        npz_files = [path for path in sorted(input_path.glob("*.npz")) if _valid_recording_file(path)]
        npz_stems = {path.stem for path in npz_files}
        npy_files = [
            path
            for path in sorted(input_path.glob("*.npy"))
            if _valid_recording_file(path) and path.stem not in npz_stems
        ]
        return [*npz_files, *npy_files]

    npz_by_key: dict[tuple[str, str], Path] = {}
    npy_by_key: dict[tuple[str, str], Path] = {}
    for mouse_dir in mouse_dirs_under(input_path):
        candidates = [
            *sorted((mouse_dir / "data_npz").glob("*.npz")),
            *sorted(mouse_dir.glob("*.npz")),
        ]
        for path in candidates:
            if _valid_recording_file(path):
                npz_by_key[(mouse_dir.name, path.stem)] = path

        candidates = [
            *sorted((mouse_dir / "data_npz").glob("*.npy")),
            *sorted(mouse_dir.glob("*.npy")),
        ]
        for path in candidates:
            if _valid_recording_file(path):
                npy_by_key[(mouse_dir.name, path.stem)] = path

    files = [npz_by_key[key] for key in sorted(npz_by_key)]
    files.extend(npy_by_key[key] for key in sorted(npy_by_key) if key not in npz_by_key)
    return files


def split_eeg_emg(raw_channels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split filtered 8-channel data into EEG, differential EMG, and raw EMG."""
    if raw_channels.ndim != 2:
        raise ValueError(f"Expected 2D filtered data, got shape {raw_channels.shape}")
    if raw_channels.shape[1] < len(RAW_CHANNEL_NAMES):
        raise ValueError(f"Expected at least 8 channels, got shape {raw_channels.shape}")
    eeg = raw_channels[:, EEG_INDICES]
    emg_raw = raw_channels[:, EMG_RAW_INDICES]
    emg_diff = raw_channels[:, [0]] - raw_channels[:, [7]]
    return eeg.astype(np.float32), emg_diff.astype(np.float32), emg_raw.astype(np.float32)


def remap_processed_to_plot_channels(processed: np.ndarray) -> np.ndarray:
    """Map raw-order 8-channel data to EEG display order plus EMG traces.

    Input order is Ch1, V1, S1, M1, M2, S2, V2, Ch8. The first six
    returned rows are V(L), S(L), M(L), M(R), S(R), V(R).
    """
    processed = np.asarray(processed, dtype=np.float32)
    if processed.ndim != 2 or processed.shape[0] < len(RAW_CHANNEL_NAMES):
        raise ValueError(f"Expected processed data shaped (8+, samples), got {processed.shape}")
    return np.vstack((processed[1:7], processed[0], processed[7], processed[0] - processed[7]))


def _as_2d(data: np.ndarray, name: str) -> np.ndarray:
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError(f"Expected 2D {name} array, got shape {data.shape}")
    return data


def load_eeg_emg_parts(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load EEG, differential EMG, and raw EMG from NPZ or legacy NPY."""
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            if "eeg" not in loaded:
                raise ValueError(f"NPZ file {path} is missing required 'eeg' array")
            eeg = _as_2d(np.asarray(loaded["eeg"], dtype=np.float32), "EEG")
            if "emg_diff" in loaded:
                emg_diff = _as_2d(np.asarray(loaded["emg_diff"], dtype=np.float32), "EMG diff")
            elif "emg_raw" in loaded:
                emg_raw_tmp = _as_2d(np.asarray(loaded["emg_raw"], dtype=np.float32), "EMG raw")
                if emg_raw_tmp.shape[1] < 2:
                    raise ValueError(f"emg_raw must have at least 2 columns, got {emg_raw_tmp.shape}")
                emg_diff = emg_raw_tmp[:, [0]] - emg_raw_tmp[:, [1]]
            else:
                emg_diff = np.empty((len(eeg), 0), dtype=np.float32)
            emg_raw = _as_2d(np.asarray(loaded["emg_raw"], dtype=np.float32), "EMG raw") if "emg_raw" in loaded else np.empty((len(eeg), 0), dtype=np.float32)
    else:
        raw = _as_2d(np.asarray(loaded, dtype=np.float32), "legacy NPY")
        if raw.shape[1] >= len(RAW_CHANNEL_NAMES):
            eeg, emg_diff, emg_raw = split_eeg_emg(raw)
        elif raw.shape[1] == 7:
            eeg = raw[:, :6]
            emg_diff = raw[:, [6]]
            emg_raw = np.empty((len(raw), 0), dtype=np.float32)
        else:
            eeg = raw
            emg_diff = np.empty((len(raw), 0), dtype=np.float32)
            emg_raw = np.empty((len(raw), 0), dtype=np.float32)

    if len(eeg) != len(emg_diff) and emg_diff.size:
        raise ValueError(f"EEG and EMG length mismatch in {path}: {len(eeg)} vs {len(emg_diff)}")
    if len(eeg) != len(emg_raw) and emg_raw.size:
        raise ValueError(f"EEG and raw EMG length mismatch in {path}: {len(eeg)} vs {len(emg_raw)}")
    return eeg, emg_diff, emg_raw


def load_eeg_channels(path: Path) -> np.ndarray:
    eeg, _, _ = load_eeg_emg_parts(path)
    return np.asarray(eeg, dtype=float)


def load_training_channels(path: Path) -> np.ndarray:
    eeg, emg_diff, _ = load_eeg_emg_parts(path)
    if eeg.shape[1] != len(EEG_CHANNEL_NAMES):
        raise ValueError(f"Expected EEG shape (samples, 6), got {eeg.shape}")
    if emg_diff.ndim != 2 or emg_diff.shape[1] < 1:
        raise ValueError(f"Expected EMG diff shape (samples, 1), got {emg_diff.shape}")
    return np.concatenate([eeg, emg_diff[:, :1]], axis=1).astype(np.float32)


def load_visual_channels(path: Path) -> tuple[np.ndarray, list[str], list[int | None]]:
    eeg, emg_diff, emg_raw = load_eeg_emg_parts(path)
    arrays = [np.asarray(eeg, dtype=float)]
    names = EEG_CHANNEL_NAMES[: eeg.shape[1]]
    label_indices: list[int | None] = list(range(eeg.shape[1]))

    if emg_diff.size:
        arrays.append(np.asarray(emg_diff[:, :1], dtype=float))
        names.extend(EMG_DIFF_CHANNEL_NAMES[: emg_diff[:, :1].shape[1]])
        label_indices.extend([None] * emg_diff[:, :1].shape[1])
    if emg_raw.size:
        arrays.append(np.asarray(emg_raw[:, :2], dtype=float))
        names.extend(EMG_RAW_CHANNEL_NAMES[: emg_raw[:, :2].shape[1]])
        label_indices.extend([None] * emg_raw[:, :2].shape[1])

    return np.concatenate(arrays, axis=1), names, label_indices
