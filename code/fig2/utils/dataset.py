"""Dataset utilities for sliced mouse EEG/EMG epochs."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from scipy import signal
except ImportError:  # pragma: no cover - fallback for minimal environments.
    signal = None


FS = 500
TARGET_FS = 128
EPOCH_SECONDS = 30.0
WINDOW_SECONDS = 4.0
WINDOW_STEP_SECONDS = 1.0
N_WINDOWS = int((EPOCH_SECONDS - WINDOW_SECONDS) / WINDOW_STEP_SECONDS) + 1
NORMALIZATION_MODES = {
    "none",
    "epoch_robust",
    "epoch_zscore",
    "window_robust",
    "window_zscore",
    "global_robust",
    "global_zscore",
}


def standardize_epoch_channels(epoch: np.ndarray, expected_channels: int | None) -> np.ndarray:
    if expected_channels is None or epoch.shape[1] == expected_channels:
        return epoch

    if expected_channels == 7 and epoch.shape[1] >= 8:
        eeg = epoch[:, 1:7]
        emg_diff = epoch[:, [0]] - epoch[:, [7]]
        return np.concatenate([eeg, emg_diff], axis=1).astype(np.float32)

    if expected_channels == 6 and epoch.shape[1] >= 8:
        return epoch[:, 1:7].astype(np.float32)

    raise ValueError(
        f"Expected {expected_channels} channels after dataset loading, got slice shape {epoch.shape}. "
        "If this is an old 8-channel mouse_dataset, rebuild it with utils/data_slicing.py --overwrite "
        "or set num_channels to a compatible value."
    )


def make_windows(epoch: np.ndarray, window_samples: int, step_samples: int, n_windows: int) -> np.ndarray:
    windows = np.empty((n_windows, window_samples, epoch.shape[1]), dtype=np.float32)
    for window_idx in range(n_windows):
        start = window_idx * step_samples
        windows[window_idx] = epoch[start : start + window_samples]
    return windows


def resample_windows(windows: np.ndarray, source_fs: float, target_fs: float | None) -> np.ndarray:
    if target_fs is None:
        return windows.astype(np.float32, copy=False)
    source_fs = float(source_fs)
    target_fs = float(target_fs)
    if target_fs <= 0:
        raise ValueError(f"target_fs must be positive or None, got {target_fs}")
    if math.isclose(source_fs, target_fs, rel_tol=0.0, abs_tol=1e-6):
        return windows.astype(np.float32, copy=False)
    if target_fs > source_fs:
        raise ValueError(f"target_fs={target_fs} exceeds source_fs={source_fs}; this loader only supports downsampling.")

    if signal is not None:
        source_i = int(round(source_fs))
        target_i = int(round(target_fs))
        common = math.gcd(source_i, target_i)
        return signal.resample_poly(windows, target_i // common, source_i // common, axis=1).astype(np.float32)

    warnings.warn(
        "scipy is not available; falling back to linear interpolation for input downsampling. "
        "Install scipy for anti-aliased resample_poly downsampling.",
        RuntimeWarning,
        stacklevel=2,
    )
    old_n = windows.shape[1]
    new_n = int(round(old_n * target_fs / source_fs))
    old_t = np.linspace(0.0, old_n / source_fs, old_n, endpoint=False)
    new_t = np.linspace(0.0, old_n / source_fs, new_n, endpoint=False)
    output = np.empty((windows.shape[0], new_n, windows.shape[2]), dtype=np.float32)
    for window_idx in range(windows.shape[0]):
        for channel_idx in range(windows.shape[2]):
            output[window_idx, :, channel_idx] = np.interp(new_t, old_t, windows[window_idx, :, channel_idx])
    return output


def normalize_windows(
    windows: np.ndarray,
    mode: str,
    stats: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    if mode == "none":
        return windows
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"Unknown normalization_mode={mode!r}; choices are {sorted(NORMALIZATION_MODES)}")

    if mode == "epoch_robust":
        center = np.nanmedian(windows, axis=(0, 1), keepdims=True)
        scale = np.nanquantile(np.abs(windows - center), 0.95, axis=(0, 1), keepdims=True)
    elif mode == "epoch_zscore":
        center = np.nanmean(windows, axis=(0, 1), keepdims=True)
        scale = np.nanstd(windows, axis=(0, 1), keepdims=True)
    elif mode == "window_robust":
        center = np.nanmedian(windows, axis=1, keepdims=True)
        scale = np.nanquantile(np.abs(windows - center), 0.95, axis=1, keepdims=True)
    elif mode == "window_zscore":
        center = np.nanmean(windows, axis=1, keepdims=True)
        scale = np.nanstd(windows, axis=1, keepdims=True)
    else:
        if stats is None:
            raise ValueError(f"normalization_mode={mode!r} requires train-derived normalization_stats")
        center = np.asarray(stats["center"], dtype=np.float32).reshape(1, 1, -1)
        scale = np.asarray(stats["scale"], dtype=np.float32).reshape(1, 1, -1)

    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return (windows - center) / scale


class MouseSliceDataset(Dataset):
    """Read 30 s sliced epochs and return 4 s windows plus window labels."""

    def __init__(
        self,
        dataset_dir: Path,
        manifest_name: str | list[str],
        normalize: bool = True,
        normalization_mode: str | None = None,
        normalization_stats: dict[str, np.ndarray] | None = None,
        expected_channels: int | None = 7,
        target_fs: float | None = TARGET_FS,
        cache_mode: str = "none",
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        manifest_names = [manifest_name] if isinstance(manifest_name, str) else list(manifest_name)
        manifests = []
        for name in manifest_names:
            manifest_path = self.dataset_dir / name
            if not manifest_path.exists():
                raise FileNotFoundError(f"Missing manifest: {manifest_path}")
            manifest = pd.read_csv(manifest_path)
            manifest["_manifest_name"] = name
            manifests.append(manifest)
        self.manifest_path = self.dataset_dir / manifest_names[0]
        self.manifest = pd.concat(manifests, ignore_index=True) if manifests else pd.DataFrame()
        if normalization_mode is None:
            normalization_mode = "epoch_robust" if normalize else "none"
        if normalize is False:
            normalization_mode = "none"
        if normalization_mode not in NORMALIZATION_MODES:
            raise ValueError(f"Unknown normalization_mode={normalization_mode!r}; choices are {sorted(NORMALIZATION_MODES)}")
        self.normalization_mode = normalization_mode
        self.normalization_stats = normalization_stats
        self.expected_channels = expected_channels
        self.target_fs = target_fs
        self.cache_mode = cache_mode
        self._cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if self.cache_mode not in {"none", "memory"}:
            raise ValueError("cache_mode must be 'none' or 'memory'")
        if self.cache_mode == "memory":
            self.build_memory_cache()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            return self._cache[idx]
        return self.load_item(idx)

    def load_item(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.manifest.iloc[idx]
        slice_path = Path(str(row["slice_path"]).replace("\\", "/"))
        label_path = Path(str(row["label_path"]).replace("\\", "/"))
        epoch = np.load(self.dataset_dir / slice_path).astype(np.float32)
        labels = np.load(self.dataset_dir / label_path).astype(np.int64)
        if epoch.ndim == 3:
            windows = np.stack([standardize_epoch_channels(window, self.expected_channels) for window in epoch]).astype(np.float32)
        else:
            epoch = standardize_epoch_channels(epoch, self.expected_channels)
            window_samples = int(row.get("window_samples", round(float(row.get("window_seconds", WINDOW_SECONDS)) * float(row.get("fs", FS)))))
            step_samples = int(row.get("window_step_samples", round(float(row.get("window_step_seconds", WINDOW_STEP_SECONDS)) * float(row.get("fs", FS)))))
            n_windows = int(row.get("n_windows", len(labels)))
            windows = make_windows(epoch, window_samples=window_samples, step_samples=step_samples, n_windows=n_windows)
        source_fs = float(row.get("fs", FS))
        windows = resample_windows(windows, source_fs=source_fs, target_fs=self.target_fs)
        windows = normalize_windows(windows, self.normalization_mode, stats=self.normalization_stats)
        windows = np.nan_to_num(windows, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        return torch.from_numpy(windows), torch.from_numpy(labels)

    def build_memory_cache(self) -> None:
        self._cache = [self.load_item(idx) for idx in range(len(self))]

    def profile_input_shape(self, expected_channels: int | None = None) -> tuple[int, int, int, int]:
        if self.manifest.empty:
            n_channels = int(expected_channels or self.expected_channels or 7)
            profile_fs = float(self.target_fs or FS)
            return (1, N_WINDOWS, int(round(WINDOW_SECONDS * profile_fs)), n_channels)
        row = self.manifest.iloc[0]
        n_windows = int(row.get("n_windows", N_WINDOWS))
        source_fs = float(row.get("fs", FS))
        target_fs = float(self.target_fs or source_fs)
        window_seconds = float(row.get("window_seconds", WINDOW_SECONDS))
        window_samples = int(round(window_seconds * target_fs))
        n_channels = int(expected_channels or self.expected_channels or 7)
        return (1, n_windows, window_samples, n_channels)
