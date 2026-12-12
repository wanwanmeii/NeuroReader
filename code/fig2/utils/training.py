"""Training, evaluation, and prediction helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import MouseSliceDataset
from .metrics import Metrics, metrics_from_counts


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(force_cpu: bool = False) -> torch.device:
    return torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def compute_normalization_stats(dataset: MouseSliceDataset, mode: str) -> dict[str, np.ndarray] | None:
    """Estimate train-only channel statistics for global normalization modes."""
    if mode not in {"global_robust", "global_zscore"}:
        return None

    values_by_channel: list[list[np.ndarray]] = []
    for idx in range(len(dataset)):
        windows, _ = dataset[idx]
        array = windows.numpy().astype(np.float32, copy=False)
        if not values_by_channel:
            values_by_channel = [[] for _ in range(array.shape[-1])]
        flat = array.reshape(-1, array.shape[-1])
        for channel_idx in range(flat.shape[1]):
            values_by_channel[channel_idx].append(flat[:, channel_idx])

    if not values_by_channel:
        raise ValueError("Cannot compute global normalization stats from an empty training dataset")

    centers = []
    scales = []
    for channel_values in values_by_channel:
        values = np.concatenate(channel_values)
        values = values[np.isfinite(values)]
        if values.size == 0:
            centers.append(0.0)
            scales.append(1.0)
            continue
        if mode == "global_robust":
            center = float(np.nanmedian(values))
            scale = float(np.nanquantile(np.abs(values - center), 0.95))
        else:
            center = float(np.nanmean(values))
            scale = float(np.nanstd(values))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        centers.append(center)
        scales.append(scale)
    return {
        "center": np.asarray(centers, dtype=np.float32),
        "scale": np.asarray(scales, dtype=np.float32),
    }


def build_loaders(
    dataset_dir: Path,
    batch_size: int,
    normalize: bool,
    normalization_mode: str | None = None,
    expected_channels: int | None = 7,
    include_aug: bool = False,
    target_fs: float | None = 128.0,
    cache_mode: str = "memory",
    num_workers: int = 0,
    pin_memory: bool = True,
) -> tuple[MouseSliceDataset, MouseSliceDataset, MouseSliceDataset, DataLoader, DataLoader, DataLoader]:
    if normalization_mode is None:
        normalization_mode = "epoch_robust" if normalize else "none"
    if not normalize:
        normalization_mode = "none"
    train_manifests = ["manifest_train.csv"]
    if include_aug and (Path(dataset_dir) / "manifest_train_aug.csv").exists():
        train_manifests.append("manifest_train_aug.csv")
    normalization_stats = None
    if normalization_mode.startswith("global_"):
        stats_dataset = MouseSliceDataset(
            dataset_dir,
            train_manifests,
            normalize=False,
            normalization_mode="none",
            expected_channels=expected_channels,
            target_fs=target_fs,
            cache_mode="memory",
        )
        normalization_stats = compute_normalization_stats(stats_dataset, normalization_mode)

    train_dataset = MouseSliceDataset(
        dataset_dir,
        train_manifests,
        normalize=normalize,
        normalization_mode=normalization_mode,
        normalization_stats=normalization_stats,
        expected_channels=expected_channels,
        target_fs=target_fs,
        cache_mode=cache_mode,
    )
    val_dataset = MouseSliceDataset(
        dataset_dir,
        "manifest_val.csv",
        normalize=normalize,
        normalization_mode=normalization_mode,
        normalization_stats=normalization_stats,
        expected_channels=expected_channels,
        target_fs=target_fs,
        cache_mode=cache_mode,
    )
    test_dataset = MouseSliceDataset(
        dataset_dir,
        "manifest_test.csv",
        normalize=normalize,
        normalization_mode=normalization_mode,
        normalization_stats=normalization_stats,
        expected_channels=expected_channels,
        target_fs=target_fs,
        cache_mode=cache_mode,
    )
    loader_kwargs = {
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "persistent_workers": bool(num_workers > 0),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)
    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


def compute_class_weights(
    dataset: MouseSliceDataset,
    device: torch.device,
    mode: str = "balanced",
    positive_scale: float = 1.0,
) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"class weight mode must be 'balanced' or 'none', got {mode!r}")
    positives = 0
    total = 0
    for _, row in dataset.manifest.iterrows():
        label_path = Path(str(row["label_path"]).replace("\\", "/"))
        labels = np.load(dataset.dataset_dir / label_path)
        positives += int(labels.sum())
        total += int(labels.size)
    negatives = max(total - positives, 1)
    positives = max(positives, 1)
    weights = torch.tensor([total / (2.0 * negatives), total / (2.0 * positives)], dtype=torch.float32)
    weights[1] *= float(positive_scale)
    return weights.to(device)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str | None = None,
    show_progress: bool = False,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> Metrics:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_windows = 0
    tp = fp = tn = fn = 0

    iterator = tqdm(loader, desc=desc, leave=False) if show_progress and desc else loader
    grad_context = torch.enable_grad() if is_train else torch.no_grad()
    with grad_context:
        for windows, labels in iterator:
            windows = windows.to(device=device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=bool(use_amp and device.type == "cuda")):
                logits = model(windows)
                loss = criterion(logits.reshape(-1, 2), labels.reshape(-1))
            if is_train:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

            total_loss += float(loss.item()) * labels.numel()
            total_windows += int(labels.numel())
            pred = logits.detach().argmax(dim=-1)
            tp += int(((pred == 1) & (labels == 1)).sum().item())
            fp += int(((pred == 1) & (labels == 0)).sum().item())
            tn += int(((pred == 0) & (labels == 0)).sum().item())
            fn += int(((pred == 0) & (labels == 1)).sum().item())

    return metrics_from_counts(total_loss, total_windows, tp=tp, fp=fp, tn=tn, fn=fn)


def predict_to_dataframe(
    model: nn.Module,
    dataset: MouseSliceDataset,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> pd.DataFrame:
    model.eval()
    rows = []
    manifest = dataset.manifest.reset_index(drop=True)
    optional_meta_cols = [
        "source_npz",
        "mouse",
        "stage",
        "session",
        "recording_role",
        "manifest_row_index",
        "interval_index",
        "interval_start_s",
        "interval_end_s",
        "interval_label",
        "binary_label",
        "fine_label",
        "phase",
        "confidence",
    ]
    offset = 0
    with torch.no_grad():
        for windows, labels in loader:
            batch_rows = manifest.iloc[offset : offset + len(windows)].reset_index(drop=True)
            offset += len(windows)
            windows = windows.to(device=device, dtype=torch.float32, non_blocking=True)
            logits = model(windows)
            probability = torch.softmax(logits, dim=-1)[..., 1].cpu().numpy()
            prediction = (probability >= threshold).astype(int)
            labels_np = labels.numpy()
            del logits, windows
            for batch_idx, meta in batch_rows.iterrows():
                step_s = float(meta.get("window_step_seconds", 1.0))
                window_s = float(meta.get("window_seconds", 4.0))
                for window_idx in range(probability.shape[1]):
                    start_s = float(meta["epoch_start_s"]) + window_idx * step_s
                    row = {
                        "source_npy": meta["source_npy"],
                        "recording": meta["recording"],
                        "epoch_index": int(meta["epoch_index"]),
                        "window_index": int(window_idx),
                        "window_start_s": start_s,
                        "window_end_s": start_s + window_s,
                        "probability": float(probability[batch_idx, window_idx]),
                        "prediction": int(prediction[batch_idx, window_idx]),
                        "target": int(labels_np[batch_idx, window_idx]),
                    }
                    for col in optional_meta_cols:
                        row[col] = meta[col] if col in meta else ""
                    rows.append(row)
    return pd.DataFrame(rows)
