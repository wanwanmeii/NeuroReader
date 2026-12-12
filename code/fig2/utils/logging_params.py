"""Helpers for printing only parameters relevant to the current experiment."""

from __future__ import annotations

from argparse import Namespace
from typing import Any, Mapping


def summary_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        import json

        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def params_to_dict(params: Mapping[str, Any] | Namespace) -> dict[str, Any]:
    if isinstance(params, Namespace):
        return vars(params)
    return dict(params)


def existing_keys(params: dict[str, Any], keys: list[str]) -> list[str]:
    return [key for key in keys if key in params]


def recurrent_keys(backbone: str) -> list[str]:
    if backbone.endswith("_gru"):
        return ["hidden_dim", "emg_hidden_dim", "gru_layers", "dropout"]
    if backbone in {"resnet_short", "eegnet", "cnn2d_lstm"}:
        return ["hidden_dim", "emg_hidden_dim", "lstm_layers", "dropout"]
    return ["hidden_dim", "dropout"]


def backbone_keys(backbone: str) -> list[str]:
    if backbone in {"eegnet", "eegnet_window", "eegnet_gru"}:
        return [
            "feature_dim",
            "emg_feature_dim",
            "eegnet_temporal_filters",
            "eegnet_depth_multiplier",
            "eegnet_separable_filters",
            "eegnet_temporal_kernel",
        ]
    if backbone in {"cnn2d_lstm", "cnn2d_gru"}:
        return [
            "cnn2d_eeg_filters",
            "cnn2d_emg_filters",
            "cnn2d_eeg_kernels",
            "cnn2d_emg_kernels",
            "cnn2d_eeg_feature_dim",
            "cnn2d_emg_feature_dim",
        ]
    if backbone == "resnet_short":
        return []
    if backbone == "shallowconvnet":
        return [
            "shallow_filters",
            "shallow_temporal_kernel",
            "shallow_pool_size",
            "shallow_pool_stride",
            "shallow_use_eeg_only",
        ]
    if backbone in {"stft_small_cnn", "stft_resnet_lite", "stft_mobilenet_lite", "stft_alexnet_lite"}:
        return [
            "stft_n_fft",
            "stft_win_length",
            "stft_hop_length",
            "stft_freq_bins",
            "stft_width",
        ]
    return []


def fusion_keys(backbone: str) -> list[str]:
    if backbone in {"eegnet", "eegnet_gru", "cnn2d_lstm", "cnn2d_gru"}:
        return ["fusion"]
    return []


def section_lines(title: str, params: dict[str, Any], keys: list[str]) -> list[str]:
    present = existing_keys(params, keys)
    if not present:
        return []
    lines = [f"{title}:"]
    for key in present:
        lines.append(f"  {key}: {summary_value(params[key])}")
    return lines


def relevant_parameter_lines(params: Mapping[str, Any] | Namespace) -> list[str]:
    data = params_to_dict(params)
    backbone = str(data.get("backbone", ""))
    lines = ["Experiment Parameters:"]

    sections = [
        (
            "Run / Data",
            [
                "project_name",
                "results",
                "dataset_config",
                "dataset_id",
                "dataset",
                "cv_protocol",
                "fold_id",
                "include_aug",
                "seed",
                "cpu",
            ],
        ),
        (
            "Input",
            [
                "num_channels",
                "target_fs",
                "normalization_mode",
                "no_normalize",
                "cache_mode",
                "num_workers",
                "no_pin_memory",
            ],
        ),
        (
            "Training",
            [
                "epochs",
                "batch_size",
                "lr",
                "weight_decay",
                "class_weight_mode",
                "positive_weight_scale",
                "label_smoothing",
                "amp",
            ],
        ),
        (
            "Model Backbone",
            ["backbone", *backbone_keys(backbone)],
        ),
        (
            "Temporal Head",
            recurrent_keys(backbone),
        ),
        (
            "Fusion",
            fusion_keys(backbone),
        ),
        (
            "Event Evaluation",
            [
                "event_threshold",
                "event_merge_gap",
                "event_min_duration",
                "event_match_overlap",
                "auto_event_threshold",
                "auto_event_thresholds",
                "auto_event_merge_gaps",
                "auto_event_min_durations",
                "selection_metric",
            ],
        ),
    ]

    for title, keys in sections:
        lines.extend(section_lines(title, data, keys))
    return lines

