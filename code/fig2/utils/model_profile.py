"""Lightweight model complexity profiling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import reduce
from operator import mul

import torch
from torch import nn

FS = 500
WINDOW_SECONDS = 4
N_WINDOWS = 27


@dataclass
class ModelProfile:
    trainable_params: int
    macs: int
    flops: int
    profile_input_shape: tuple[int, ...]
    profile_note: str


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def default_profile_input_shape(
    n_channels: int,
    n_windows: int = N_WINDOWS,
    window_seconds: float = WINDOW_SECONDS,
    fs: int = FS,
) -> tuple[int, int, int, int]:
    return (1, int(n_windows), int(round(float(window_seconds) * fs)), int(n_channels))


def _prod(values: tuple[int, ...]) -> int:
    return int(reduce(mul, values, 1))


def _conv_macs(module: nn.Conv1d | nn.Conv2d, output: torch.Tensor) -> int:
    kernel_ops = (module.in_channels // module.groups) * _prod(tuple(module.kernel_size))
    return int(output.numel() * kernel_ops)


def _linear_macs(module: nn.Linear, output: torch.Tensor) -> int:
    return int(output.numel() * module.in_features)


def _lstm_macs(module: nn.LSTM, inputs: tuple[torch.Tensor, ...]) -> int:
    x = inputs[0]
    if not isinstance(x, torch.Tensor) or x.ndim < 3:
        return 0
    if module.batch_first:
        batch_size, seq_len = int(x.shape[0]), int(x.shape[1])
    else:
        seq_len, batch_size = int(x.shape[0]), int(x.shape[1])

    num_directions = 2 if module.bidirectional else 1
    layer_input_size = module.input_size
    total = 0
    for _ in range(module.num_layers):
        per_step_direction = 4 * module.hidden_size * (layer_input_size + module.hidden_size)
        total += batch_size * seq_len * num_directions * per_step_direction
        layer_input_size = module.hidden_size * num_directions
    return int(total)


def _gru_macs(module: nn.GRU, inputs: tuple[torch.Tensor, ...]) -> int:
    x = inputs[0]
    if not isinstance(x, torch.Tensor) or x.ndim < 3:
        return 0
    if module.batch_first:
        batch_size, seq_len = int(x.shape[0]), int(x.shape[1])
    else:
        seq_len, batch_size = int(x.shape[0]), int(x.shape[1])

    num_directions = 2 if module.bidirectional else 1
    layer_input_size = module.input_size
    total = 0
    for _ in range(module.num_layers):
        per_step_direction = 3 * module.hidden_size * (layer_input_size + module.hidden_size)
        total += batch_size * seq_len * num_directions * per_step_direction
        layer_input_size = module.hidden_size * num_directions
    return int(total)


def profile_model(
    model: nn.Module,
    n_channels: int,
    device: torch.device,
    input_shape: tuple[int, int, int, int] | None = None,
) -> dict[str, int | str | tuple[int, ...]]:
    """Estimate MACs/FLOPs for one 30 s epoch forward pass.

    The estimate counts Conv1d, Conv2d, Linear, LSTM, and GRU multiply-accumulate
    operations. FLOPs are reported with the common approximation FLOPs = 2 * MACs.
    """

    profile_input_shape = input_shape or default_profile_input_shape(n_channels)
    was_training = model.training
    macs = 0
    hooks = []

    def make_hook(module: nn.Module):
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output) -> None:
            nonlocal macs
            tensor_output = output[0] if isinstance(output, tuple) else output
            if isinstance(_module, (nn.Conv1d, nn.Conv2d)) and isinstance(tensor_output, torch.Tensor):
                macs += _conv_macs(_module, tensor_output)
            elif isinstance(_module, nn.Linear) and isinstance(tensor_output, torch.Tensor):
                macs += _linear_macs(_module, tensor_output)
            elif isinstance(_module, nn.LSTM):
                macs += _lstm_macs(_module, inputs)
            elif isinstance(_module, nn.GRU):
                macs += _gru_macs(_module, inputs)

        return hook

    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.LSTM, nn.GRU)):
            hooks.append(module.register_forward_hook(make_hook(module)))

    try:
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(profile_input_shape, dtype=torch.float32, device=device)
            model(dummy)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    profile = ModelProfile(
        trainable_params=count_trainable_parameters(model),
        macs=int(macs),
        flops=int(macs * 2),
        profile_input_shape=tuple(int(x) for x in profile_input_shape),
        profile_note="Approximate per configured epoch forward pass; counts Conv/Linear/LSTM/GRU MACs, FLOPs=2*MACs.",
    )
    return asdict(profile)
