"""Mouse EEG model definitions used by the figure and GUI workflows."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class ResNetShortLSTM(nn.Module):
    """Encode each 4 s window with a short 1D ResNet, then classify with LSTM context.

    Expected input shape: (batch, n_windows, window_samples, n_channels).
    Output logits shape: (batch, n_windows, n_classes).
    """

    def __init__(
        self,
        n_channels: int = 8,
        n_classes: int = 2,
        hidden_dim: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4, stride=4),
            ResidualBlock1D(32, 64, stride=2),
            ResidualBlock1D(64, 64, stride=1),
            ResidualBlock1D(64, 128, stride=2),
            ResidualBlock1D(128, 128, stride=1),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_windows, window_samples, n_channels = x.shape
        x = x.reshape(batch_size * n_windows, window_samples, n_channels).permute(0, 2, 1)
        features = self.encoder(x).squeeze(-1)
        features = features.reshape(batch_size, n_windows, -1)
        output, _ = self.lstm(features)
        return self.classifier(output)


def conv2d_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def conv1d_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def _as_int_tuple(value, expected_len: int, name: str) -> tuple[int, ...]:
    if isinstance(value, int):
        raise ValueError(f"{name} must contain {expected_len} integers, got a single int")
    items = tuple(int(item) for item in value)
    if len(items) != expected_len:
        raise ValueError(f"{name} must contain {expected_len} integers, got {items}")
    return items


class WindowClassifier(nn.Module):
    def __init__(self, hidden_dim: int, n_classes: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_windows, hidden_dim = x.shape
        flat = x.reshape(batch_size * n_windows, hidden_dim)
        flat = self.dropout(flat)
        flat = F.relu(self.bn1(self.fc1(flat)))
        logits = self.fc2(flat)
        return logits.reshape(batch_size, n_windows, -1)


class FusionLSTMHead(nn.Module):
    """Fuse EEG and optional EMG feature sequences before classification."""

    def __init__(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        lstm_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if fusion not in {"concat", "gated"}:
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion!r}")
        self.fusion = fusion
        self.emg_dim = emg_dim
        self.hidden_dim = int(hidden_dim)
        self.emg_hidden_dim = int(emg_hidden_dim or hidden_dim)

        if fusion == "concat" or emg_dim == 0:
            self.lstm = nn.LSTM(
                input_size=eeg_dim + emg_dim,
                hidden_size=self.hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            self.classifier = WindowClassifier(self.hidden_dim, n_classes, dropout)
        else:
            self.eeg_lstm = nn.LSTM(
                input_size=eeg_dim,
                hidden_size=self.hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            self.emg_lstm = nn.LSTM(
                input_size=emg_dim,
                hidden_size=self.emg_hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            self.eeg_classifier = WindowClassifier(self.hidden_dim, n_classes, dropout)
            self.emg_classifier = WindowClassifier(self.emg_hidden_dim, n_classes, dropout)
            self.gate = nn.Sequential(
                nn.Linear(self.hidden_dim + self.emg_hidden_dim, self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 1),
                nn.Sigmoid(),
            )

    def forward(self, eeg_features: torch.Tensor, emg_features: torch.Tensor | None = None) -> torch.Tensor:
        if self.emg_dim == 0 or emg_features is None:
            output, _ = self.lstm(eeg_features)
            return self.classifier(output)

        if self.fusion == "concat":
            output, _ = self.lstm(torch.cat([eeg_features, emg_features], dim=-1))
            return self.classifier(output)

        eeg_output, _ = self.eeg_lstm(eeg_features)
        emg_output, _ = self.emg_lstm(emg_features)
        eeg_logits = self.eeg_classifier(eeg_output)
        emg_logits = self.emg_classifier(emg_output)
        gate = self.gate(torch.cat([eeg_output, emg_output], dim=-1))
        return gate * eeg_logits + (1.0 - gate) * emg_logits


class FusionGRUHead(nn.Module):
    """Fuse EEG and optional EMG feature sequences with GRU context."""

    def __init__(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        gru_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if fusion not in {"concat", "gated"}:
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion!r}")
        self.fusion = fusion
        self.emg_dim = emg_dim
        self.hidden_dim = int(hidden_dim)
        self.emg_hidden_dim = int(emg_hidden_dim or hidden_dim)

        if fusion == "concat" or emg_dim == 0:
            self.gru = nn.GRU(
                input_size=eeg_dim + emg_dim,
                hidden_size=self.hidden_dim,
                num_layers=gru_layers,
                batch_first=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.classifier = WindowClassifier(self.hidden_dim, n_classes, dropout)
        else:
            self.eeg_gru = nn.GRU(
                input_size=eeg_dim,
                hidden_size=self.hidden_dim,
                num_layers=gru_layers,
                batch_first=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.emg_gru = nn.GRU(
                input_size=emg_dim,
                hidden_size=self.emg_hidden_dim,
                num_layers=gru_layers,
                batch_first=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.eeg_classifier = WindowClassifier(self.hidden_dim, n_classes, dropout)
            self.emg_classifier = WindowClassifier(self.emg_hidden_dim, n_classes, dropout)
            self.gate = nn.Sequential(
                nn.Linear(self.hidden_dim + self.emg_hidden_dim, self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 1),
                nn.Sigmoid(),
            )

    def forward(self, eeg_features: torch.Tensor, emg_features: torch.Tensor | None = None) -> torch.Tensor:
        if self.emg_dim == 0 or emg_features is None:
            output, _ = self.gru(eeg_features)
            return self.classifier(output)

        if self.fusion == "concat":
            output, _ = self.gru(torch.cat([eeg_features, emg_features], dim=-1))
            return self.classifier(output)

        eeg_output, _ = self.eeg_gru(eeg_features)
        emg_output, _ = self.emg_gru(emg_features)
        eeg_logits = self.eeg_classifier(eeg_output)
        emg_logits = self.emg_classifier(emg_output)
        gate = self.gate(torch.cat([eeg_output, emg_output], dim=-1))
        return gate * eeg_logits + (1.0 - gate) * emg_logits

    def forward_stateful(
        self,
        eeg_features: torch.Tensor,
        emg_features: torch.Tensor | None = None,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run GRU with explicit hidden-state carry.

        Shapes:
        - eeg_features: [batch, time, eeg_dim]
        - emg_features: [batch, time, emg_dim] or None
        - returned hidden tensors: [num_layers, batch, hidden_dim]
        """

        state = state or {}
        if self.emg_dim == 0 or emg_features is None:
            output, h_new = self.gru(eeg_features, state.get("h"))
            return self.classifier(output), {"h": h_new}

        if self.fusion == "concat":
            features = torch.cat([eeg_features, emg_features], dim=-1)
            output, h_new = self.gru(features, state.get("h"))
            return self.classifier(output), {"h": h_new}

        eeg_output, eeg_h_new = self.eeg_gru(eeg_features, state.get("eeg_h"))
        emg_output, emg_h_new = self.emg_gru(emg_features, state.get("emg_h"))
        eeg_logits = self.eeg_classifier(eeg_output)
        emg_logits = self.emg_classifier(emg_output)
        gate = self.gate(torch.cat([eeg_output, emg_output], dim=-1))
        logits = gate * eeg_logits + (1.0 - gate) * emg_logits
        return logits, {"eeg_h": eeg_h_new, "emg_h": emg_h_new}


class CNN2DLSTM(nn.Module):
    """EEG 2D CNN + optional differential EMG 1D CNN + LSTM.

    Expected input shape: (batch, n_windows, window_samples, n_channels).
    If n_channels is 7, channels 0-5 are EEG and channel 6 is differential EMG.
    If n_channels is 6, only the EEG branch is used.
    """

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        hidden_dim: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.1,
        fusion: str = "concat",
        eeg_channels: int = 6,
        emg_channels: int = 1,
        cnn2d_eeg_filters: tuple[int, int, int] | list[int] = (64, 128, 256),
        cnn2d_emg_filters: tuple[int, int, int] | list[int] = (16, 32, 64),
        cnn2d_eeg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
        cnn2d_emg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
        cnn2d_eeg_feature_dim: int | None = None,
        cnn2d_emg_feature_dim: int | None = None,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if fusion not in {"concat", "gated"}:
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion!r}")
        eeg_filters = _as_int_tuple(cnn2d_eeg_filters, 3, "cnn2d_eeg_filters")
        emg_filters = _as_int_tuple(cnn2d_emg_filters, 3, "cnn2d_emg_filters")
        eeg_kernels = _as_int_tuple(cnn2d_eeg_kernels, 3, "cnn2d_eeg_kernels")
        emg_kernels = _as_int_tuple(cnn2d_emg_kernels, 3, "cnn2d_emg_kernels")
        eeg_feature_dim = int(cnn2d_eeg_feature_dim or eeg_filters[-1])
        emg_feature_dim = int(cnn2d_emg_feature_dim or emg_filters[-1])

        self.n_channels = n_channels
        self.eeg_channels = eeg_channels
        self.emg_channels = emg_channels if n_channels >= eeg_channels + emg_channels else 0
        self.fusion = fusion
        self.eeg_feature_dim = eeg_feature_dim
        self.emg_feature_dim = emg_feature_dim if self.emg_channels else 0
        self.eeg_encoder = nn.Sequential(
            conv2d_bn_relu(1, eeg_filters[0], kernel_size=(1, eeg_kernels[0]), stride=(1, 4), padding=(0, eeg_kernels[0] // 2), dropout=dropout),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            conv2d_bn_relu(eeg_filters[0], eeg_filters[1], kernel_size=(1, eeg_kernels[1]), stride=(1, 2), padding=(0, eeg_kernels[1] // 2), dropout=dropout),
            conv2d_bn_relu(eeg_filters[1], eeg_filters[2], kernel_size=(1, eeg_kernels[2]), stride=(1, 2), padding=(0, eeg_kernels[2] // 2), dropout=dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.eeg_projection = nn.Identity() if eeg_feature_dim == eeg_filters[-1] else nn.Linear(eeg_filters[-1], eeg_feature_dim)
        self.emg_encoder = nn.Sequential(
            conv1d_bn_relu(1, emg_filters[0], kernel_size=emg_kernels[0], stride=4, padding=emg_kernels[0] // 2, dropout=dropout),
            nn.MaxPool1d(kernel_size=4, stride=4),
            conv1d_bn_relu(emg_filters[0], emg_filters[1], kernel_size=emg_kernels[1], stride=2, padding=emg_kernels[1] // 2, dropout=dropout),
            conv1d_bn_relu(emg_filters[1], emg_filters[2], kernel_size=emg_kernels[2], stride=2, padding=emg_kernels[2] // 2, dropout=dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.emg_projection = nn.Identity() if emg_feature_dim == emg_filters[-1] else nn.Linear(emg_filters[-1], emg_feature_dim)

        self.head = self.build_head(
            eeg_dim=eeg_feature_dim,
            emg_dim=self.emg_feature_dim,
            hidden_dim=hidden_dim,
            recurrent_layers=lstm_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )

    def build_head(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        recurrent_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> nn.Module:
        return FusionLSTMHead(
            eeg_dim=eeg_dim,
            emg_dim=emg_dim,
            hidden_dim=hidden_dim,
            lstm_layers=recurrent_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )

    def encode_eeg(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1).unsqueeze(1)
        return self.eeg_projection(self.eeg_encoder(x).flatten(1))

    def encode_emg(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        return self.emg_projection(self.emg_encoder(x).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_windows, window_samples, n_channels = x.shape
        if n_channels != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {n_channels}")
        x = x.reshape(batch_size * n_windows, window_samples, n_channels)
        eeg_features = self.encode_eeg(x[:, :, : self.eeg_channels]).reshape(batch_size, n_windows, -1)
        if self.emg_channels == 0:
            return self.head(eeg_features)

        emg_start = self.eeg_channels
        emg_features = self.encode_emg(x[:, :, emg_start : emg_start + self.emg_channels]).reshape(batch_size, n_windows, -1)
        return self.head(eeg_features, emg_features)


class CNN2DGRU(CNN2DLSTM):
    """EEG 2D CNN + optional differential EMG 1D CNN + GRU."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        hidden_dim: int = 128,
        gru_layers: int = 1,
        dropout: float = 0.1,
        fusion: str = "concat",
        eeg_channels: int = 6,
        emg_channels: int = 1,
        cnn2d_eeg_filters: tuple[int, int, int] | list[int] = (64, 128, 256),
        cnn2d_emg_filters: tuple[int, int, int] | list[int] = (16, 32, 64),
        cnn2d_eeg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
        cnn2d_emg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
        cnn2d_eeg_feature_dim: int | None = None,
        cnn2d_emg_feature_dim: int | None = None,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            lstm_layers=gru_layers,
            dropout=dropout,
            fusion=fusion,
            eeg_channels=eeg_channels,
            emg_channels=emg_channels,
            cnn2d_eeg_filters=cnn2d_eeg_filters,
            cnn2d_emg_filters=cnn2d_emg_filters,
            cnn2d_eeg_kernels=cnn2d_eeg_kernels,
            cnn2d_emg_kernels=cnn2d_emg_kernels,
            cnn2d_eeg_feature_dim=cnn2d_eeg_feature_dim,
            cnn2d_emg_feature_dim=cnn2d_emg_feature_dim,
            emg_hidden_dim=emg_hidden_dim,
        )

    def build_head(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        recurrent_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> nn.Module:
        return FusionGRUHead(
            eeg_dim=eeg_dim,
            emg_dim=emg_dim,
            hidden_dim=hidden_dim,
            gru_layers=recurrent_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )


class EEGNet(nn.Module):
    """A compact EEGNet-style encoder that returns 128-dimensional features.

    Expected input shape: (batch, window_samples, n_channels).
    """

    def __init__(
        self,
        n_channels: int = 8,
        feature_dim: int = 128,
        temporal_filters: int = 16,
        depth_multiplier: int = 2,
        separable_filters: int = 32,
        temporal_kernel: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        depthwise_filters = temporal_filters * depth_multiplier
        self.temporal = nn.Sequential(
            nn.Conv2d(
                1,
                temporal_filters,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            ),
            nn.BatchNorm2d(temporal_filters),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                temporal_filters,
                depthwise_filters,
                kernel_size=(n_channels, 1),
                groups=temporal_filters,
                bias=False,
            ),
            nn.BatchNorm2d(depthwise_filters),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(
                depthwise_filters,
                depthwise_filters,
                kernel_size=(1, 16),
                padding=(0, 8),
                groups=depthwise_filters,
                bias=False,
            ),
            nn.Conv2d(depthwise_filters, separable_filters, kernel_size=1, bias=False),
            nn.BatchNorm2d(separable_filters),
            nn.ELU(inplace=True),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Linear(separable_filters, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1).unsqueeze(1)
        x = self.temporal(x)
        x = self.depthwise(x)
        x = self.separable(x).flatten(1)
        return self.projection(x)


class EEGNetLSTM(nn.Module):
    """Encode EEG with EEGNet and differential EMG with a small 1D CNN."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        hidden_dim: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.1,
        feature_dim: int = 128,
        emg_feature_dim: int = 32,
        eegnet_temporal_filters: int = 16,
        eegnet_depth_multiplier: int = 2,
        eegnet_separable_filters: int = 32,
        eegnet_temporal_kernel: int = 64,
        fusion: str = "concat",
        eeg_channels: int = 6,
        emg_channels: int = 1,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if fusion not in {"concat", "gated"}:
            raise ValueError(f"fusion must be 'concat' or 'gated', got {fusion!r}")
        self.n_channels = n_channels
        self.eeg_channels = eeg_channels
        self.emg_channels = emg_channels if n_channels >= eeg_channels + emg_channels else 0
        self.fusion = fusion
        self.eeg_encoder = EEGNet(
            n_channels=eeg_channels,
            feature_dim=feature_dim,
            temporal_filters=eegnet_temporal_filters,
            depth_multiplier=eegnet_depth_multiplier,
            separable_filters=eegnet_separable_filters,
            temporal_kernel=eegnet_temporal_kernel,
            dropout=dropout,
        )
        self.emg_encoder = nn.Sequential(
            conv1d_bn_relu(1, 8, kernel_size=51, stride=4, padding=25, dropout=dropout),
            nn.MaxPool1d(kernel_size=4, stride=4),
            conv1d_bn_relu(8, 16, kernel_size=21, stride=2, padding=10, dropout=dropout),
            conv1d_bn_relu(16, emg_feature_dim, kernel_size=9, stride=2, padding=4, dropout=dropout),
            nn.AdaptiveAvgPool1d(1),
        )

        self.head = self.build_head(
            eeg_dim=feature_dim,
            emg_dim=emg_feature_dim if self.emg_channels else 0,
            hidden_dim=hidden_dim,
            recurrent_layers=lstm_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )

    def build_head(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        recurrent_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> nn.Module:
        return FusionLSTMHead(
            eeg_dim=eeg_dim,
            emg_dim=emg_dim,
            hidden_dim=hidden_dim,
            lstm_layers=recurrent_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )

    def encode_eeg(self, x: torch.Tensor) -> torch.Tensor:
        return self.eeg_encoder(x)

    def encode_emg(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        return self.emg_encoder(x).flatten(1)

    def encode_windows(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, n_windows, window_samples, n_channels = x.shape
        if n_channels != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {n_channels}")
        flat = x.reshape(batch_size * n_windows, window_samples, n_channels)
        eeg_features = self.encode_eeg(flat[:, :, : self.eeg_channels]).reshape(batch_size, n_windows, -1)
        if self.emg_channels == 0:
            return eeg_features, None
        emg_start = self.eeg_channels
        emg_features = self.encode_emg(flat[:, :, emg_start : emg_start + self.emg_channels]).reshape(batch_size, n_windows, -1)
        return eeg_features, emg_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eeg_features, emg_features = self.encode_windows(x)
        if emg_features is None:
            return self.head(eeg_features)
        return self.head(eeg_features, emg_features)


class EEGNetGRU(EEGNetLSTM):
    """Encode EEG with EEGNet and differential EMG with a GRU head."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        hidden_dim: int = 128,
        gru_layers: int = 1,
        dropout: float = 0.1,
        feature_dim: int = 128,
        emg_feature_dim: int = 32,
        eegnet_temporal_filters: int = 16,
        eegnet_depth_multiplier: int = 2,
        eegnet_separable_filters: int = 32,
        eegnet_temporal_kernel: int = 64,
        fusion: str = "concat",
        eeg_channels: int = 6,
        emg_channels: int = 1,
        emg_hidden_dim: int | None = None,
    ) -> None:
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            lstm_layers=gru_layers,
            dropout=dropout,
            feature_dim=feature_dim,
            emg_feature_dim=emg_feature_dim,
            eegnet_temporal_filters=eegnet_temporal_filters,
            eegnet_depth_multiplier=eegnet_depth_multiplier,
            eegnet_separable_filters=eegnet_separable_filters,
            eegnet_temporal_kernel=eegnet_temporal_kernel,
            fusion=fusion,
            eeg_channels=eeg_channels,
            emg_channels=emg_channels,
            emg_hidden_dim=emg_hidden_dim,
        )

    def build_head(
        self,
        eeg_dim: int,
        emg_dim: int,
        hidden_dim: int,
        recurrent_layers: int,
        dropout: float,
        n_classes: int,
        fusion: str,
        emg_hidden_dim: int | None = None,
    ) -> nn.Module:
        return FusionGRUHead(
            eeg_dim=eeg_dim,
            emg_dim=emg_dim,
            hidden_dim=hidden_dim,
            gru_layers=recurrent_layers,
            dropout=dropout,
            n_classes=n_classes,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )

    def forward_stateful(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        eeg_features, emg_features = self.encode_windows(x)
        if not hasattr(self.head, "forward_stateful"):
            raise TypeError("forward_stateful is only available for GRU heads")
        return self.head.forward_stateful(eeg_features, emg_features, state)


class WindowBackboneWrapper(nn.Module):
    """Apply a single-window classifier independently to every 4 s window."""

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_windows, window_samples, n_channels = x.shape
        flat = x.reshape(batch_size * n_windows, window_samples, n_channels)
        logits = self.forward_window(flat)
        return logits.reshape(batch_size, n_windows, -1)


class EEGNetWindow(WindowBackboneWrapper):
    """Single-window EEGNet classifier without recurrent history.

    The historical ``backbone=eegnet`` entry in this repository is an
    EEGNet+LSTM model. This wrapper keeps the same EEGNet tokenizer but classifies
    each 4 s EEG window independently, which makes it a true no-RNN EEGNet
    baseline for realtime comparisons.
    """

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        feature_dim: int = 64,
        eegnet_temporal_filters: int = 16,
        eegnet_depth_multiplier: int = 2,
        eegnet_separable_filters: int = 32,
        eegnet_temporal_kernel: int = 64,
        dropout: float = 0.3,
        eeg_channels: int = 6,
    ) -> None:
        super().__init__()
        self.eeg_channels = min(int(eeg_channels), int(n_channels))
        self.encoder = EEGNet(
            n_channels=self.eeg_channels,
            feature_dim=feature_dim,
            temporal_filters=eegnet_temporal_filters,
            depth_multiplier=eegnet_depth_multiplier,
            separable_filters=eegnet_separable_filters,
            temporal_kernel=eegnet_temporal_kernel,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, n_classes),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x[:, :, : self.eeg_channels]))


class PSDMLPWindow(WindowBackboneWrapper):
    """Log-bandpower classifier for the PSD baseline requested by the user."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        target_fs: float = 256.0,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.target_fs = float(target_fs)
        self.bands = (
            (1.0, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 55.0),
            (65.0, min(100.0, self.target_fs / 2.0 - 1e-3)),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(n_channels * len(self.bands)),
            nn.Linear(n_channels * len(self.bands), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def bandpower_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_windows, samples, channels]
        spectrum = torch.fft.rfft(x, dim=1)
        power = spectrum.real.square() + spectrum.imag.square()
        freqs = torch.fft.rfftfreq(x.shape[1], d=1.0 / self.target_fs).to(x.device)
        features = []
        for low, high in self.bands:
            mask = (freqs >= low) & (freqs < high)
            if bool(mask.any()):
                features.append(torch.log(power[:, mask, :].mean(dim=1) + 1e-8))
            else:
                features.append(torch.zeros(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device))
        return torch.cat(features, dim=1)

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.bandpower_features(x))


class PSDCNNWindow(PSDMLPWindow):
    """Small CNN over channel x frequency-band PSD maps."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        target_fs: float = 256.0,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        WindowBackboneWrapper.__init__(self)
        self.target_fs = float(target_fs)
        self.bands = (
            (1.0, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (13.0, 30.0),
            (30.0, 55.0),
            (65.0, min(100.0, self.target_fs / 2.0 - 1e-3)),
        )
        self.n_channels = int(n_channels)
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32, n_classes),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        features = self.bandpower_features(x).reshape(x.shape[0], len(self.bands), self.n_channels).transpose(1, 2)
        return self.net(features.unsqueeze(1))


class ConvNeXtLiteWindow(WindowBackboneWrapper):
    """Small ConvNeXt-style 2D classifier over time x channels."""

    def __init__(self, n_channels: int = 7, n_classes: int = 2, dropout: float = 0.3, width: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=(7, 1), stride=(2, 1), padding=(3, 0), bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            self._block(width, dropout),
            nn.Conv2d(width, width * 2, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
            self._block(width * 2, dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, n_classes),
        )

    @staticmethod
    def _block(width: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(width, width, kernel_size=(7, 1), padding=(3, 0), groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(width * 2, width, kernel_size=1),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.unsqueeze(1))


class DSAINetPatchEmbedding(nn.Module):
    """DSAINet patch embedding for EEG-only 4 s windows."""

    def __init__(
        self,
        eeg_channels: int,
        temporal_filters: int = 16,
        temporal_kernel: int = 64,
        depth_multiplier: int = 2,
        pooling_size1: int = 4,
        pooling_size2: int = 8,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        out_channels = temporal_filters * depth_multiplier
        self.out_channels = out_channels
        self.pooling_size1 = int(pooling_size1)
        self.pooling_size2 = int(pooling_size2)
        self.net = nn.Sequential(
            nn.Conv2d(1, temporal_filters, kernel_size=(1, temporal_kernel), padding="same", bias=False),
            nn.BatchNorm2d(temporal_filters),
            nn.Conv2d(
                temporal_filters,
                out_channels,
                kernel_size=(eeg_channels, 1),
                groups=temporal_filters,
                padding="valid",
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),
            nn.AvgPool2d((1, self.pooling_size1)),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=(1, 16), padding="same", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(),
            nn.AvgPool2d((1, self.pooling_size2)),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DSAINetPositionEncoding(nn.Module):
    """Learnable token position encoding used by DSAINet."""

    def __init__(self, emb_size: int, max_length: int, dropout: float) -> None:
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, max_length, emb_size))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.position[:, : x.shape[1], :].to(x.device))


class DSAINetConvTimeLayer(nn.Module):
    """Depthwise temporal convolution plus pointwise feed-forward residual."""

    def __init__(self, emb_size: int, kernel_size: int, expansion: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        ff_dim = expansion * emb_size
        groups = 4 if emb_size % 4 == 0 and ff_dim % 4 == 0 else 1
        self.depthwise = nn.Conv1d(
            emb_size,
            emb_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=emb_size,
            bias=False,
        )
        self.ff1 = nn.Conv1d(emb_size, ff_dim, kernel_size=1, groups=groups, bias=False)
        self.ff2 = nn.Conv1d(ff_dim, emb_size, kernel_size=1, groups=groups, bias=False)
        self.bn = nn.BatchNorm1d(emb_size)
        self.dropout = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.depthwise(x))
        y = F.gelu(self.ff1(y))
        y = self.ff2(y)
        y = self.dropout(self.bn(y))
        return x + self.alpha * y


class DSAINetConvTimeStack(nn.Module):
    def __init__(self, emb_size: int, kernels: tuple[int, ...], expansion: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [DSAINetConvTimeLayer(emb_size, kernel_size, expansion=expansion, dropout=dropout) for kernel_size in kernels]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class DSAINetIntraAttention(nn.Module):
    def __init__(self, emb_size: int, heads: int, dropout: float, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(emb_size, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, ffn_expansion * emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_expansion * emb_size, emb_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        return self.norm2(x + self.dropout(self.ffn(x)))


class DSAINetInterAttention(nn.Module):
    def __init__(self, emb_size: int, heads: int, dropout: float, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(emb_size, heads, dropout=dropout, batch_first=True)
        self.norm1a = nn.LayerNorm(emb_size)
        self.norm1b = nn.LayerNorm(emb_size)
        self.norm2a = nn.LayerNorm(emb_size)
        self.norm2b = nn.LayerNorm(emb_size)
        self.dropout = nn.Dropout(dropout)
        self.beta12 = nn.Parameter(torch.tensor(1.0))
        self.beta21 = nn.Parameter(torch.tensor(1.0))
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, ffn_expansion * emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_expansion * emb_size, emb_size),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out1, _ = self.attn(x1, x2, x2)
        y1 = self.norm1a(x1 + self.dropout(self.beta12 * out1))
        y1 = self.norm1b(y1 + self.dropout(self.ffn(y1)))
        out2, _ = self.attn(x2, x1, x1)
        y2 = self.norm2a(x2 + self.dropout(self.beta21 * out2))
        y2 = self.norm2b(y2 + self.dropout(self.ffn(y2)))
        return y1, y2


class DSAINetEEGWindow(WindowBackboneWrapper):
    """EEG-only DSAINet classifier adapted to the current 4 s window protocol.

    The original DSAINet is a raw EEG classifier. This wrapper deliberately
    ignores the differential EMG channel and uses only the first six EEG
    channels, so the comparison is against other EEG-only window backbones.
    """

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        target_fs: float = 256.0,
        window_seconds: float = 4.0,
        emb_size: int = 40,
        dropout: float = 0.25,
        eeg_channels: int = 6,
        heads: int = 4,
        attn_depth: int = 1,
    ) -> None:
        super().__init__()
        self.eeg_channels = min(int(eeg_channels), int(n_channels))
        samples = max(1, int(round(float(target_fs) * float(window_seconds))))
        self.patch = DSAINetPatchEmbedding(
            eeg_channels=self.eeg_channels,
            temporal_filters=16,
            temporal_kernel=64,
            depth_multiplier=2,
            pooling_size1=4,
            pooling_size2=8,
            dropout=dropout,
        )
        token_count = max(1, samples // (self.patch.pooling_size1 * self.patch.pooling_size2))
        patch_dim = self.patch.out_channels
        self.emb_size = int(emb_size)
        self.proj = nn.Linear(patch_dim, self.emb_size) if patch_dim != self.emb_size else nn.Identity()
        self.position = DSAINetPositionEncoding(self.emb_size, max_length=token_count + 8, dropout=dropout)
        self.branch1 = DSAINetConvTimeStack(self.emb_size, kernels=(11, 15), expansion=4, dropout=dropout)
        self.branch2 = DSAINetConvTimeStack(self.emb_size, kernels=(3, 7), expansion=4, dropout=dropout)
        self.alpha1 = nn.Parameter(torch.tensor(1.0))
        self.alpha2 = nn.Parameter(torch.tensor(1.0))
        self.intra1 = nn.ModuleList([DSAINetIntraAttention(self.emb_size, heads, dropout) for _ in range(attn_depth)])
        self.intra2 = nn.ModuleList([DSAINetIntraAttention(self.emb_size, heads, dropout) for _ in range(attn_depth)])
        self.inter = nn.ModuleList([DSAINetInterAttention(self.emb_size, heads, dropout) for _ in range(attn_depth)])
        self.token_attn = nn.Linear(self.emb_size, 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * self.emb_size, n_classes))

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        eeg = x[:, :, : self.eeg_channels].permute(0, 2, 1).unsqueeze(1)
        fmap = self.patch(eeg)
        a0 = fmap.squeeze(2).transpose(1, 2)
        a0 = self.proj(a0) * math.sqrt(self.emb_size)
        a0 = self.position(a0)

        z0 = a0.transpose(1, 2)
        a1 = self.branch1(z0).transpose(1, 2) + self.alpha1 * a0
        a2 = self.branch2(z0).transpose(1, 2) + self.alpha2 * a0
        for intra1, intra2, inter in zip(self.intra1, self.intra2, self.inter):
            a1 = intra1(a1)
            a2 = intra2(a2)
            a1, a2 = inter(a1, a2)

        x = torch.stack([a1, a2], dim=1)
        weights = torch.softmax(self.token_attn(x).squeeze(-1), dim=2)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=2)
        return self.classifier(pooled.flatten(1))


class ShallowConvNetWindow(WindowBackboneWrapper):
    """ShallowConvNet-style window classifier from DSAINet candidates."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        dropout: float = 0.3,
        filters: int = 40,
        temporal_kernel: int = 25,
        pool_size: int = 75,
        pool_stride: int = 15,
        use_eeg_only: bool = False,
        eeg_channels: int = 6,
    ) -> None:
        super().__init__()
        self.use_eeg_only = bool(use_eeg_only)
        self.spatial_channels = min(int(eeg_channels), int(n_channels)) if self.use_eeg_only else int(n_channels)
        self.temporal = nn.Conv2d(1, filters, kernel_size=(1, int(temporal_kernel)), bias=False)
        self.spatial = nn.Conv2d(filters, filters, kernel_size=(self.spatial_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(filters)
        self.pool = nn.AvgPool2d(kernel_size=(1, int(pool_size)), stride=(1, int(pool_stride)))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.LazyLinear(n_classes)

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_eeg_only:
            x = x[:, :, : self.spatial_channels]
        x = x.permute(0, 2, 1).unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.bn(x)
        x = torch.log(self.pool(x.square()) + 1e-8)
        x = self.dropout(x.flatten(1))
        return self.classifier(x)


class ShallowConvNetFeatureEncoder(nn.Module):
    """ShallowConvNet tokenizer for one 4 s EEG window.

    The pseudo-online datasets store six EEG channels plus one EMG-difference
    channel. This encoder can deliberately keep only the first six EEG
    channels, which lets the recurrent model test an EEG-only tokenizer without
    rebuilding the dataset in a new channel layout.
    """

    def __init__(
        self,
        n_channels: int = 7,
        feature_dim: int = 128,
        dropout: float = 0.3,
        filters: int = 40,
        temporal_kernel: int = 25,
        pool_size: int = 75,
        pool_stride: int = 15,
        use_eeg_only: bool = True,
        eeg_channels: int = 6,
    ) -> None:
        super().__init__()
        self.use_eeg_only = bool(use_eeg_only)
        self.spatial_channels = min(int(eeg_channels), int(n_channels)) if self.use_eeg_only else int(n_channels)
        self.temporal = nn.Conv2d(1, filters, kernel_size=(1, int(temporal_kernel)), bias=False)
        self.spatial = nn.Conv2d(filters, filters, kernel_size=(self.spatial_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(filters)
        self.pool = nn.AvgPool2d(kernel_size=(1, int(pool_size)), stride=(1, int(pool_stride)))
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.LazyLinear(int(feature_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_eeg_only:
            x = x[:, :, : self.spatial_channels]
        x = x.permute(0, 2, 1).unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.bn(x)
        x = torch.log(self.pool(x.square()) + 1e-8)
        x = self.dropout(x.flatten(1))
        return self.projection(x)


class ShallowConvNetGRU(nn.Module):
    """Encode 4 s EEG windows with ShallowConvNet, then classify with GRU context."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        hidden_dim: int = 64,
        gru_layers: int = 1,
        dropout: float = 0.3,
        feature_dim: int = 128,
        filters: int = 40,
        temporal_kernel: int = 25,
        pool_size: int = 75,
        pool_stride: int = 15,
        use_eeg_only: bool = True,
        eeg_channels: int = 6,
    ) -> None:
        super().__init__()
        self.encoder = ShallowConvNetFeatureEncoder(
            n_channels=n_channels,
            feature_dim=feature_dim,
            dropout=dropout,
            filters=filters,
            temporal_kernel=temporal_kernel,
            pool_size=pool_size,
            pool_stride=pool_stride,
            use_eeg_only=use_eeg_only,
            eeg_channels=eeg_channels,
        )
        self.gru = nn.GRU(
            input_size=int(feature_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(gru_layers),
            batch_first=True,
            dropout=dropout if int(gru_layers) > 1 else 0.0,
        )
        self.classifier = WindowClassifier(int(hidden_dim), n_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_windows, window_samples, n_channels = x.shape
        flat = x.reshape(batch_size * n_windows, window_samples, n_channels)
        features = self.encoder(flat).reshape(batch_size, n_windows, -1)
        output, _ = self.gru(features)
        return self.classifier(output)


class DeepConvNetWindow(WindowBackboneWrapper):
    """DeepConvNet-style window classifier from DSAINet candidates."""

    def __init__(self, n_channels: int = 7, n_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 5), bias=False),
            nn.Conv2d(25, 25, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(25),
            nn.ELU(inplace=True),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
            nn.Dropout(dropout),
            self._conv_block(25, 50, dropout),
            self._conv_block(50, 100, dropout),
            self._conv_block(100, 200, dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(200, n_classes),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 5), bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
            nn.Dropout(dropout),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 2, 1).unsqueeze(1))


class TorchSTFTFeatureMap(nn.Module):
    """Modern torch.stft feature extractor for 4 s windows.

    Input shape is [batch_windows, samples, channels]. Output shape is
    [batch_windows, channels, frequency_bins, time_bins]. DC is skipped so the
    first retained row is roughly 1 Hz when n_fft == target_fs.
    """

    def __init__(
        self,
        n_fft: int = 256,
        win_length: int = 20,
        hop_length: int = 10,
        freq_bins: int = 100,
    ) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.freq_bins = int(freq_bins)
        self.register_buffer("window", torch.hamming_window(self.win_length), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, samples, channels = x.shape
        flat = x.permute(0, 2, 1).reshape(batch_size * channels, samples)
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            onesided=True,
            return_complex=True,
        )
        power = torch.log(spec.abs().square() + 1e-8)
        if power.shape[1] > 1:
            end = min(power.shape[1], self.freq_bins + 1)
            power = power[:, 1:end, :]
        else:
            power = power[:, : self.freq_bins, :]
        power = power.reshape(batch_size, channels, power.shape[-2], power.shape[-1])
        mean = power.mean(dim=(-2, -1), keepdim=True)
        std = power.std(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        return (power - mean) / std


class STFTSmallCNNWindow(WindowBackboneWrapper):
    """Compact 2D CNN over STFT maps without recurrent context."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        dropout: float = 0.3,
        n_fft: int = 256,
        win_length: int = 20,
        hop_length: int = 10,
        freq_bins: int = 100,
        width: int = 32,
    ) -> None:
        super().__init__()
        width = int(width)
        self.stft = TorchSTFTFeatureMap(n_fft=n_fft, win_length=win_length, hop_length=hop_length, freq_bins=freq_bins)
        self.net = nn.Sequential(
            nn.Conv2d(n_channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, n_classes),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.stft(x))


class STFTResidualBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout * 0.5),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class STFTResNetLiteWindow(WindowBackboneWrapper):
    """Small ResNet-style STFT image classifier."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        dropout: float = 0.3,
        n_fft: int = 256,
        win_length: int = 20,
        hop_length: int = 10,
        freq_bins: int = 100,
        width: int = 32,
    ) -> None:
        super().__init__()
        width = int(width)
        self.stft = TorchSTFTFeatureMap(n_fft=n_fft, win_length=win_length, hop_length=hop_length, freq_bins=freq_bins)
        self.stem = nn.Sequential(
            nn.Conv2d(n_channels, width, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            STFTResidualBlock(width, dropout),
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.GELU(),
            STFTResidualBlock(width * 2, dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 2, n_classes))

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.blocks(self.stem(self.stft(x))))


class STFTDepthwiseSeparable(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class STFTMobileNetLiteWindow(WindowBackboneWrapper):
    """Depthwise-separable CNN over STFT maps."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        dropout: float = 0.3,
        n_fft: int = 256,
        win_length: int = 20,
        hop_length: int = 10,
        freq_bins: int = 100,
        width: int = 32,
    ) -> None:
        super().__init__()
        width = int(width)
        self.stft = TorchSTFTFeatureMap(n_fft=n_fft, win_length=win_length, hop_length=hop_length, freq_bins=freq_bins)
        self.net = nn.Sequential(
            nn.Conv2d(n_channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            STFTDepthwiseSeparable(width, width * 2, stride=2, dropout=dropout),
            STFTDepthwiseSeparable(width * 2, width * 2, stride=1, dropout=dropout),
            STFTDepthwiseSeparable(width * 2, width * 4, stride=2, dropout=dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, n_classes),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.stft(x))


class STFTAlexNetLiteWindow(WindowBackboneWrapper):
    """AlexNet-like STFT image classifier used as a heavier no-RNN baseline."""

    def __init__(
        self,
        n_channels: int = 7,
        n_classes: int = 2,
        dropout: float = 0.4,
        n_fft: int = 256,
        win_length: int = 20,
        hop_length: int = 10,
        freq_bins: int = 100,
        width: int = 32,
    ) -> None:
        super().__init__()
        width = int(width)
        self.stft = TorchSTFTFeatureMap(n_fft=n_fft, win_length=win_length, hop_length=hop_length, freq_bins=freq_bins)
        self.features = nn.Sequential(
            nn.Conv2d(n_channels, width, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4 * 4, width * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(width * 4, n_classes),
        )

    def forward_window(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(self.stft(x)))


def build_mouse_model(
    backbone: str,
    n_channels: int = 7,
    n_classes: int = 2,
    hidden_dim: int = 128,
    emg_hidden_dim: int | None = None,
    lstm_layers: int = 1,
    gru_layers: int = 1,
    dropout: float = 0.1,
    fusion: str = "concat",
    feature_dim: int = 128,
    emg_feature_dim: int = 32,
    target_fs: float = 128.0,
    window_seconds: float = 4.0,
    eegnet_temporal_filters: int = 16,
    eegnet_depth_multiplier: int = 2,
    eegnet_separable_filters: int = 32,
    eegnet_temporal_kernel: int = 64,
    cnn2d_eeg_filters: tuple[int, int, int] | list[int] = (64, 128, 256),
    cnn2d_emg_filters: tuple[int, int, int] | list[int] = (16, 32, 64),
    cnn2d_eeg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
    cnn2d_emg_kernels: tuple[int, int, int] | list[int] = (51, 21, 9),
    cnn2d_eeg_feature_dim: int | None = None,
    cnn2d_emg_feature_dim: int | None = None,
    shallow_filters: int = 40,
    shallow_temporal_kernel: int = 25,
    shallow_pool_size: int = 75,
    shallow_pool_stride: int = 15,
    shallow_use_eeg_only: bool = False,
    stft_n_fft: int = 256,
    stft_win_length: int = 20,
    stft_hop_length: int = 10,
    stft_freq_bins: int = 100,
    stft_width: int = 32,
) -> nn.Module:
    if backbone == "resnet_short":
        return ResNetShortLSTM(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )
    if backbone == "eegnet":
        return EEGNetLSTM(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            dropout=dropout,
            feature_dim=feature_dim,
            emg_feature_dim=emg_feature_dim,
            eegnet_temporal_filters=eegnet_temporal_filters,
            eegnet_depth_multiplier=eegnet_depth_multiplier,
            eegnet_separable_filters=eegnet_separable_filters,
            eegnet_temporal_kernel=eegnet_temporal_kernel,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )
    if backbone == "eegnet_gru":
        return EEGNetGRU(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            gru_layers=gru_layers,
            dropout=dropout,
            feature_dim=feature_dim,
            emg_feature_dim=emg_feature_dim,
            eegnet_temporal_filters=eegnet_temporal_filters,
            eegnet_depth_multiplier=eegnet_depth_multiplier,
            eegnet_separable_filters=eegnet_separable_filters,
            eegnet_temporal_kernel=eegnet_temporal_kernel,
            fusion=fusion,
            emg_hidden_dim=emg_hidden_dim,
        )
    if backbone == "eegnet_window":
        return EEGNetWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            feature_dim=feature_dim,
            eegnet_temporal_filters=eegnet_temporal_filters,
            eegnet_depth_multiplier=eegnet_depth_multiplier,
            eegnet_separable_filters=eegnet_separable_filters,
            eegnet_temporal_kernel=eegnet_temporal_kernel,
            dropout=dropout,
        )
    if backbone == "cnn2d_lstm":
        return CNN2DLSTM(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
            dropout=dropout,
            fusion=fusion,
            cnn2d_eeg_filters=cnn2d_eeg_filters,
            cnn2d_emg_filters=cnn2d_emg_filters,
            cnn2d_eeg_kernels=cnn2d_eeg_kernels,
            cnn2d_emg_kernels=cnn2d_emg_kernels,
            cnn2d_eeg_feature_dim=cnn2d_eeg_feature_dim,
            cnn2d_emg_feature_dim=cnn2d_emg_feature_dim,
            emg_hidden_dim=emg_hidden_dim,
        )
    if backbone == "cnn2d_gru":
        return CNN2DGRU(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            gru_layers=gru_layers,
            dropout=dropout,
            fusion=fusion,
            cnn2d_eeg_filters=cnn2d_eeg_filters,
            cnn2d_emg_filters=cnn2d_emg_filters,
            cnn2d_eeg_kernels=cnn2d_eeg_kernels,
            cnn2d_emg_kernels=cnn2d_emg_kernels,
            cnn2d_eeg_feature_dim=cnn2d_eeg_feature_dim,
            cnn2d_emg_feature_dim=cnn2d_emg_feature_dim,
            emg_hidden_dim=emg_hidden_dim,
        )
    if backbone == "psd_mlp":
        return PSDMLPWindow(n_channels=n_channels, n_classes=n_classes, target_fs=target_fs, hidden_dim=hidden_dim, dropout=dropout)
    if backbone == "psd_cnn":
        return PSDCNNWindow(n_channels=n_channels, n_classes=n_classes, target_fs=target_fs, hidden_dim=hidden_dim, dropout=dropout)
    if backbone == "convnext_lite":
        width = max(8, min(64, int(hidden_dim) // 2))
        return ConvNeXtLiteWindow(n_channels=n_channels, n_classes=n_classes, dropout=dropout, width=width)
    if backbone == "dsainet_eeg":
        heads = 4 if int(hidden_dim) % 4 == 0 else 1
        return DSAINetEEGWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            target_fs=target_fs,
            window_seconds=window_seconds,
            emb_size=hidden_dim,
            dropout=dropout,
            heads=heads,
        )
    if backbone == "shallowconvnet":
        return ShallowConvNetWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            dropout=dropout,
            filters=shallow_filters,
            temporal_kernel=shallow_temporal_kernel,
            pool_size=shallow_pool_size,
            pool_stride=shallow_pool_stride,
            use_eeg_only=shallow_use_eeg_only,
        )
    if backbone == "shallowconvnet_gru":
        return ShallowConvNetGRU(
            n_channels=n_channels,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            gru_layers=gru_layers,
            dropout=dropout,
            feature_dim=feature_dim,
            filters=shallow_filters,
            temporal_kernel=shallow_temporal_kernel,
            pool_size=shallow_pool_size,
            pool_stride=shallow_pool_stride,
            use_eeg_only=True,
        )
    if backbone == "deepconvnet":
        return DeepConvNetWindow(n_channels=n_channels, n_classes=n_classes, dropout=dropout)
    if backbone == "stft_small_cnn":
        return STFTSmallCNNWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            dropout=dropout,
            n_fft=stft_n_fft,
            win_length=stft_win_length,
            hop_length=stft_hop_length,
            freq_bins=stft_freq_bins,
            width=stft_width,
        )
    if backbone == "stft_resnet_lite":
        return STFTResNetLiteWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            dropout=dropout,
            n_fft=stft_n_fft,
            win_length=stft_win_length,
            hop_length=stft_hop_length,
            freq_bins=stft_freq_bins,
            width=stft_width,
        )
    if backbone == "stft_mobilenet_lite":
        return STFTMobileNetLiteWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            dropout=dropout,
            n_fft=stft_n_fft,
            win_length=stft_win_length,
            hop_length=stft_hop_length,
            freq_bins=stft_freq_bins,
            width=stft_width,
        )
    if backbone == "stft_alexnet_lite":
        return STFTAlexNetLiteWindow(
            n_channels=n_channels,
            n_classes=n_classes,
            dropout=dropout,
            n_fft=stft_n_fft,
            win_length=stft_win_length,
            hop_length=stft_hop_length,
            freq_bins=stft_freq_bins,
            width=stft_width,
        )
    raise ValueError(f"Unknown backbone: {backbone}")
