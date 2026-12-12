from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import torch

from .config import EEG_MODEL_ROOT, SeizureRuntimeConfig

SCRIPTS_DIR = EEG_MODEL_ROOT.parent
for path in [SCRIPTS_DIR, EEG_MODEL_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model import build_mouse_model  # noqa: E402


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def selected_device(cfg: SeizureRuntimeConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


class SeizureModelRunner:
    def __init__(self, cfg: SeizureRuntimeConfig) -> None:
        self.cfg = cfg
        self.device = selected_device(cfg)
        self.warmup_ms = 0.0
        self.run_config = load_json(Path(cfg.model_dir) / "run_config.json")
        self.model = self._build_model()
        checkpoint = torch.load(Path(cfg.model_dir) / "best.pt", map_location="cpu")
        self.model.load_state_dict(checkpoint.get("model", checkpoint))
        self.model.to(self.device)
        self.model.eval()
        self.channel_mapping = ["V1", "S1", "M1", "M2", "S2", "V2", "EMG_ch1_minus_ch8"]
        if cfg.warmup_on_start:
            self.warmup_ms = self.warmup()

    def _build_model(self) -> torch.nn.Module:
        c = self.run_config
        return build_mouse_model(
            backbone=str(c["backbone"]),
            n_channels=int(c.get("num_channels", 7)),
            n_classes=2,
            hidden_dim=int(c.get("hidden_dim", 128)),
            lstm_layers=int(c.get("lstm_layers", 1)),
            gru_layers=int(c.get("gru_layers", 1)),
            dropout=float(c.get("dropout", 0.0)),
            fusion=str(c.get("fusion", "concat")),
            feature_dim=int(c.get("feature_dim", 128)),
            emg_feature_dim=int(c.get("emg_feature_dim", 32)),
            eegnet_temporal_filters=int(c.get("eegnet_temporal_filters", 16)),
            eegnet_depth_multiplier=int(c.get("eegnet_depth_multiplier", 2)),
            eegnet_separable_filters=int(c.get("eegnet_separable_filters", 32)),
            eegnet_temporal_kernel=int(c.get("eegnet_temporal_kernel", 64)),
            target_fs=float(c.get("target_fs", self.cfg.target_fs)),
            window_seconds=float(c.get("window_seconds", self.cfg.window_seconds)),
            cnn2d_eeg_filters=c.get("cnn2d_eeg_filters", [64, 128, 256]),
            cnn2d_emg_filters=c.get("cnn2d_emg_filters", [16, 32, 64]),
            cnn2d_eeg_kernels=c.get("cnn2d_eeg_kernels", [51, 21, 9]),
            cnn2d_emg_kernels=c.get("cnn2d_emg_kernels", [51, 21, 9]),
            cnn2d_eeg_feature_dim=c.get("cnn2d_eeg_feature_dim"),
            cnn2d_emg_feature_dim=c.get("cnn2d_emg_feature_dim"),
            emg_hidden_dim=c.get("emg_hidden_dim"),
            shallow_filters=int(c.get("shallow_filters", 40)),
            shallow_temporal_kernel=int(c.get("shallow_temporal_kernel", 25)),
            shallow_pool_size=int(c.get("shallow_pool_size", 75)),
            shallow_pool_stride=int(c.get("shallow_pool_stride", 15)),
            shallow_use_eeg_only=bool(c.get("shallow_use_eeg_only", False)),
            stft_n_fft=int(c.get("stft_n_fft", 256)),
            stft_win_length=int(c.get("stft_win_length", 20)),
            stft_hop_length=int(c.get("stft_hop_length", 10)),
            stft_freq_bins=int(c.get("stft_freq_bins", 100)),
            stft_width=int(c.get("stft_width", 32)),
        )

    def predict_last_window(self, windows_batch) -> tuple[float, dict[str, float], list[float]]:
        t0 = perf_counter()
        x = torch.as_tensor(windows_batch, dtype=torch.float32, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t1 = perf_counter()
        with torch.inference_mode():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t2 = perf_counter()
            logits = self.model(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t3 = perf_counter()
            probs = torch.softmax(logits, dim=-1)[0, :, 1].detach().cpu().numpy().astype(float).tolist()
            t4 = perf_counter()
        timings = {
            "t_model_tensor_prepare_ms": (t1 - t0) * 1000.0,
            "t_model_forward_ms": (t3 - t2) * 1000.0,
            "t_model_output_ms": (t4 - t3) * 1000.0,
            "t_model_inference_latency_ms": (t4 - t1) * 1000.0,
            "t_model_infer_ms": (t4 - t1) * 1000.0,
        }
        return float(probs[-1]), timings, probs

    def warmup(self) -> float:
        if int(self.cfg.warmup_steps) <= 0:
            return 0.0
        dummy = torch.zeros(
            (1, self.cfg.n_windows, self.cfg.target_window_samples, 7),
            dtype=torch.float32,
            device=self.device,
        )
        t0 = perf_counter()
        with torch.inference_mode():
            for _ in range(int(self.cfg.warmup_steps)):
                _ = self.model(dummy)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        return (perf_counter() - t0) * 1000.0
