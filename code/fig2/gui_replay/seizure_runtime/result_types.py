from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityResult:
    quality_state: str
    bad_channels: list[int] = field(default_factory=list)
    qc_features: dict[str, Any] = field(default_factory=dict)


@dataclass
class SeizureResult:
    system_time: float
    device_time: float
    buffer_start_s: float
    buffer_end_s: float
    window_start_s: float
    window_end_s: float
    buffer_ready: bool
    model_mode: str
    probability: float | None
    decision: str
    quality: QualityResult
    window_probabilities: list[float] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    threshold_on: float = 0.5
    threshold_off: float = 0.5
