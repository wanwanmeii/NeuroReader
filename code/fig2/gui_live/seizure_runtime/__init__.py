"""Lightweight seizure runtime package exports.

Import heavy runtime/model objects from ``seizure_runtime.runtime`` or
``seizure_runtime.model_loader`` explicitly.
"""

from .config import (
    SeizureRuntimeConfig,
    available_model_profiles,
    default_model_profile,
    runtime_config_from_profile,
)
from .result_types import QualityResult, SeizureResult

__all__ = [
    "SeizureRuntimeConfig",
    "available_model_profiles",
    "default_model_profile",
    "runtime_config_from_profile",
    "SeizureResult",
    "QualityResult",
]
