"""Shared configuration, path validation, and table helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


CODE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CODE_DIR.parents[2]
DATA_ROOT = PACKAGE_ROOT / "data/fig4/free_exploration"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a complete config; missing sections/keys are errors, not defaults."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = CODE_DIR / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Required config does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"protocol", "figure", "paths"}
    missing = sorted(required.difference(config or {}))
    if missing:
        raise ValueError(f"Config is missing required sections: {missing}")
    return config


def configured_path(config: dict[str, Any], key: str) -> Path:
    """Resolve one configured path relative to this code package."""
    value = config["paths"][key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"paths.{key} must be a non-empty relative or absolute path")
    path = Path(value)
    return path if path.is_absolute() else (CODE_DIR / path).resolve()


def read_manifest(config: dict[str, Any]) -> pd.DataFrame:
    path = configured_path(config, "manifest")
    if not path.is_file():
        raise FileNotFoundError(f"Required session manifest does not exist: {path}")
    frame = pd.read_csv(path).fillna("")
    required = {
        "record_type", "mouse_id", "session_id", "arena_setup_id", "pose_path",
        "eeg_path", "video_path", "source_start_s", "source_end_s",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Session manifest lacks columns: {missing}")
    if frame["session_id"].duplicated().any():
        duplicates = frame.loc[frame["session_id"].duplicated(), "session_id"].tolist()
        raise ValueError(f"Session IDs must be unique; duplicates: {duplicates}")
    return frame


def data_path(relative_path: str) -> Path:
    """Resolve a manifest path relative to the included data folder."""
    if not relative_path:
        raise ValueError("A required data path is empty")
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError(f"Manifest paths must be portable and relative: {relative_path}")
    resolved = (DATA_ROOT / path).resolve()
    if DATA_ROOT.resolve() not in resolved.parents:
        raise ValueError(f"Manifest path escapes the included data folder: {relative_path}")
    return resolved


def load_arena_registry(config: dict[str, Any]) -> dict[str, Any]:
    path = configured_path(config, "arena_registry")
    if not path.is_file():
        raise FileNotFoundError(f"Required arena registry does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)
    if not registry:
        raise ValueError("Arena registry is empty")
    return registry


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
