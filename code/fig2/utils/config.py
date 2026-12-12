"""Config and path helpers."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def normalize_keys(data: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, value in data.items():
        clean_key = str(key).replace("-", "_")
        if isinstance(value, dict):
            normalized[clean_key] = normalize_keys(value)
        else:
            normalized[clean_key] = value
    return normalized


def load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("YAML config support requires PyYAML. Install with: pip install pyyaml") from exc

    raw_path = Path(path)
    candidates = [raw_path] if raw_path.is_absolute() else [
        PROJECT_ROOT / raw_path,
        PROJECT_ROOT / "configs" / raw_path,
        Path.cwd() / raw_path,
    ]
    config_path = next((candidate for candidate in candidates if candidate.exists()), None)
    if config_path is None:
        tried = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Config file not found. Tried: {tried}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return normalize_keys(data)


def resolve_path(path: str | Path, base: Path = PROJECT_ROOT) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (base / candidate).resolve()


def resolve_dataset_dir(dataset_config: str | Path | None, dataset_id: str | None, fallback: str | Path = "mouse_dataset") -> Path:
    """Resolve a sliced dataset directory from dataset.yml or a direct path."""
    if not dataset_id:
        return resolve_path(fallback)

    config = load_yaml_config(dataset_config or "dataset.yml")
    datasets = config.get("datasets", {})
    if dataset_id not in datasets:
        available = ", ".join(sorted(datasets)) or "<none>"
        raise KeyError(f"Unknown dataset_id {dataset_id!r}. Available dataset ids: {available}")
    output_root = config.get("output_root", "mouse_dataset")
    return resolve_path(output_root) / dataset_id


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def iter_grid(defaults: dict[str, Any], grid: dict[str, Any]) -> list[dict[str, Any]]:
    if not grid:
        return [dict(defaults)]
    keys = list(grid.keys())
    values = [as_list(grid[key]) for key in keys]
    runs = []
    for combination in itertools.product(*values):
        params = dict(defaults)
        params.update(dict(zip(keys, combination)))
        runs.append(params)
    return runs


def compact_name(value: Any) -> str:
    text = str(value).lower()
    text = re.sub(r"[^a-z0-9_.-]+", "-", text)
    return text.strip("-")[:32] or "x"


def trial_name(index: int, changed: dict[str, Any]) -> str:
    if not changed:
        return f"trial_{index:03d}"
    pieces = [f"{key}-{compact_name(value)}" for key, value in changed.items()]
    return f"trial_{index:03d}_" + "__".join(pieces)[:120]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
