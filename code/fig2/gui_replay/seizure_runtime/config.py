from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


GUI_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GUI_ROOT.parent
EEG_MODEL_ROOT = GUI_ROOT / "seizure_model"
RESULTS_SOTA_ROOT = EEG_MODEL_ROOT / "weights"
FINAL_MODEL_DIR = RESULTS_SOTA_ROOT / "seizure_detector_SOTA"
DEFAULT_CORE_MODEL_DIR = FINAL_MODEL_DIR
DEFAULT_MODEL_PROFILE = "seizure_detector_SOTA"
RUNTIME_CONFIG_YAML_PATH = EEG_MODEL_ROOT / "runtime_profiles.yml"


@dataclass
class SeizureRuntimeConfig:
    model_mode: str = DEFAULT_MODEL_PROFILE
    model_dir: Path = DEFAULT_CORE_MODEL_DIR
    source_fs: float = 1000.0
    target_fs: float = 256.0
    regularization_mode: str = "full_context"
    filter_mode: str = "rolling_filtfilt"
    filter_context_seconds: float = 30.0
    model_context_seconds: float = 30.0
    window_seconds: float = 4.0
    window_step_seconds: float = 1.0
    inference_period_seconds: float = 1.0
    highpass_hz: float = 0.1
    notch_base_hz: float = 50.0
    notch_mode: str = "base50"
    notch_q: float = 35.0
    threshold_on: float = 0.5
    threshold_off: float = 0.5
    max_good_gap_ms: float = 50.0
    max_warn_gap_ms: float = 250.0
    max_bad_missing_ms_30s: float = 1000.0
    bad_channel_std_uv: float = 1e-6
    flatline_abs_diff_uv: float = 1e-9
    flatline_ratio_bad: float = 0.8
    clipping_abs_uv: float = 5e4
    clipping_ratio_bad: float = 0.05
    device: str = "auto"
    warmup_on_start: bool = True
    warmup_steps: int = 2
    write_debug_npz: bool = False
    debug_max_steps: int = 5

    @property
    def n_windows(self) -> int:
        return int((self.model_context_seconds - self.window_seconds) / self.window_step_seconds) + 1

    @property
    def target_window_samples(self) -> int:
        return int(round(self.window_seconds * self.target_fs))

    @property
    def target_step_samples(self) -> int:
        return int(round(self.window_step_seconds * self.target_fs))

    @property
    def target_model_samples(self) -> int:
        return int(round(self.model_context_seconds * self.target_fs))


PROFILE_RUNTIME_FIELDS = tuple(
    key for key in SeizureRuntimeConfig.__dataclass_fields__.keys()
    if key not in {"model_mode"}
)
REQUIRED_PROFILE_FIELDS = (
    "label",
    "description",
    *PROFILE_RUNTIME_FIELDS,
)
REQUIRED_TOP_LEVEL_FIELDS = ("default_profile", "profiles")
REQUIRED_BENCHMARK_SCHEME_FIELDS = (
    "name",
    "profile",
    "regularization_mode",
    "filter_mode",
    "notch_mode",
    "filter_context_seconds",
    "source_fs",
    "threshold_on",
    "threshold_off",
)


def resolve_runtime_config_path(runtime_config_path: str | Path | None = None) -> Path:
    path = Path(runtime_config_path) if runtime_config_path is not None else RUNTIME_CONFIG_YAML_PATH
    return path if path.is_absolute() else (GUI_ROOT / path)


def _require_keys(mapping: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise KeyError(f"{where} is missing required YAML keys: {missing}")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"runtime YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"runtime YAML must contain a mapping: {path}")
    _require_keys(data, REQUIRED_TOP_LEVEL_FIELDS, "runtime YAML")
    if not isinstance(data["profiles"], dict) or not data["profiles"]:
        raise ValueError("runtime YAML key 'profiles' must be a non-empty mapping")
    return data


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def load_runtime_config_yaml(runtime_config_path: str | Path | None = None) -> dict[str, Any]:
    return _read_yaml(resolve_runtime_config_path(runtime_config_path))


def _profile_to_runtime(profile_name: str, profile: dict[str, Any]) -> dict[str, Any]:
    _require_keys(profile, REQUIRED_PROFILE_FIELDS, f"profile '{profile_name}'")
    out = dict(profile)
    model_dir = Path(out["model_dir"])
    if not model_dir.is_absolute():
        model_dir = GUI_ROOT / model_dir
    out["model_dir"] = model_dir
    return out


def available_model_profiles(runtime_config_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    data = load_runtime_config_yaml(runtime_config_path)
    profiles = {
        str(profile_name): _profile_to_runtime(str(profile_name), profile)
        for profile_name, profile in data["profiles"].items()
    }
    default_profile = str(data["default_profile"])
    if default_profile not in profiles:
        raise KeyError(f"runtime YAML default_profile '{default_profile}' is not in profiles")
    return profiles


def default_model_profile(runtime_config_path: str | Path | None = None) -> str:
    data = load_runtime_config_yaml(runtime_config_path)
    default_profile = str(data["default_profile"])
    if default_profile not in data["profiles"]:
        raise KeyError(f"runtime YAML default_profile '{default_profile}' is not in profiles")
    return default_profile


def benchmark_schemes_from_yaml(runtime_config_path: str | Path | None = None) -> list[dict[str, Any]]:
    data = load_runtime_config_yaml(runtime_config_path)
    benchmark = data.get("benchmark")
    if not isinstance(benchmark, dict):
        raise KeyError("runtime YAML is missing required 'benchmark' mapping for benchmark tools")
    schemes = benchmark.get("schemes")
    if not isinstance(schemes, list) or not schemes:
        raise ValueError("runtime YAML benchmark.schemes must be a non-empty list")
    out = []
    profiles = data["profiles"]
    for i, scheme in enumerate(schemes):
        if not isinstance(scheme, dict):
            raise ValueError(f"benchmark.schemes[{i}] must be a mapping")
        _require_keys(scheme, REQUIRED_BENCHMARK_SCHEME_FIELDS, f"benchmark.schemes[{i}]")
        profile = str(scheme["profile"])
        if profile not in profiles:
            raise KeyError(f"benchmark scheme '{scheme['name']}' references unknown profile '{profile}'")
        out.append(dict(scheme))
    return out


def _safe_profile_id(name: str) -> str:
    profile_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip())
    profile_id = profile_id.strip("._-")
    if not profile_id:
        raise ValueError("empty model profile id")
    return profile_id


def _registry_model_dir(profile_id: str) -> Path:
    return RESULTS_SOTA_ROOT / _safe_profile_id(profile_id)


def _copy_file_or_template(source_dir: Path, target_dir: Path, filename: str, template_dir: Path) -> None:
    source = source_dir / filename
    template = template_dir / filename
    if source.exists():
        shutil.copy2(source, target_dir / filename)
    elif template.exists():
        shutil.copy2(template, target_dir / filename)
    else:
        raise FileNotFoundError(f"missing required {filename}: neither {source} nor {template} exists")


def register_user_model_from_checkpoint(
    checkpoint_path: str | Path,
    profile_id: str,
    label: str | None = None,
    template_profile: str = DEFAULT_MODEL_PROFILE,
    runtime_config_path: str | Path | None = None,
) -> str:
    """Copy a checkpoint into weights/ and append a strict runtime YAML profile."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if checkpoint_path.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError(f"expected .pt or .pth checkpoint, got: {checkpoint_path}")

    runtime_yaml_path = resolve_runtime_config_path(runtime_config_path)
    runtime_yaml = load_runtime_config_yaml(runtime_yaml_path)
    profile_id = _safe_profile_id(profile_id)
    profiles = runtime_yaml["profiles"]
    if profile_id in profiles:
        raise ValueError(f"model profile already exists: {profile_id}")
    if template_profile not in profiles:
        raise ValueError(f"template profile not found: {template_profile}")

    target_dir = _registry_model_dir(profile_id)
    target_dir.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copy2(checkpoint_path, target_dir / "best.pt")
        template_profile_runtime = _profile_to_runtime(template_profile, profiles[template_profile])
        template_dir = Path(template_profile_runtime["model_dir"])
        source_dir = checkpoint_path.parent
        _copy_file_or_template(source_dir, target_dir, "run_config.json", template_dir)
        _copy_file_or_template(source_dir, target_dir, "selected_event_settings.json", template_dir)
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    new_profile = dict(profiles[template_profile])
    new_profile.update({
        "label": label or profile_id,
        "model_dir": str(target_dir.relative_to(GUI_ROOT)).replace("\\", "/"),
        "description": "User-registered model. Edit this YAML profile and run_config.json if the checkpoint uses a different protocol.",
    })
    _require_keys(new_profile, REQUIRED_PROFILE_FIELDS, f"profile '{profile_id}'")
    profiles[profile_id] = new_profile
    _write_yaml(runtime_yaml_path, runtime_yaml)
    return profile_id


def runtime_config_from_profile(
    profile_name: str | None = None,
    runtime_config_path: str | Path | None = None,
    **overrides: Any,
) -> SeizureRuntimeConfig:
    profile_name = profile_name or default_model_profile(runtime_config_path)
    profiles = available_model_profiles(runtime_config_path)
    if profile_name not in profiles:
        raise ValueError(f"Unknown seizure model profile: {profile_name}. Choices: {sorted(profiles)}")

    unknown_overrides = sorted(set(overrides) - set(SeizureRuntimeConfig.__dataclass_fields__))
    if unknown_overrides:
        raise KeyError(f"unknown SeizureRuntimeConfig override keys: {unknown_overrides}")

    profile = profiles[profile_name]
    values = {
        key: profile[key]
        for key in PROFILE_RUNTIME_FIELDS
    }
    values["model_mode"] = profile_name
    values["model_dir"] = Path(values["model_dir"])
    values.update({key: value for key, value in overrides.items() if value is not None})
    return SeizureRuntimeConfig(**values)


def runtime_config_to_record(cfg: SeizureRuntimeConfig) -> dict[str, Any]:
    record = asdict(cfg)
    record["model_dir"] = str(cfg.model_dir)
    record["n_windows"] = cfg.n_windows
    record["target_window_samples"] = cfg.target_window_samples
    record["target_step_samples"] = cfg.target_step_samples
    record["target_model_samples"] = cfg.target_model_samples
    record["raw_dependency_seconds"] = (
        cfg.filter_context_seconds + cfg.model_context_seconds - cfg.window_seconds
        if str(cfg.regularization_mode).lower() == "training_per_window"
        else max(cfg.filter_context_seconds, cfg.model_context_seconds)
    )
    record["raw_buffer_capacity_seconds"] = record["raw_dependency_seconds"] + 5.0
    return record


def write_runtime_record(
    output_path: str | Path,
    cfg: SeizureRuntimeConfig,
    runtime_config_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "runtime_config_path": str(resolve_runtime_config_path(runtime_config_path)),
        "runtime_config": runtime_config_to_record(cfg),
    }
    if extra:
        record.update(extra)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
