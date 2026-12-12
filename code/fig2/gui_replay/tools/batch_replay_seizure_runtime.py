#!/usr/bin/env python3
# Usage:
#   python tools/batch_replay_seizure_runtime.py --runtime-config seizure_model/runtime_profiles.yml --input-root ../../../data/fig2/inputs/eeg --output results/replay/batch --max-steps 60

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
GUI_ROOT = ROOT.parent
PACKAGE_ROOT = GUI_ROOT.parents[2]
for p in [GUI_ROOT, ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seizure_runtime.config import available_model_profiles, default_model_profile  # noqa: E402


def safe_name(path: Path, root: Path) -> str:
    rel = path.resolve().relative_to(root.resolve())
    return "__".join(rel.with_suffix("").parts)


def discover_npz(input_root: Path) -> list[Path]:
    return sorted(path for path in input_root.rglob("*.npz") if path.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch replay NPZ files through GUI seizure runtime profiles.")
    parser.add_argument("--input-root", default=str(PACKAGE_ROOT / "data/fig2" / "inputs" / "eeg"), help="Root recursively containing released NPZ recordings.")
    parser.add_argument("--output", default="results/replay/batch", help="Output folder for per-file predictions and summary.")
    parser.add_argument("--runtime-config", required=True, help="YAML file defining model, preprocessing, and filter profiles.")
    parser.add_argument(
        "--model-profile",
        nargs="+",
        default=None,
        help="Profile id(s) in --runtime-config. If omitted, YAML default_profile is used.",
    )
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    runtime_config = Path(args.runtime_config)
    if not runtime_config.is_absolute():
        runtime_config = (GUI_ROOT / runtime_config).resolve()
    input_arg = Path(args.input_root)
    input_root = input_arg.resolve() if input_arg.is_absolute() else (GUI_ROOT / input_arg).resolve()
    output = (GUI_ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    profiles = args.model_profile or [default_model_profile(runtime_config)]
    valid_profiles = available_model_profiles(runtime_config)
    unknown = sorted(set(profiles) - set(valid_profiles))
    if unknown:
        raise ValueError(f"Unknown model profile(s) in runtime YAML: {unknown}. Choices: {sorted(valid_profiles)}")

    files = discover_npz(input_root)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No npz files found under {input_root}")

    replay_script = ROOT / "replay_npz_seizure_runtime.py"
    rows = []
    for profile in profiles:
        for npz_path in files:
            run_dir = output / profile / safe_name(npz_path, input_root)
            cmd = [
                sys.executable,
                str(replay_script),
                "--input",
                str(npz_path),
                "--output",
                str(run_dir),
                "--runtime-config",
                str(runtime_config),
                "--model-profile",
                profile,
            ]
            if args.max_steps is not None:
                cmd.extend(["--max-steps", str(args.max_steps)])
            completed = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
            row = {
                "profile": profile,
                "input": str(npz_path),
                "output": str(run_dir),
                "returncode": completed.returncode,
            }
            summary_path = run_dir / "summary.json"
            if summary_path.exists():
                row.update(json.loads(summary_path.read_text(encoding="utf-8")))
            else:
                row["stderr"] = completed.stderr[-2000:]
                row["stdout"] = completed.stdout[-2000:]
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "batch_summary.csv", index=False)
    profile_summary = (
        summary[summary["returncode"] == 0]
        .groupby("profile", dropna=False)
        .agg(
            n_files=("input", "count"),
            mean_total_ms=("mean_total_ms", "mean"),
            max_total_ms=("max_total_ms", "max"),
            mean_model_inference_latency_ms=("mean_model_inference_latency_ms", "mean"),
            max_model_inference_latency_ms=("max_model_inference_latency_ms", "max"),
            mean_end_to_end_software_latency_ms=("mean_end_to_end_software_latency_ms", "mean"),
            max_end_to_end_software_latency_ms=("max_end_to_end_software_latency_ms", "max"),
            mean_positive_rate=("positive_rate", "mean"),
        )
        .reset_index()
    )
    profile_summary.to_csv(output / "profile_latency_summary.csv", index=False)
    print(json.dumps({"output": str(output), "n_runs": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
