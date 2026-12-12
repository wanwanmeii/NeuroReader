"""Merge distributed fair-comparison worker outputs.

This script is intentionally separate from the training orchestrator. The
workers can write to independent result roots on different GPUs; this script
collects their per-run rows into one final, human-readable result package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PACKAGE_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_CODE_ROOT))

from benchmark.run_fair_model_comparison import aggregate, write_report


def read_per_run(root: Path) -> pd.DataFrame:
    path = root / "per_run_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["source_result_root"] = root.name
    return df


def merge_roots(roots: list[Path], output: Path) -> pd.DataFrame:
    frames = [read_per_run(root) for root in roots]
    frames = [df for df in frames if not df.empty]
    if not frames:
        raise FileNotFoundError("No per_run_metrics.csv files found in requested roots.")

    per_run = pd.concat(frames, ignore_index=True)
    required = ["analysis", "model_id", "seed"]
    missing = [col for col in required if col not in per_run.columns]
    if missing:
        raise ValueError(f"Cannot merge per-run rows; missing columns: {missing}")

    per_run = per_run.sort_values(required + ["source_result_root"]).drop_duplicates(required, keep="last")
    output.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(output / "per_run_metrics.csv", index=False)
    group = aggregate(per_run)
    group.to_csv(output / "group_summary.csv", index=False)
    write_report(per_run, group, output)
    return per_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True, help="Worker result roots to merge.")
    parser.add_argument("--output", default="../../result/fig2/main_benchmark/merged_workers", help="Merged output root, relative to the seizure code root.")
    args = parser.parse_args()

    roots = [Path(root) for root in args.roots]
    per_run = merge_roots(roots, Path(args.output))
    print(f"Merged {len(per_run)} unique run rows into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
