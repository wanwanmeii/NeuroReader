#!/usr/bin/env python3
"""Filter release-excluded seizure recordings from timing logs and rebuild summaries.

This utility rebuilds summaries from supplied call-level timing tables.
It does not run a model or measure new latency.
Use --output-root to validate the calculation without overwriting the frozen outputs.
Hardware-specific timings must be measured again on a different setup.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
LATENCY = ROOT / "result/fig2" / "assets" / "latency_validation"
FORMAL = LATENCY / "formal"
DEPLOYED = LATENCY / "deployed_runs"
PAPER_COPY = ROOT / "result/fig2" / "inputs" / "latency_summary_paper.csv"
FORMAL_POINTS = FORMAL / "latency_points_all_models.csv"
DEPLOYED_POINTS = DEPLOYED / "latency_points_all_runs.csv"
SUMMARY_STATS = ("n", "mean", "std", "median", "p95", "p99", "max")


def h5_release_keys() -> set[tuple[str, str]]:
    keys = {
        (path.parent.name, path.stem)
        for path in (ROOT / "data/fig2" / "inputs" / "eeg").glob("mouse*/*.h5")
    }
    if keys:
        return keys
    manifest = pd.read_csv(FORMAL / "h5_manifest.csv")
    return set(zip(manifest["mouse"].astype(str), manifest["recording"].astype(str)))


def describe(values: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(values.median()),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
    }


def write_formal(points: pd.DataFrame, destination: Path, paper_copy: Path) -> None:
    metrics = [c for c in points if c.startswith("t_") and c.endswith("_ms")]
    id_columns = ["model_id", "display_name", "model_family", "backbone", "seed"]
    seed_rows: list[dict] = []
    for keys, group in points.groupby(id_columns, sort=True, dropna=False):
        row = dict(zip(id_columns, keys))
        row.update({
            "n_points": int(len(group)),
            "n_files": int(group["file"].nunique()),
            "n_incremental_points": int((group["regularization_cache_action"] == "incremental_append").sum()),
        })
        for metric in metrics:
            row.update({f"{metric}_{stat}": value for stat, value in describe(group[metric]).items()})
        seed_rows.append(row)
    per_seed = pd.DataFrame(seed_rows)

    model_rows: list[dict] = []
    for model_id, group in points.groupby("model_id", sort=True):
        first = group.iloc[0]
        row = {c: first[c] for c in ("model_id", "display_name", "model_family", "backbone")}
        row.update({"n_seeds": int(group["seed"].nunique()), "n_points": int(len(group)), "n_files": int(group["file"].nunique())})
        for scope, mask in (
            ("all", np.ones(len(group), dtype=bool)),
            ("incremental", group["regularization_cache_action"].eq("incremental_append").to_numpy()),
        ):
            scoped = group.loc[mask]
            for metric in metrics:
                row.update({f"{scope}_{metric}_{stat}": value for stat, value in describe(scoped[metric]).items()})
        seed_model = per_seed.loc[per_seed["model_id"].eq(model_id)]
        for metric in metrics:
            means = seed_model[f"{metric}_mean"]
            row[f"seed_mean_{metric}_mean"] = float(means.mean())
            row[f"seed_mean_{metric}_std"] = float(means.std(ddof=1))
        model_rows.append(row)
    by_model = pd.DataFrame(model_rows)

    paper_rows: list[dict] = []
    for _, row in by_model.iterrows():
        paper_rows.append({
            "display_name": row["display_name"],
            "model_family": row["model_family"],
            "n_seeds": row["n_seeds"],
            "n_points": row["n_points"],
            "seed_mean_t_end_to_end_software_ms_mean": row["seed_mean_t_end_to_end_software_ms_mean"],
            "seed_mean_t_end_to_end_software_ms_std": row["seed_mean_t_end_to_end_software_ms_std"],
            "all_t_end_to_end_software_ms_median": row["all_t_end_to_end_software_ms_median"],
            "all_t_end_to_end_software_ms_p95": row["all_t_end_to_end_software_ms_p95"],
            "all_t_end_to_end_software_ms_max": row["all_t_end_to_end_software_ms_max"],
            "seed_mean_t_model_forward_ms_mean": row["seed_mean_t_model_forward_ms_mean"],
            "seed_mean_t_model_forward_ms_std": row["seed_mean_t_model_forward_ms_std"],
            "seed_mean_t_model_inference_latency_ms_mean": row["seed_mean_t_model_inference_latency_ms_mean"],
            "seed_mean_t_model_inference_latency_ms_std": row["seed_mean_t_model_inference_latency_ms_std"],
            "seed_mean_t_regularize_ms_mean": row["seed_mean_t_regularize_ms_mean"],
            "seed_mean_t_filter_ms_mean": row["seed_mean_t_filter_ms_mean"],
            "seed_mean_t_resample_ms_mean": row["seed_mean_t_resample_ms_mean"],
            "seed_mean_t_window_ms_mean": row["seed_mean_t_window_ms_mean"],
            "seed_mean_t_norm_ms_mean": row["seed_mean_t_norm_ms_mean"],
        })
    paper = pd.DataFrame(paper_rows)
    per_seed.to_csv(destination / "latency_summary_per_seed.csv", index=False, float_format="%.12g")
    by_model.to_csv(destination / "latency_summary_by_model_full.csv", index=False, float_format="%.12g")
    paper.to_csv(destination / "latency_summary_paper.csv", index=False, float_format="%.12g")
    paper_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(destination / "latency_summary_paper.csv", paper_copy)


DEPLOYED_METRICS = {
    "end_to_end_software_ms": "t_end_to_end_software_ms",
    "total_runtime_ms": "t_total_ms",
    "regularize_ms": "t_regularize_ms",
    "qc_and_filter_ms": "t_filter_ms",
    "resample_ms": "t_resample_ms",
    "window_ms": "t_window_ms",
    "normalization_ms": "t_norm_ms",
    "model_inference_ms": "t_model_inference_latency_ms",
    "model_forward_ms": "t_model_forward_ms",
}


def write_deployed(points: pd.DataFrame, destination: Path) -> None:
    run_rows: list[dict] = []
    for run, group in points.groupby("run", sort=True):
        row: dict = {"run": run, "n_points": int(len(group))}
        for public_name, source_name in DEPLOYED_METRICS.items():
            for stat, value in describe(group[source_name]).items():
                row[f"{public_name}_{stat}"] = value
        run_rows.append(row)
    by_run = pd.DataFrame(run_rows)

    pooled_rows: list[dict] = []
    scopes = {
        "all": points,
        "incremental_append": points.loc[points["regularization_cache_action"].eq("incremental_append")],
        "full_rebuild": points.loc[points["regularization_cache_action"].eq("full_rebuild")],
    }
    for scope, group in scopes.items():
        for public_name, source_name in DEPLOYED_METRICS.items():
            row = {"scope": scope, "metric": public_name, **describe(group[source_name])}
            pooled_rows.append(row)
    pooled = pd.DataFrame(pooled_rows)
    run_means = by_run["end_to_end_software_ms_mean"]
    all_e2e = points["t_end_to_end_software_ms"]
    paper = pd.DataFrame([{
        "model": "ShallowConvNet + GRU (deployed GUI checkpoint)",
        "independent_unit": "benchmark run",
        "n_independent_units": int(by_run["run"].nunique()),
        "mean_end_to_end_ms": float(run_means.mean()),
        "between_run_sd_ms": float(run_means.std(ddof=1)),
        "n_pooled_points": int(len(points)),
        "pooled_pointwise_jitter_sd_ms": float(all_e2e.std(ddof=1)),
        "pooled_median_ms": float(all_e2e.median()),
        "pooled_p95_ms": float(all_e2e.quantile(0.95)),
        "pooled_max_ms": float(all_e2e.max()),
    }])
    by_run.to_csv(destination / "latency_summary_by_run.csv", index=False, float_format="%.12g")
    pooled.to_csv(destination / "latency_summary_pooled.csv", index=False, float_format="%.12g")
    paper.to_csv(destination / "latency_summary_paper.csv", index=False, float_format="%.12g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Filter rows not represented in the released H5 tree and rewrite summaries.")
    parser.add_argument("--output-root", type=Path, help="Write rebuilt evidence under another repository-layout root (requires --write).")
    args = parser.parse_args()
    missing = [path for path in (FORMAL_POINTS, DEPLOYED_POINTS) if not path.is_file()]
    if missing:
        raise SystemExit(
            "Call-level timing evidence is missing from this checkout:\n"
            + "\n".join(f"  missing: {path.relative_to(ROOT).as_posix()}" for path in missing)
            + "\nSupply the two call-level timing CSVs at the paths shown above."
        )
    keys = h5_release_keys()
    if not keys:
        raise SystemExit("No released H5 keys found in the data tree or timing manifest.")

    formal_path = FORMAL / "latency_points_all_models.csv"
    formal = pd.read_csv(formal_path)
    original_formal_count = len(formal)
    formal["release_key"] = list(zip(formal["mouse"].astype(str), formal["recording"].astype(str)))
    formal = formal.loc[formal["release_key"].isin(keys)].drop(columns="release_key").copy()
    formal["file"] = [f"data/fig2/inputs/eeg/{m}/{r}.h5" for m, r in zip(formal["mouse"], formal["recording"])]

    deployed_path = DEPLOYED / "latency_points_all_runs.csv"
    deployed = pd.read_csv(deployed_path)
    original_deployed_count = len(deployed)
    def deployed_key(row: pd.Series) -> tuple[str, str] | None:
        parts = str(row["file"]).replace("\\", "/").split("/")
        mouse = next((part for part in parts if part.startswith("mouse")), None)
        return (mouse, str(row["recording"])) if mouse else None
    deployed["release_key"] = deployed.apply(deployed_key, axis=1)
    deployed = deployed.loc[deployed["release_key"].isin(keys)].drop(columns="release_key").copy()
    deployed["file"] = [f"data/fig2/inputs/eeg/{mouse}/{recording}.h5" for mouse, recording in (deployed_key(row) for _, row in deployed.iterrows())]

    manifest_path = FORMAL / "h5_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = manifest.loc[
        [(str(mouse), str(recording)) in keys for mouse, recording in zip(manifest["mouse"], manifest["recording"])]
    ].copy()
    manifest["file"] = [f"data/fig2/inputs/eeg/{mouse}/{recording}.h5" for mouse, recording in zip(manifest["mouse"], manifest["recording"])]

    print(f"Released H5 files: {len(keys)}; formal calls retained {len(formal)}/{original_formal_count}; deployed calls retained {len(deployed)}/{original_deployed_count}; H5 manifest candidates retained {len(manifest)}.")
    if not args.write:
        print("Dry run only. Pass --write to update point logs and summaries.")
        return
    output = args.output_root.resolve() if args.output_root else ROOT
    output_latency = output / LATENCY.relative_to(ROOT)
    output_formal = output_latency / "formal"
    output_deployed = output_latency / "deployed_runs"
    output_formal.mkdir(parents=True, exist_ok=True)
    output_deployed.mkdir(parents=True, exist_ok=True)
    formal.to_csv(output_formal / formal_path.name, index=False, float_format="%.12g")
    deployed.to_csv(output_deployed / deployed_path.name, index=False, float_format="%.12g")
    manifest.to_csv(output_formal / manifest_path.name, index=False, float_format="%.12g")
    write_formal(formal, output_formal, output / PAPER_COPY.relative_to(ROOT))
    write_deployed(deployed, output_deployed)
    print("Filtered point logs and rebuilt the formal and deployed latency summaries from raw calls.")


if __name__ == "__main__":
    main()
