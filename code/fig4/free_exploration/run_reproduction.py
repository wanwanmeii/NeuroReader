"""Run the complete portable reproduction of free-exploration figure 4a-d."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from coherence_analysis import run_coherence
from common import CODE_DIR, configured_path, load_config, read_manifest, write_json
from plot_fig4 import create_figures
from smooth_tracks import smooth_all
from group_statistics import calculate_group_statistics


def _compare_reference(config: dict, windows: pd.DataFrame, stats: pd.DataFrame) -> dict:
    reference_stats_path = configured_path(config, "reference_group_statistics")
    reference_windows_path = configured_path(config, "reference_state_windows")
    reference_track_path = configured_path(config, "reference_example_track")
    if not reference_stats_path.is_file() or not reference_windows_path.is_file() or not reference_track_path.is_file():
        return {"status": "FAIL", "reason": "one or more required reference tables are missing"}
    ref_stats = pd.read_csv(reference_stats_path)
    keys = ["channel_pair", "band"]
    compare_columns = ["mean_diff_z", "mean_diff_raw", "paired_t", "p_uncorrected", "q_bh_within_band"]
    merged = stats.merge(ref_stats, on=keys, suffixes=("_new", "_ref"), validate="one_to_one")
    differences = {}
    for name in compare_columns:
        left, right = merged[f"{name}_new"].to_numpy(float), merged[f"{name}_ref"].to_numpy(float)
        differences[name] = float(np.nanmax(np.abs(left - right)))
    ref_windows = pd.read_csv(reference_windows_path)
    window_keys = ["session_id", "mouse_id", "t_start", "t_end", "state", "state_purity"]
    current = windows[window_keys].sort_values(window_keys[:4] + ["state"]).reset_index(drop=True)
    expected = ref_windows[window_keys].sort_values(window_keys[:4] + ["state"]).reset_index(drop=True)
    windows_match = len(current) == len(expected)
    if windows_match:
        for column in ["session_id", "mouse_id", "state"]:
            windows_match &= current[column].astype(str).equals(expected[column].astype(str))
        for column in ["t_start", "t_end", "state_purity"]:
            windows_match &= bool(np.allclose(current[column], expected[column], atol=1e-10, rtol=0))
    example_id = config["figure"]["example_session_id"]
    current_track_path = configured_path(config, "derived_root") / "smoothed_tracks" / f"{example_id}.csv"
    track_columns = ["x_savgol_cm", "y_savgol_cm", "speed_savgol_cm_s"]
    current_track = pd.read_csv(current_track_path, usecols=["frame_idx", *track_columns])
    reference_track = pd.read_csv(reference_track_path)
    track_match = len(current_track) == len(reference_track)
    track_differences = {}
    if track_match:
        track_match &= current_track["frame_idx"].astype(int).equals(reference_track["frame_idx"].astype(int))
        for column in track_columns:
            observed = current_track[column].to_numpy(float)
            expected_values = reference_track[column].to_numpy(float)
            track_match &= np.array_equal(np.isnan(observed), np.isnan(expected_values))
            finite = np.isfinite(observed) & np.isfinite(expected_values)
            difference = float(np.max(np.abs(observed[finite] - expected_values[finite]))) if finite.any() else 0.0
            track_differences[column] = difference
            track_match &= difference <= 1e-8
    max_difference = max(differences.values(), default=0.0)
    passed = windows_match and bool(track_match) and max_difference <= 1e-8
    return {
        "status": "PASS" if passed else "FAIL",
        "windows_match": bool(windows_match),
        "example_track_match": bool(track_match),
        "example_track_rows": int(len(current_track)),
        "example_track_max_absolute_differences": track_differences,
        "window_rows_current": int(len(current)),
        "window_rows_reference": int(len(expected)),
        "max_absolute_group_statistic_differences": differences,
        "tolerance": 1e-8,
    }


def _write_report(config: dict, manifest: pd.DataFrame, windows: pd.DataFrame,
                  mouse_values: pd.DataFrame, group_stats: pd.DataFrame, comparison: dict) -> None:
    out = configured_path(config, "reports_root")
    out.mkdir(parents=True, exist_ok=True)
    analysis_manifest = manifest.loc[manifest["record_type"].eq("analysis")]
    state_counts = windows["state"].value_counts().to_dict()
    nominal = int((group_stats["p_uncorrected"] < 0.05).sum())
    fdr = int((group_stats["q_bh_within_band"] < 0.05).sum())
    lines = [
        "# Figure 4a-d reproduction run",
        "",
        f"Run time (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "## Inputs and sample scope",
        "",
        f"- EEG analysis sessions: {len(analysis_manifest)} from {analysis_manifest['mouse_id'].nunique()} mice ({', '.join(sorted(analysis_manifest['mouse_id'].unique()))}).",
        "- 14 big-arena sessions: mouse2 (8), mouse3 (3), mouse4 (1), mouse6 (2). Free-mouse behavior-only records are not included in panel d.",
        f"- Accepted 1 s windows: {len(windows)} total; still={state_counts.get('still_low_displacement', 0)}, moving={state_counts.get('moving_locomotor', 0)}. Other windows fail the 90% purity rule and are omitted.",
        f"- Mouse-level estimates: {mouse_values['mouse_id'].nunique()} independent mice; sessions are averaged within mouse before the paired test.",
        "",
        "## Main results",
        "",
        f"- Nominal p < 0.05: {nominal} channel-pair-by-band tests across all seven bands.",
        f"- BH q < 0.05 within each band (15 channel pairs per band): {fdr} tests across all seven bands.",
        f"- Reference comparison: **{comparison.get('status', 'not compared')}**.",
        f"- Mouse4 example track: {comparison.get('example_track_rows', 0)} frames checked against the frozen final smoothing table.",
        "",
        "## Reproduced files",
        "",
        "- `result/fig4/free_exploration/derived/smoothed_tracks/`: per-frame score-filtered and smoothed coordinates in px and cm, plus speed.",
        "- `result/fig4/free_exploration/derived/state_window_manifest.csv`: accepted state-pure overlapping EEG windows.",
        "- `result/fig4/free_exploration/derived/session_state_coherence.csv`: session x state x channel-pair x band estimates.",
        "- `result/fig4/free_exploration/derived/mouse_state_coherence.csv`: session-averaged mouse x state estimates.",
        "- `result/fig4/free_exploration/derived/coh_group_statistics.csv`: paired mouse-level tests, effect sizes, p values, and BH q values.",
        "- `result/fig4/free_exploration/figures/`: individual Fig. 4a–d panels.",
        "",
        "Panel b shades behavior states with a centered 1 s / 90% label. EEG windows for d are left-aligned 1 s windows at 0.5 s steps. Their exact timing rules differ and are documented in the technical note.",
    ]
    (out / "run_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Required YAML parameter file")
    parser.add_argument("--manuscript-only", action="store_true", help="Write labeled Fig. 4a–d PNGs only.")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else (CODE_DIR / args.config).resolve()
    config = load_config(config_path)
    manifest = read_manifest(config)
    print("[1/4] Smooth compact SLEAP tracks", flush=True)
    smooth_all(config)
    print("[2/4] Label state windows and estimate session coherence", flush=True)
    windows, session_values = run_coherence(config)
    print("[3/4] Aggregate mice and run paired tests", flush=True)
    mouse_values, group_stats = calculate_group_statistics(session_values)
    derived = configured_path(config, "derived_root")
    mouse_values.to_csv(derived / "mouse_state_coherence.csv", index=False)
    group_stats.to_csv(derived / "coh_group_statistics.csv", index=False)
    print("[4/4] Draw panels a-d", flush=True)
    create_figures(config, group_stats, png_only=args.manuscript_only)
    if not args.manuscript_only:
        from plot_beta_seed_profile import export
        export(config_path)

    comparison = _compare_reference(config, windows, group_stats)
    write_json(derived / "reference_comparison.json", comparison)
    _write_report(config, manifest, windows, mouse_values, group_stats, comparison)
    config_bytes = config_path.read_bytes()
    write_json(derived / "run_metadata.json", {
        "run_time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "record_count": int(len(manifest)),
        "analysis_session_count": int(manifest["record_type"].eq("analysis").sum()),
    })
    print(f"[reference] {comparison.get('status')}", flush=True)
    if comparison.get("status") == "FAIL":
        raise SystemExit("Reproduced outputs differ from the bundled reference; inspect result/fig4/free_exploration/derived/reference_comparison.json")
    print("Finished. See the reports, tables, and figures under result/fig4/free_exploration/.")


if __name__ == "__main__":
    main()
