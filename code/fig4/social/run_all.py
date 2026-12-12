"""Run the four Fig. 4 social-analysis stages in order."""

from __future__ import annotations

import hashlib
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd



CODE = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
RESULT_ROOT = PACKAGE_ROOT / "result/fig4/social"
REFERENCE_ROOT = PACKAGE_ROOT / "data/fig4/social/reference"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs() -> pd.DataFrame:
    from common import read_sessions, release_path

    sessions = read_sessions()
    manifest = pd.DataFrame({"relative_path": sorted(set(sessions["eeg_path"]) | set(sessions["sleap_path"]))})
    errors = []
    for row in manifest.itertuples(index=False):
        try:
            release_path(row.relative_path)
        except (FileNotFoundError, ValueError) as error:
            errors.append(str(error))
    if errors:
        raise RuntimeError("Input integrity check failed:\n" + "\n".join(errors))
    print(f"Analysis inputs found ({len(manifest)} EEG/pose files).", flush=True)
    return manifest


def verify_outputs(input_count: int) -> None:
    audit = [
        {"check": "Analysis inputs", "status": "PASS", "detail": f"{input_count} required EEG/pose files found."}
    ]
    failures = []

    behavior = pd.read_csv(RESULT_ROOT / "derived" / "behavior" / "session_qc_summary.csv")
    behavior_match = (
        len(behavior) == 11
        and behavior["frame_count_matches_reference"].all()
        and behavior["contact_frames_match_reference"].all()
        and int(behavior["n_frames"].sum()) == 111_413
        and int(behavior["contact_frames"].sum()) == 4_213
    )
    detail = (
        f"sessions={len(behavior)}, frames={int(behavior['n_frames'].sum())}, "
        f"valid={int(behavior['valid_frames'].sum())}, contact_frames={int(behavior['contact_frames'].sum())}"
    )
    audit.append({"check": "Behavior labels", "status": "PASS" if behavior_match else "FAIL", "detail": detail})
    if not behavior_match:
        failures.append("Frame counts or contact labels differ from the frozen session QC reference.")

    statistics = pd.read_csv(RESULT_ROOT / "derived" / "statistics" / "paired_statistics.csv")
    test_count_match = len(statistics) == 105 and statistics["n_mice"].eq(5).all()
    audit.append(
        {
            "check": "Paired tests",
            "status": "PASS" if test_count_match else "FAIL",
            "detail": f"tests={len(statistics)}, n_mice range={statistics['n_mice'].min()}–{statistics['n_mice'].max()}",
        }
    )
    if not test_count_match:
        failures.append("Expected 105 tests with five paired mice per test.")

    reference = pd.read_csv(REFERENCE_ROOT / "high_gamma_reference.csv")
    actual_high = statistics[statistics["band"].eq("high_gamma")].copy()
    actual_high["pair_key"] = actual_high.apply(lambda row: "|".join(sorted((row["source"], row["target"]))), axis=1)
    reference["pair_key"] = reference.apply(lambda row: "|".join(sorted((row["source"], row["target"]))), axis=1)
    merged = reference.merge(actual_high, on="pair_key", suffixes=("_ref", "_actual"), validate="one_to_one")
    matched = len(merged) == 15
    if matched:
        for reference_column, actual_column in (
            ("mean_difference", "mean_difference_contact_minus_nonsocial"),
            ("t_statistic_ref", "t_statistic_actual"),
            ("p_two_sided_ref", "p_two_sided_actual"),
            ("q_bh_within_band_ref", "q_bh_within_band_actual"),
        ):
            matched = matched and bool(
                np.allclose(merged[reference_column], merged[actual_column], atol=5e-6, rtol=0.0, equal_nan=True)
            )
    nominal = int(((actual_high["p_two_sided"] < 0.05)).sum())
    fdr = int(((actual_high["q_bh_within_band"] < 0.05)).sum())
    audit.append(
        {
            "check": "High-gamma frozen statistics",
            "status": "PASS" if matched else "FAIL",
            "detail": f"matched_pairs={len(merged)}/15, nominal={nominal}, FDR={fdr}; tolerance=5e-6",
        }
    )
    if not matched:
        failures.append("High-gamma results differ from the packaged frozen statistics reference.")

    from verify_paper_panels import verify

    try:
        paper_report = verify()
        audit.append({"check": "Approved paper assets", "status": "PASS",
                      "detail": f"{paper_report['checked_outputs']} assets, {paper_report['checked_plot_tiffs']} plot TIFFs checked"})
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        audit.append({"check": "Approved paper assets", "status": "FAIL", "detail": str(error)})
        failures.append(str(error))

    report_dir = RESULT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(report_dir / "reproduction_check.csv", index=False, encoding="utf-8-sig")
    for row in audit:
        print(f"[{row['status']}] {row['check']}: {row['detail']}", flush=True)
    if failures:
        raise RuntimeError("Reproduction audit failed:\n" + "\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-only", action="store_true", help="Write labeled manuscript PNGs only.")
    args = parser.parse_args()
    input_count = len(verify_inputs())
    for name in (
        "01_compute_behavior.py",
        "02_compute_eeg_features.py",
        "03_statistics.py",
        "paper_panels.py",
    ):
        print(f"\n=== {name} ===", flush=True)
        options = ["--formats", "png", "--text-only"] if args.manuscript_only and name == "paper_panels.py" else []
        subprocess.run([sys.executable, str(CODE / name), *options], cwd=CODE, check=True)
    verify_outputs(input_count)
    print("\nAll social Fig. 4 panels and audit tables were reproduced.", flush=True)


if __name__ == "__main__":
    main()
