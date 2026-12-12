"""Correct TAES fields in the exact fair-comparison per-run table.

The historical scorer already stored partial overlap penalties. Its only
omission was the absolute errors left unmatched after overlap matching. Those
counts are preserved in the OVLP fields, so the exact corrected TAES values are
recoverable without rerunning inference:

    corrected false alarm = old partial false alarm + OVLP false positives
    corrected miss = old partial miss + OVLP false negatives
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = CODE_ROOT.parent.parent
PAPER_MODELS = (
    "shallowconvnet_gru",
    "shallowconvnet",
    "eegnet_gru",
    "deepconvnet",
    "stft_small_cnn",
    "psd_cnn",
    "psd_mlp",
)


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num.div(den.where(den > 0, pd.NA)).fillna(0.0)


def correct_split(frame: pd.DataFrame, split: str) -> None:
    prefix = f"{split}_"
    hit = pd.to_numeric(frame[prefix + "taes_hit"], errors="raise")
    old_miss = pd.to_numeric(frame[prefix + "taes_miss"], errors="raise")
    old_fa = pd.to_numeric(frame[prefix + "taes_false_alarm"], errors="raise")
    ref_events = pd.to_numeric(frame[prefix + "taes_ref_events"], errors="raise")
    total_hours = pd.to_numeric(frame[prefix + "total_eval_hours"], errors="raise")
    unmatched_ref = pd.to_numeric(frame[prefix + "ovlp_false_negative_events"], errors="raise")
    unmatched_hyp = pd.to_numeric(frame[prefix + "ovlp_false_positive_events"], errors="raise")

    corrected_miss = old_miss + unmatched_ref
    corrected_fa = old_fa + unmatched_hyp
    precision = _safe_div(hit, hit + corrected_fa)
    recall = _safe_div(hit, ref_events)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)

    frame[prefix + "taes_miss"] = corrected_miss
    frame[prefix + "taes_false_alarm"] = corrected_fa
    frame[prefix + "taes_precision"] = precision
    frame[prefix + "taes_recall"] = recall
    frame[prefix + "taes_f1"] = f1
    frame[prefix + "taes_false_alarms_per_hour"] = _safe_div(corrected_fa, total_hours)
    frame[prefix + "taes_false_alarms_per_24h"] = frame[prefix + "taes_false_alarms_per_hour"] * 24.0

    balance_error = (hit + corrected_miss - ref_events).abs().max()
    if float(balance_error) > 1e-8:
        raise AssertionError(f"{split}: hit+miss invariant failed: {balance_error}")


def summarize_paper_models(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame[(frame["analysis"] == "main") & frame["model_id"].isin(PAPER_MODELS)].copy()
    if len(selected) != 70:
        raise AssertionError(f"Expected 70 main paper-model runs, found {len(selected)}")

    metrics = (
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_ovlp_precision",
        "test_ovlp_recall",
        "test_ovlp_f1",
        "test_taes_precision",
        "test_taes_recall",
        "test_taes_f1",
        "test_taes_false_alarms_per_hour",
    )
    rows: list[dict[str, object]] = []
    for model_id in PAPER_MODELS:
        group = selected[selected["model_id"] == model_id]
        row: dict[str, object] = {
            "model_id": model_id,
            "display_name": group["display_name"].iloc[0],
            "n_seeds": int(len(group)),
            "trainable_params": int(pd.to_numeric(group["trainable_params"]).iloc[0]),
            "forward_mean_ms": float(pd.to_numeric(group["forward_mean_ms"]).mean()),
            "forward_std_ms": float(pd.to_numeric(group["forward_mean_ms"]).std(ddof=1)),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="raise")
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_std"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    default_input = PACKAGE_ROOT / "result/fig2" / "main_benchmark" / "audit" / "per_run_metrics_pre_taes_correction.csv"
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PACKAGE_ROOT / "result/fig2" / "main_benchmark" / "audit" / "taes_correction_reproduced",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input.resolve())
    original = frame.copy()
    for split in ("test", "full_recording"):
        correct_split(frame, split)
    frame = frame.copy()
    frame["taes_recalculation_status"] = "corrected_20260922"
    frame["taes_recalculation_method"] = "old_partial_plus_ovlp_unmatched_events"

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "per_run_metrics_taes_corrected.csv", index=False)
    summarize_paper_models(frame).to_csv(
        output_root / "seven_model_main_summary_taes_corrected.csv", index=False
    )

    audit_columns = ["analysis", "model_id", "display_name", "seed"]
    audit = original[audit_columns].copy()
    for split in ("test", "full_recording"):
        for metric in ("taes_miss", "taes_false_alarm", "taes_precision", "taes_recall", "taes_f1", "taes_false_alarms_per_hour"):
            key = f"{split}_{metric}"
            audit["old_" + key] = original[key]
            audit["corrected_" + key] = frame[key]
    audit.to_csv(output_root / "per_run_taes_old_vs_corrected.csv", index=False)

    print(f"Corrected rows: {len(frame)}")
    print(f"Paper main rows: {len(frame[(frame['analysis'] == 'main') & frame['model_id'].isin(PAPER_MODELS)])}")
    print(output_root)


if __name__ == "__main__":
    main()
