"""Recompute and draw Fig. 1f–h from the registered signal NPZs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import compare_wireless_vs_edf_all_records as module
from analyze_segments import OUTPUT_DIR as SEGMENT_OUTPUT, main as analyze_signals


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--tables-dir", type=Path, help="Draw from existing tables for comparison.")
    inputs.add_argument("--from-signals", action="store_true", help="Use the registered NPZs (default).")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--png-only", action="store_true")
    args = parser.parse_args()

    tables = args.tables_dir
    if tables is None:
        analyze_signals([])
        tables = SEGMENT_OUTPUT
    output = args.output_dir or ROOT / "result/fig1" / (
        "table_preview" if args.tables_dir else "replotted"
    )
    output.mkdir(parents=True, exist_ok=True)
    formats = ("png",) if args.png_only else ("png", "pdf", "svg")
    recordings = pd.read_csv(tables / "recording_level_metrics.csv")
    psd = pd.read_csv(tables / "psd_per_recording.csv", low_memory=False)

    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    module.plot_relative_band_power_panel_f(ax, recordings, panel_label="f")
    for ext in formats:
        fig.savefig(output / f"panel_f.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    module.plot_recording_psd(
        psd, "eeg", output / "panel_h", png_only=args.png_only, panel_letter="h"
    )

    systems = ["wireless", "commercial"]
    eeg = recordings[recordings.signal_type == "eeg"]
    groups = [eeg.loc[eeg.system == system, "quiet_rms_uv"].dropna().to_numpy() for system in systems]
    fig, ax = plt.subplots(figsize=(2.2, 2.8))
    module.draw_compact_raincloud(ax, groups, systems, "Quiet-window RMS (µV)")
    ax.set_xticklabels(["Wireless", "Commercial wired"], rotation=40, ha="right")
    ax.text(-0.23, 1.04, "g", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
    for ext in formats:
        fig.savefig(output / f"panel_g_reconstructed.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(eeg.groupby("system").quiet_rms_uv.agg(["count", "median"]).to_string())
    print(f"Written to {output}")


if __name__ == "__main__":
    main()
