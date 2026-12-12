"""Redraw Supplementary Figure 6 from the reviewed 10-second ECG CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "data/SI/fig6/representative_10s.csv"
DEFAULT_OUTPUT = ROOT / "result/SI/fig6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    required = {
        "snippet_time_s",
        "ecg_ch8_minus_ch1_raw_uv",
        "ecg_filtered_3_40hz_uv",
        "qrs_fiducial",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7, 3.3), sharex=True)
    axes[0].plot(data["snippet_time_s"], data["ecg_ch8_minus_ch1_raw_uv"], lw=0.5, color="#74808A")
    axes[0].set_ylabel("Raw ECG (uV)")
    axes[1].plot(data["snippet_time_s"], data["ecg_filtered_3_40hz_uv"], lw=0.6, color="#C96F61")
    flags = data["qrs_fiducial"].astype(str).str.lower().isin(["true", "1"])
    axes[1].scatter(
        data.loc[flags, "snippet_time_s"],
        data.loc[flags, "ecg_filtered_3_40hz_uv"],
        s=9,
        color="#87A9D5",
        zorder=3,
    )
    axes[1].set(xlabel="Time in excerpt (s)", ylabel="Filtered ECG (uV)", xlim=(0, 10))
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "Fig6_raw_and_filtered_ECG.png"
    fig.savefig(target, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
