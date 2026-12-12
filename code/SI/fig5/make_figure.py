"""Redraw Supplementary Figure 5 from the reviewed plotting CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = ROOT / "data/SI/fig5"
DEFAULT_OUTPUT = ROOT / "result/SI/fig5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    windows = pd.read_csv(args.data_dir / "five_cycle_windows_80.csv")
    mean = pd.read_csv(args.data_dir / "five_cycle_mean_waveform.csv")
    columns = [column for column in windows if column.startswith("window_")]
    if len(columns) != 80:
        raise ValueError(f"Expected 80 waveform windows, found {len(columns)}")
    if not np.allclose(windows[columns].mean(axis=1), mean["mean_Ch7"], rtol=1e-8, atol=1e-8):
        raise ValueError("The mean waveform does not match the 80 released windows")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    ax.plot(windows["relative_time_s"], windows[columns], lw=0.35, alpha=0.12, color="#B7C5D6")
    ax.plot(mean["time_s"], mean["mean_Ch7"], color="#202D36", lw=1.2)
    ax.set(
        xlabel="Time within five-cycle window (s)",
        ylabel="Ch7 (recording units)",
    )
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "Fig5_five_cycle_windows.png"
    fig.savefig(target, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
