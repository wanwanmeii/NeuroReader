from __future__ import annotations

"""Rebuild the user's 2x2 c/d layout and export a 600-dpi TIFF."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image


CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root

PACKAGE_ROOT = find_reproduction_root(__file__)
sys.path.insert(0, str(CODE_DIR))
import plot_fig3 as source  # noqa: E402


OUT = PACKAGE_ROOT / "result/fig3" / "special_exports"
D_PANEL = PACKAGE_ROOT / "data/fig3" / "assets" / "d_v2_C_alpha0.3.png"
DPI = 600
FIGSIZE = (6.34, 6.00)  # extra vertical room for c legends and row spacing

BLUE_FILL, RED_FILL = source.BLUE_FILL, source.RED_FILL
BLUE_INK, RED_INK = source.BLUE_INK, source.RED_INK
MICE = source.MICE

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8,
    "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=8, width=.65, length=2.8, pad=2.5)
    for spine in ax.spines.values():
        spine.set_linewidth(.7)


def plot_c(ax: plt.Axes, data: pd.DataFrame, color_col: str,
           palette: dict[str, str], legend_labels: dict[str, str],
           title: str) -> None:
    centers = (data.groupby("kmeans_cluster")[["tsne1", "tsne2"]]
               .mean().loc[[0, 1]].to_numpy())
    c0, c1 = centers
    delta = c1 - c0
    midpoint = (c0 + c1) / 2
    ys = np.linspace(-48, 40, 240)
    xs = midpoint[0] - delta[1] / delta[0] * (ys - midpoint[1])
    ax.plot(xs, ys, color="#5B5D62", lw=.95, ls=(0, (4, 2.5)), zorder=1)
    for label, color in palette.items():
        for cluster, marker in ((0, "o"), (1, "^")):
            rows = data[(data[color_col] == label) &
                        (data.kmeans_cluster == cluster)]
            ax.scatter(rows.tsne1, rows.tsne2,
                       s=7.5 if cluster == 0 else 18, marker=marker,
                       color=color, edgecolors="none", alpha=.68, zorder=2)
    ax.scatter(centers[:, 0], centers[:, 1], marker="*", s=50,
               color="#E8C66A", edgecolor="white", linewidth=.45, zorder=4)
    ax.set_xlim(-49, 61)
    ax.set_ylim(-48, 40)
    ax.set_xticks([-40, -20, 0, 20, 40, 60])
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20, 30])
    ax.set_xlabel("t-SNE 1", fontsize=9, labelpad=2)
    ax.set_ylabel("t-SNE 2", fontsize=9, labelpad=2)
    ax.set_title(title, fontsize=9.5, pad=4)
    ax.set_box_aspect(.92)
    style_axis(ax)

    handles = [Line2D([], [], marker="o", ls="None", markerfacecolor=c,
                      markeredgecolor="none", markersize=4.5,
                      label=legend_labels[k]) for k, c in palette.items()]
    handles += [
        Line2D([], [], marker="o", ls="None", color="#4A4450",
               markersize=3.8, label="K-means 0"),
        Line2D([], [], marker="^", ls="None", color="#4A4450",
               markersize=4.5, label="K-means 1"),
        Line2D([], [], marker="*", ls="None", color="#E8C66A",
               markersize=5.2, label="Center"),
        Line2D([], [], color="#5B5D62", lw=.95,
               ls=(0, (4, 2.5)), label="Boundary"),
    ]
    by_label = {handle.get_label(): handle for handle in handles}
    if color_col == "condition":
        legend_order = ["Baseline", "Center", "Seizure", "Boundary",
                        "K-means 0", "K-means 1"]
    else:
        legend_order = ["Mouse 1", "K-means 0", "Mouse 2", "K-means 1",
                        "Mouse 3", "Center", "Mouse 4", "Boundary"]
    handles = [by_label[label] for label in legend_order]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.20),
              ncol=4, fontsize=8, columnspacing=.48, labelspacing=.18,
              handlelength=.72, handletextpad=.22, borderpad=.25, frameon=True,
              facecolor="white", edgecolor="#D8D8D8", framealpha=.92)


def paired_boxes(ax: plt.Axes, categories: list[str], values: dict,
                 ylabel: str, ylim: tuple[float, float],
                 legend_location: str) -> None:
    rng = np.random.default_rng(20260715)
    offsets = {"baseline": -.16, "seizure": .16}
    for i, category in enumerate(categories):
        group = values[category]
        for j in range(len(MICE)):
            a, b = group["baseline"][j], group["seizure"][j]
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([i-.16, i+.16], [a, b], ls="--", lw=.48,
                        color="#C9C5CF", zorder=0)
        for condition, fill, ink in (("baseline", BLUE_FILL, BLUE_INK),
                                     ("seizure", RED_FILL, RED_INK)):
            v = np.asarray(group[condition], dtype=float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            x = i + offsets[condition]
            ax.boxplot([v], positions=[x], widths=.25, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor=fill, edgecolor=ink,
                                     linewidth=.65, alpha=.68),
                       medianprops=dict(color=ink, linewidth=1.05),
                       whiskerprops=dict(color=ink, linewidth=.6),
                       capprops=dict(color=ink, linewidth=.6))
            ax.scatter(x+rng.uniform(-.045, .045, len(v)), v, s=10,
                       color=ink, edgecolor="white", linewidth=.3, zorder=3)
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=9, labelpad=3)
    style_axis(ax)
    ax.legend(handles=[
        Patch(facecolor=BLUE_FILL, edgecolor=BLUE_INK, label="Baseline"),
        Patch(facecolor=RED_FILL, edgecolor=RED_INK, label="Seizure")],
        loc=legend_location, ncol=2, fontsize=8, frameon=False,
        handlelength=1.0, columnspacing=.55, handletextpad=.3,
        borderaxespad=.18, labelspacing=.15)


def plot_d(fig: plt.Figure, ax_power: plt.Axes, ax_spike: plt.Axes) -> None:
    power = pd.read_csv(source.DATA / "paired_global_power_differences.csv")
    bands = ["delta", "theta", "beta", "low_gamma", "high_gamma"]
    names = ["δ", "θ", "β", "Low γ", "High γ"]
    pvalues = {}
    for band, label in zip(bands, names):
        rows = power[power.band == band].set_index("mouse").reindex(MICE)
        pvalues[label] = {key: rows[key].to_numpy(float) * 10
                          for key in ("baseline", "seizure")}
    paired_boxes(ax_power, names, pvalues, "Whole-brain power (dB)",
                 (11, 36), "upper right")
    ax_power.set_yticks([15, 20, 25, 30, 35])

    events = pd.read_csv(source.DATA / "event_spike_rates_four_mice.csv")
    rates = events.groupby(["mouse", "condition", "region"],
                           as_index=False).spikes_per_minute.median()
    svalues = {}
    for region, label in zip(source.REGIONS, source.DISPLAY_REGIONS):
        svalues[label] = {}
        for condition in ("baseline", "seizure"):
            rows = rates[(rates.region == region) &
                         (rates.condition == condition)].set_index("mouse")
            svalues[label][condition] = rows.spikes_per_minute.reindex(MICE).to_numpy(float)
    paired_boxes(ax_spike, source.DISPLAY_REGIONS, svalues,
                 "Spike rate (events/min)", (0, 75), "upper center")
    ax_spike.set_yticks(np.arange(0, 71, 10))


def main() -> None:
    global OUT, D_PANEL
    parser = argparse.ArgumentParser(description="Export the approved c/d reference layout and d-panel TIFF.")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Directory for the TIFF panel and c/d layout preview/TIFF.")
    parser.add_argument("--d-panel", type=Path, default=D_PANEL,
                        help="Source PNG for the d-panel lossless TIFF export.")
    args = parser.parse_args()
    OUT, D_PANEL = args.output_dir.resolve(), args.d_panel.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if not D_PANEL.is_file():
        raise FileNotFoundError(f"d-panel source not found: {D_PANEL}")

    # Task 1: lossless-format conversion; preserve source pixels and its dpi tag.
    d_png = D_PANEL
    d_tiff = OUT / "d_v2_C_alpha0.3.tiff"
    with Image.open(d_png) as im:
        im.convert("RGB").save(d_tiff, format="TIFF", compression="raw",
                                 dpi=im.info.get("dpi", (300, 300)))

    # Task 2: recreate the requested 2x2 panel order from the packaged data.
    data = pd.read_csv(source.DATA / "embedding_kmeans.csv")
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    left, width, gap = .085, .407, .066
    right_x = left + width + gap
    c_bottom, c_height = .550, .375
    d_bottom, d_height = .067, .247
    axes = [
        fig.add_axes([left, c_bottom, width, c_height]),
        fig.add_axes([right_x, c_bottom, width, c_height]),
        fig.add_axes([left, d_bottom, width, d_height]),
        fig.add_axes([right_x, d_bottom, width, d_height]),
    ]
    fig.text(.042, .945, "c", ha="center", va="center",
             fontsize=18, fontweight="bold")
    fig.text(.042, .333, "d", ha="center", va="center",
             fontsize=18, fontweight="bold")
    state_labels = {"baseline": "Baseline", "seizure": "Seizure"}
    identity_labels = dict(zip(MICE, ["Mouse 1", "Mouse 2", "Mouse 3", "Mouse 4"]))
    plot_c(axes[0], data, "condition", source.STATE_COLORS,
           state_labels, "PSD-PCA t-SNE: recording state")
    plot_c(axes[1], data, "mouse", source.MOUSE_COLORS,
           identity_labels, "PSD-PCA t-SNE: animal identity")
    plot_d(fig, axes[2], axes[3])

    preview = OUT / "cd_reference_layout.png"
    tiff = OUT / "cd_reference_layout.tiff"
    fig.savefig(preview, dpi=DPI, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)
    with Image.open(preview) as im:
        im.convert("RGB").save(tiff, format="TIFF", compression="raw",
                                dpi=(DPI, DPI))

    print(f"Wrote {d_tiff}")
    print(f"Wrote {tiff}")
    print(f"PNG preview: {preview}")


if __name__ == "__main__":
    main()
