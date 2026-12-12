"""Export the two Fig. 2 model-comparison charts as one portrait panel."""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_fig2 as source  # noqa: E402
from export_individual_panels import remove_all_but_numeric_ticks  # noqa: E402

OUT = source.OUT


plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


MODEL_LABELS = set(source.MODELS)


def make_figure(rows, forward) -> plt.Figure:
    fig = plt.figure(figsize=(4.25, 5.45), constrained_layout=False)
    # Explicit figure coordinates keep the bubble xlabel, shared legend, and
    # bar panel from colliding as Matplotlib places labels outside each axes.
    ax_bubble = fig.add_axes([0.205, 0.625, 0.78, 0.32])
    ax_legend = fig.add_axes([0.205, 0.515, 0.78, 0.045])
    ax_bars = fig.add_axes([0.205, 0.115, 0.78, 0.34])

    source.draw_bubble(ax_bubble, rows, forward)
    # Keep relative sizes; reduce diameter to 80% of the previous 2.25x-area export.
    for collection in ax_bubble.collections:
        if hasattr(collection, "get_sizes") and collection.get_sizes().size:
            collection.set_sizes(collection.get_sizes() * 2.25 * 0.8**2)
    for artist in list(ax_bubble.texts):
        label = artist.get_text()
        if label == "c" or label in MODEL_LABELS:
            artist.remove()
        elif label.lower().endswith("k"):
            artist.set_fontsize(8.0)
    ax_bubble.set_xlabel("Model forward latency (ms)", fontsize=9.5, labelpad=3)
    ax_bubble.set_ylabel("OVLP event F1", fontsize=9.5, labelpad=4)
    ax_bubble.tick_params(axis="both", labelsize=8.0, pad=2.5)
    ax_bubble.set_ylim(0.57, 0.94)
    ax_bubble.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])

    source.draw_bars(ax_bars, rows)
    old_legend = ax_bars.get_legend()
    if old_legend:
        old_legend.remove()
    ax_bars.set_ylabel("F1 score", fontsize=9.5, labelpad=4)
    ax_bars.set_xticklabels([
        "SCN\n+ GRU", "EEGNet\n+ GRU", "Shallow\nConvNet", "STFT\n+ CNN",
        "Deep\nConvNet", "PSD\n+ CNN", "PSD\n+ MLP",
    ])
    ax_bars.tick_params(axis="x", labelsize=8.0, pad=3)
    ax_bars.tick_params(axis="y", labelsize=8.0, pad=2.5)

    ax_legend.set_axis_off()
    handles = [Patch(facecolor=color, edgecolor="#68747D", label=label)
               for _, label, color in source.METRICS]
    ax_legend.legend(
        handles=handles,
        labels=[label for _, label, _ in source.METRICS],
        frameon=False,
        ncol=3,
        loc="center",
        columnspacing=0.9,
        handlelength=0.9,
        handleheight=0.75,
        handletextpad=0.4,
        borderaxespad=0,
        fontsize=8.0,
    )
    fig.text(0.018, 0.989, "C", ha="left", va="top", fontsize=12, fontweight="bold")
    return fig


def save_pair(fig: plt.Figure, stem: str, png_only: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    if png_only:
        plt.close(fig)
        return
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    remove_all_but_numeric_ticks(fig)
    fig.savefig(OUT / f"{stem}_no_text.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}_no_text.svg", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png-only", action="store_true", help="Write only the labeled manuscript panel.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, forward, _gui = source.read_sources()
    fig = make_figure(rows, forward)
    save_pair(fig, "Fig2_c_model_comparison_vertical", png_only=args.png_only)
    print(f"Saved model-comparison panel exports under {OUT}")


if __name__ == "__main__":
    main()
