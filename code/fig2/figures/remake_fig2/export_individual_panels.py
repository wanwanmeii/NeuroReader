"""Export Fig. 2 source components and independently sized, publication plots."""

from __future__ import annotations

import shutil
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fig2 as source  # noqa: E402

OUT = source.OUT
SOURCE = source.PLOT_INPUTS / "assets" / "pptx_0929"


plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


def save_panel(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")


def remove_all_but_numeric_ticks(fig: plt.Figure) -> None:
    numeric = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
    for ax in fig.axes:
        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_text("")
        for artist in list(ax.texts):
            artist.remove()
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_majorticklocs()
            labels = axis.get_ticklabels()
            current = [label.get_text().strip().replace("−", "-") for label in labels]
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(FixedFormatter(
                [text if numeric.fullmatch(text) else "" for text in current]
            ))
            axis.offsetText.set_text("")
    for legend in list(fig.legends):
        for text in legend.get_texts():
            text.set_text("")
    for artist in list(fig.texts):
        artist.remove()


def save_pair(fig: plt.Figure, stem: str) -> None:
    save_panel(fig, stem)
    remove_all_but_numeric_ticks(fig)
    save_panel(fig, f"{stem}_no_text")
    plt.close(fig)


def copy_source_assets() -> None:
    # These are original diagram/screenshot assets, not rasterized redraws.
    assets = {
        "Fig2_a1_device_and_application_branches.png": SOURCE / "image7.png",
        "Fig2_a2_buffer_preprocessing_and_model_stages.png": SOURCE / "image5_channel_labels.png",
        "Fig2_b_gui_screenshot.png": source.GUI_SCREENSHOT,
    }
    for name, path in assets.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        shutil.copy2(path, OUT / name)


def export_bubble(rows, forward) -> None:
    fig, ax = plt.subplots(figsize=(4.00, 2.85), constrained_layout=False)
    fig.subplots_adjust(left=.16, right=.98, bottom=.17, top=.97)
    source.draw_bubble(ax, rows, forward)
    # Keep relative sizes; reduce diameter to 80% of the previous 2.25x-area export.
    for collection in ax.collections:
        if hasattr(collection, "get_sizes") and collection.get_sizes().size:
            collection.set_sizes(collection.get_sizes() * 2.25 * 0.8**2)
    for artist in list(ax.texts):
        if artist.get_text() == "c":
            artist.remove()
    model_labels = {
        "ShallowConvNet + GRU", "EEGNet + GRU", "ShallowConvNet",
        "STFT + small CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP",
    }
    for artist in ax.texts:
        if artist.get_text() in model_labels:
            artist.set_fontsize(8.0)
        elif artist.get_text().lower().endswith("k"):
            artist.set_fontsize(8.0)
    label_positions = {
        "ShallowConvNet + GRU": (1.08, .935, "right"),
        "EEGNet + GRU": (1.48, .935, "left"),
        "ShallowConvNet": (.72, .70, "center"),
        "STFT + small CNN": (1.75, .775, "center"),
        "DeepConvNet": (.48, .865, "right"),
        "PSD + CNN": (2.02, .68, "center"),
        "PSD + MLP": (2.31, .615, "center"),
    }
    for artist in ax.texts:
        if artist.get_text() in label_positions:
            x, y, ha = label_positions[artist.get_text()]
            artist.set_position((x, y))
            artist.set_ha(ha)
    ax.set_xlabel("Forward latency on RTX 4090-1 (ms)", fontsize=10.0, labelpad=4)
    ax.set_ylabel("OVLP event F1", fontsize=10.0, labelpad=4)
    ax.tick_params(labelsize=8.0, pad=3)
    save_pair(fig, "Fig2_c1_model_latency_vs_ovlp")


def export_metric_bars(rows) -> None:
    fig, ax = plt.subplots(figsize=(3.50, 2.45), constrained_layout=False)
    fig.subplots_adjust(left=.15, right=.99, bottom=.24, top=.97)
    source.draw_bars(ax, rows)
    ax.set_ylabel("F1 score", fontsize=10.0, labelpad=4)
    ax.tick_params(axis="x", labelsize=8.0, pad=3)
    ax.tick_params(axis="y", labelsize=8.0, pad=3)
    leg = ax.get_legend()
    if leg:
        leg.remove()
    save_pair(fig, "Fig2_c2_window_and_event_f1")

    fig, ax = plt.subplots(figsize=(3.50, .38), constrained_layout=False)
    ax.axis("off")
    handles = [Patch(fc=color, ec="#68747D", label=label)
               for _, label, color in source.METRICS]
    labels = [label for _, label, _ in source.METRICS]
    ax.legend(handles, labels, frameon=False, ncol=3, loc="center",
              columnspacing=1.0, handlelength=1.0, fontsize=8.0)
    save_pair(fig, "Fig2_c2_shared_legend")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copy_source_assets()
    rows, forward, _gui = source.read_sources()
    export_bubble(rows, forward)
    export_metric_bars(rows)
    print(f"Exported individual Fig. 2 panels to {OUT}")


if __name__ == "__main__":
    main()
