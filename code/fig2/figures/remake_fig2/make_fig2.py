"""Rebuild Fig. 2 from the frozen reproduction tables and PPTX screenshot asset."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


HERE = Path(__file__).resolve().parent
REPRO = next(
    (parent for parent in HERE.parents
     if (parent / "data/fig2/fig2_plot_inputs/main_model_metrics_per_seed.csv").is_file()),
    None,
)
if REPRO is None:
    raise RuntimeError("Could not locate the reproduction repository root from this script.")
RESULTS = REPRO / "result/fig2"
PLOT_INPUTS = REPRO / "data/fig2/fig2_plot_inputs"
MAIN_CSV = PLOT_INPUTS / "main_model_metrics_per_seed.csv"
FORWARD_CSV = PLOT_INPUTS / "seven_model_latency.csv"
GUI_LATENCY_CSV = PLOT_INPUTS / "deployed_latency.csv"
GUI_SCREENSHOT = PLOT_INPUTS / "assets" / "gui_recap_20261002.png"
OUT = RESULTS / "figures" / "remake_individual_panels"

MODELS = [
    "ShallowConvNet + GRU",
    "EEGNet + GRU",
    "ShallowConvNet",
    "STFT + small CNN",
    "DeepConvNet",
    "PSD + CNN",
    "PSD + MLP",
]
COLORS = ["#D95F82", "#8B75B5", "#6C9FD2", "#E59C5A", "#72AEC5", "#70B17C", "#B486C5"]
SHORT = ["ShallowConvNet + GRU", "EEGNet + GRU", "ShallowConvNet", "STFT + CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP"]
METRICS = [("test_f1", "Window F1", "#92BDD8"), ("test_ovlp_f1", "OVLP event F1", "#E7A28E"), ("test_taes_f1", "TAES event F1", "#B5A4D4")]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


def read_sources() -> tuple[dict[str, pd.DataFrame], dict[str, float], dict[str, float]]:
    data = pd.read_csv(MAIN_CSV)
    data = data.loc[(data["analysis"] == "main") & data["display_name"].isin(MODELS)]
    rows = {name: data.loc[data["display_name"] == name].copy() for name in MODELS}
    for name, frame in rows.items():
        if len(frame) != 10:
            raise ValueError(f"Expected 10 main-analysis seeds for {name}; found {len(frame)}")

    records=[]
    for name, frame in rows.items():
        for metric, _, _ in METRICS:
            records.append(dict(model=name,metric=metric,n=len(frame),mean=frame[metric].mean(),sample_sd=frame[metric].std(ddof=1),trainable_params=int(frame.trainable_params.iloc[0])))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/'model_plot_summary.csv',index=False)
    forward_rows = pd.read_csv(FORWARD_CSV).set_index("display_name")
    gui = pd.read_csv(GUI_LATENCY_CSV).iloc[0].to_dict()
    return rows, forward_rows.loc[MODELS].to_dict(orient="index"), gui


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.4, pad=2)


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str,
        color: str, edge: str = "#74808A", fs: float = 6.6, body_fs: float = 5.6,
        title_y: float = .68, body_y: float = .30) -> None:
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                           facecolor=color, edgecolor=edge, linewidth=0.75)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=fs,
            fontweight="bold", linespacing=1.1)
    if body:
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center", fontsize=body_fs,
                color="#303840", linespacing=1.18)


def arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float,
          color: str = "#46515B", lw: float = 0.85) -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "lw": lw, "color": color,
                            "mutation_scale": 7, "shrinkA": 1, "shrinkB": 5})


def draw_pipeline(ax: plt.Axes, gui: dict[str, float], forward_ms: float, forward_sd: float) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.98, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    # Acquisition feeds three independent application branches.
    box(ax, .025, .70, .16, .22, "Wireless headstage",
        "6 iEEG + 2 EMG channels\n1,000 Hz · BLE packets", "#E2EDF6", fs=7.0, body_fs=6.0)
    box(ax, .22, .70, .18, .22, "BLE receiver",
        "Packet integrity check\nUnpack + align timestamps", "#E2EDF6", fs=7.0, body_fs=6.0)
    box(ax, .435, .73, .15, .16, "Decoded stream",
        "EEG · EMG · IMU\n+ timestamps", "#EEF2F5", fs=6.8, body_fs=5.8)
    arrow(ax, .185, .81, .22, .81)
    arrow(ax, .40, .81, .435, .81)
    ax.plot([.585, .625], [.81, .81], color="#46515B", lw=.8)
    ax.plot([.625, .625], [.875, .665], color="#46515B", lw=.8)
    arrow(ax, .625, .875, .665, .875)
    arrow(ax, .625, .665, .665, .665)

    box(ax, .665, .735, .305, .15, "Real-time visualization",
        "10-s iEEG waveforms · EEG spectrogram\nEMG RMS · IMU · seizure score", "#FCE9E4", edge="#CF8A78", body_fs=5.8)
    box(ax, .665, .515, .305, .15, "Continuous recording",
        "Asynchronous HDF5 storage of raw EEG / EMG / IMU\nand timestamps", "#E9F2E5", edge="#7EA378", body_fs=5.8)
    ax.text(.665, .685, "Independent display branch", fontsize=5.6, color="#8A5549")
    ax.text(.665, .465, "Independent storage branch", fontsize=5.6, color="#55764F")

    # Inference path and the final model stages.
    ax.add_patch(FancyBboxPatch((.018, .115), .964, .29, boxstyle="round,pad=0.008,rounding_size=0.012",
                                facecolor="#FBFAFD", edgecolor="#8C6BB1", linewidth=.8))
    ax.text(.03, .385, "REAL-TIME SEIZURE DETECTION", fontsize=6.5, fontweight="bold", color="#67438B")
    xs = [(.035, .105), (.155, .12), (.29, .135), (.44, .13), (.585, .205), (.80, .16)]
    items = [
        ("Queue + buffer", "30-s rolling\ncontext", "#EFE8F6"),
        ("Time alignment", "Timestamp\nregularization\n+ interpolation", "#EFE8F6"),
        ("Filtering", "0.1-Hz high-pass\n50-Hz notch\nresample to 256 Hz", "#EFE8F6"),
        ("Windowing", "27 × 4-s windows\n1-s step · 6 iEEG\nrobust normalization", "#F8F0D9"),
        ("ShallowConvNet tokenizer", "Temporal: 40 filters, kernel 1 × 75\nSpatial: 40 filters, kernel 6 × 1\nBatchNorm → square → avg pool 75 / 15\nlog → dropout → flatten 2,360 → 16-D", "#DDF1ED"),
        ("GRU → classifier", "1 layer · hidden size 16\n27 × 16 sequence\nfinal seizure probability", "#E2EAF5"),
    ]
    y, h = .18, .175
    for (x, w), (title, body, color) in zip(xs, items, strict=True):
        box(ax, x, y, w, h, title, body, color,
            edge="#8C6BB1" if color == "#EFE8F6" else "#83909B",
            fs=6.1 if w < .15 else 6.4,
            body_fs=4.8 if w < .15 else 4.6,
            title_y=.82 if title == "ShallowConvNet tokenizer" else .68,
            body_y=.29 if title == "ShallowConvNet tokenizer" else .30)
    for i in range(len(xs) - 1):
        x, w = xs[i]
        nx, _ = xs[i + 1]
        arrow(ax, x + w, y + h / 2, nx, y + h / 2)
    # The third consumer receives the same decoded samples as the two upper branches.
    ax.plot([.585, .61, .61, .09], [.81, .81, .435, .435], color="#67438B", lw=.85)
    arrow(ax, .09, .435, .09, .355, color="#67438B")

    ax.text(.5, .045,
            f"Model forward: {forward_ms:.3f} ± {forward_sd:.3f} ms (10 checkpoints)     "
            f"GUI replay end-to-end: {gui['mean_end_to_end_ms']:.1f} ± {gui['between_run_sd_ms']:.1f} ms (3 runs) · "
            f"P95 {gui['pooled_p95_ms']:.1f} ms · max {gui['pooled_max_ms']:.1f} ms · "
            f"{int(gui['n_pooled_points']):,} updates",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#563D75")


def draw_gui(ax: plt.Axes) -> None:
    ax.axis("off")
    image = plt.imread(GUI_SCREENSHOT)
    ax.imshow(image, interpolation="lanczos", aspect="equal")
    ax.text(-.025, 1.02, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")


def draw_bubble(ax: plt.Axes, rows: dict[str, pd.DataFrame], forward: dict[str, dict[str, float]]) -> None:
    means = [rows[m]["test_ovlp_f1"].astype(float).mean() for m in MODELS]
    params = [int(rows[m]["trainable_params"].iloc[0]) for m in MODELS]
    latency = np.array([forward[m]["seed_mean_t_model_forward_ms_mean"] for m in MODELS], dtype=float)
    latency_sd = np.array([forward[m]["seed_mean_t_model_forward_ms_std"] for m in MODELS], dtype=float)
    sizes = 140 + 380 * np.sqrt(np.asarray(params) / max(params))
    for i, model in enumerate(MODELS):
        ax.scatter(latency[i], means[i], s=sizes[i], color=COLORS[i], alpha=.78,
                   edgecolor="white", linewidth=.6, zorder=3)
        ax.errorbar(latency[i], means[i], xerr=latency_sd[i], fmt="none", ecolor=COLORS[i],
                    lw=.65, capsize=1.7, zorder=4)
        ax.text(latency[i], means[i], f"{params[i]/1000:.1f}k", fontsize=5.2,
                ha="center", va="center", color="#20252A", zorder=5)

    labels = ["ShallowConvNet + GRU", "EEGNet + GRU", "ShallowConvNet",
              "STFT + small CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP"]
    label_positions = [(1.22, .934), (2.40, .934), (.74, .695), (1.72, .782),
                       (.48, .865), (2.02, .675), (2.31, .615)]
    for i, (x_label, y_label) in enumerate(label_positions):
        ax.text(x_label, y_label, labels[i], fontsize=4.0, color=COLORS[i],
                ha="center", va="center", zorder=6, clip_on=False)
    ax.set_xlim(0, 2.75)
    ax.set_ylim(.57, .94)
    ax.set_xlabel("Model forward latency on RTX 4090-1 (ms)")
    ax.set_ylabel("OVLP event F1")
    ax.grid(color="#D9DEE2", lw=.45, alpha=.7)
    ax.set_axisbelow(True)
    ax.text(-.15, 1.03, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    style_axis(ax)


def draw_bars(ax: plt.Axes, rows: dict[str, pd.DataFrame]) -> None:
    x = np.arange(len(MODELS))
    width = .23
    for j, (column, label, color) in enumerate(METRICS):
        means = np.array([rows[m][column].astype(float).mean() for m in MODELS])
        sds = np.array([rows[m][column].astype(float).std(ddof=1) for m in MODELS])
        ax.bar(x + (j - 1) * width, means, width, yerr=sds, capsize=1.7,
               color=color, edgecolor="#68747D", linewidth=.38,
               error_kw={"elinewidth": .55, "capthick": .55}, label=label, zorder=3)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-.48, len(MODELS) - .52)
    ax.set_ylabel("F1 score")
    ax.set_xticks(x, ["SCN\n+ GRU", "EEGNet\n+ GRU", "Shallow\nConvNet", "STFT\n+ CNN", "Deep\nConvNet", "PSD\n+ CNN", "PSD\n+ MLP"])
    ax.tick_params(axis="x", labelsize=5.35, pad=2)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.grid(axis="y", color="#D9DEE2", lw=.45, alpha=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.035),
              columnspacing=.8, handlelength=.9, fontsize=5.5)
    style_axis(ax)


def main() -> None:
    missing = [p for p in (MAIN_CSV, FORWARD_CSV, GUI_LATENCY_CSV, GUI_SCREENSHOT) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required Fig. 2 source(s): " + ", ".join(map(str, missing)))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, forward, gui = read_sources()
    fig = plt.figure(figsize=(7.1, 6.35), constrained_layout=False)
    grid = fig.add_gridspec(2, 1, height_ratios=(1.0, 1.02), left=.055, right=.985,
                            top=.985, bottom=.105, hspace=.13)
    ax_pipeline = fig.add_subplot(grid[0])
    draw_pipeline(ax_pipeline, gui, forward["ShallowConvNet + GRU"]["seed_mean_t_model_forward_ms_mean"],
                  forward["ShallowConvNet + GRU"]["seed_mean_t_model_forward_ms_std"])
    lower = grid[1].subgridspec(1, 2, width_ratios=(1.38, 1.0), wspace=.13)
    ax_gui = fig.add_subplot(lower[0])
    draw_gui(ax_gui)
    charts = lower[1].subgridspec(2, 1, height_ratios=(1.0, 1.03), hspace=.46)
    ax_bubble = fig.add_subplot(charts[0])
    ax_bars = fig.add_subplot(charts[1])
    draw_bubble(ax_bubble, rows, forward)
    draw_bars(ax_bars, rows)

    fig.savefig(OUT / "Fig2_remake.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Fig2_remake.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Fig2_remake.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved 600-dpi PNG and vector PDF/SVG to {OUT}")


if __name__ == "__main__":
    main()
