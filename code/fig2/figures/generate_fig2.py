"""Regenerate the Fig. 2 panel assets from the frozen metric and latency tables.

This script produces the individual panel files under `result/fig2/figures/`; it
does not assemble the submitted figure, which was laid out by hand. Latency
numbers are properties of one specific host (RTX 4090, host-side inference), so
they are reported here as measured on that machine and must be re-measured on any
other setup rather than treated as a device guarantee.

The figure reads the frozen metric and latency summaries.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle


FIGURE_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = FIGURE_ROOT.parents[2]
RESULT_ROOT = PACKAGE_ROOT / "result/fig2"
OUT = RESULT_ROOT / "figures"
PLOT_INPUTS = PACKAGE_ROOT / "data/fig2/fig2_plot_inputs"
MAIN_RESULTS = PLOT_INPUTS / "main_model_metrics_per_seed.csv"
LATENCY_ROOT = RESULT_ROOT / "assets" / "latency_validation"
LATENCY_SUMMARY = PLOT_INPUTS / "seven_model_latency.csv"
DEPLOYED_LATENCY = PLOT_INPUTS / "deployed_latency.csv"
DEPLOYED_RUN_SUMMARY = PLOT_INPUTS / "deployed_latency_by_run.csv"
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def save_all(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_latest_forward_latency(models):
    """Load the formal RTX 4090-1 sparse-forward mean and across-seed SD."""
    with LATENCY_SUMMARY.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = {row["display_name"]: row for row in csv.DictReader(handle)}
    missing = [model for model in models if model not in rows]
    if missing:
        raise KeyError(f"Missing models in {LATENCY_SUMMARY}: {missing}")
    means = np.array([
        float(rows[model]["seed_mean_t_model_forward_ms_mean"]) for model in models
    ])
    sds = np.array([
        float(rows[model]["seed_mean_t_model_forward_ms_std"]) for model in models
    ])
    return means, sds


def load_main_result_rows(models):
    grouped = {model: [] for model in models}
    with MAIN_RESULTS.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["analysis"] == "main" and row["display_name"] in grouped:
                grouped[row["display_name"]].append(row)
    for model, rows in grouped.items():
        if len(rows) != 10:
            raise ValueError(f"Expected 10 main-analysis seeds for {model!r}, found {len(rows)} in {MAIN_RESULTS}")
    return grouped


def load_corrected_main_f1(models):
    """Recompute main-analysis mean and sample SD from the corrected per-seed table."""
    metric_columns = ("test_f1", "test_ovlp_f1", "test_taes_f1")
    grouped = load_main_result_rows(models)

    means = np.empty((len(metric_columns), len(models)), dtype=float)
    sds = np.empty_like(means)
    for model_index, model in enumerate(models):
        rows = grouped[model]
        for metric_index, column in enumerate(metric_columns):
            values = np.asarray([float(row[column]) for row in rows], dtype=float)
            means[metric_index, model_index] = values.mean()
            sds[metric_index, model_index] = values.std(ddof=1)
    return means, sds


def fig2a():
    models = [
        "ShallowConvNet + GRU", "EEGNet + GRU", "ShallowConvNet",
        "STFT + small CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP",
    ]
    families = [
        "Temporal-context model", "Temporal-context baseline", "Single-window raw EEG",
        "Time–frequency baseline", "Single-window raw EEG", "Spectral baseline", "Spectral baseline",
    ]
    metric_means, metric_sds = load_corrected_main_f1(models)
    f1 = metric_means.T
    f1_sd = metric_sds.T
    latency, latency_sd = load_latest_forward_latency(models)
    result_rows = load_main_result_rows(models)
    params = [f"{int(result_rows[model][0]['trainable_params']):,}" for model in models]
    row_colors = ["#007C83", "#8C6BB1", "#4C78A8", "#E6953B", "#6F8799", "#59A14F", "#B07AA1"]
    markers = ["o", "s", "D"]
    offsets = [0.18, 0, -0.18]

    fig = plt.figure(figsize=(12.6, 6.9), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 3.8, 3.35], left=.045, right=.98,
                          top=.86, bottom=.16, wspace=.12)
    ax_names, ax_perf, ax_lat = [fig.add_subplot(gs[0, i]) for i in range(3)]
    y = np.arange(len(models))[::-1]
    for ax in (ax_names, ax_perf, ax_lat):
        ax.axhspan(y[0] - .43, y[0] + .43, color="#E2F3F1", zorder=0)

    ax_names.set_xlim(0, 1); ax_names.set_ylim(-.6, 6.6); ax_names.axis("off")
    ax_names.text(0, 6.82, "Model", fontsize=10, weight="bold", va="bottom")
    for i, (name, fam) in enumerate(zip(models, families)):
        yy = y[i]
        ax_names.text(0, yy + .12, name, fontsize=9, weight="bold" if i == 0 else "normal", va="center")
        ax_names.text(0, yy - .18, fam, fontsize=7, color="#666666", va="center")
    ax_names.text(.98, 6.25, "SELECTED MODEL", ha="right", va="center", fontsize=6.7,
                  color="#006A70", weight="bold",
                  bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#007C83", lw=.8))

    ax_perf.set_ylim(-.6, 6.6); ax_perf.set_xlim(.60, 1.006)
    ax_perf.set_title("Predictive performance", fontsize=10, weight="bold", pad=23)
    ax_perf.set_xlabel("F1 score", fontsize=9)
    ax_perf.set_yticks([]); ax_perf.set_xticks([.6, .7, .8, .9, 1.0])
    ax_perf.grid(axis="x", color="#D9D9D9", lw=.6)
    ax_perf.axvline(.9, color="#A9A9A9", ls="--", lw=.8)
    for i in range(len(models)):
        for j in range(3):
            ax_perf.errorbar(f1[i, j], y[i] + offsets[j], xerr=f1_sd[i, j], fmt=markers[j],
                             ms=5.3, mfc=row_colors[i], mec="#222222" if j == 1 else row_colors[i],
                             mew=.7, ecolor=row_colors[i], elinewidth=1, capsize=2.2, zorder=3)
    handles = [Line2D([0], [0], marker=m, lw=0, color="#333333", markerfacecolor="#777777",
                      markersize=5, label=l) for m, l in zip(markers, ["Window F1", "OVLP event F1", "TAES event F1"])]
    ax_perf.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.015), ncol=3,
                   frameon=False, fontsize=7, handletextpad=.35, columnspacing=.8)
    ax_perf.spines[["top", "right", "left"]].set_visible(False)

    max_latency = float(np.max(latency + latency_sd))
    latency_limit = max(1.0, np.ceil(max_latency * 1.30 / 0.5) * 0.5)
    ax_lat.set_ylim(-.6, 6.6); ax_lat.set_xlim(0, latency_limit); ax_lat.set_yticks([])
    ax_lat.set_xticks(np.linspace(0, latency_limit, 6)); ax_lat.grid(axis="x", color="#D9D9D9", lw=.6)
    ax_lat.set_title("Computational efficiency", fontsize=10, weight="bold", pad=23)
    ax_lat.set_xlabel("Model forward latency on RTX 4090 (ms)", fontsize=9)
    for i in range(len(models)):
        ax_lat.errorbar(latency[i], y[i], xerr=latency_sd[i], fmt="o", ms=5.5,
                        mfc=row_colors[i], mec=row_colors[i], ecolor=row_colors[i], capsize=2.2, zorder=3)
        ax_lat.text(.98, y[i], params[i], transform=ax_lat.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    ax_lat.text(.98, 6.82, "Trainable\nparameters", transform=ax_lat.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, weight="bold")
    ax_lat.spines[["top", "right", "left"]].set_visible(False)

    fig.text(.045, .955, "a", fontsize=16, weight="bold", va="top")
    fig.text(.077, .95, "Performance and computational efficiency of candidate seizure-detection models",
             fontsize=13, weight="bold", va="top")
    fig.text(.045, .06,
             "Values are mean ± SD across 10 runs. Forward latency was measured on an NVIDIA RTX 4090 after input "
             "preparation and excludes resampling, filtering, file I/O, and GUI rendering.",
             fontsize=7.2, color="#555555")
    save_all(fig, "Fig2a1_multimetric_performance")


def add_box(ax, xy, wh, title, body="", fc="#F5F5F5", ec="#555555", title_size=8, body_size=6.6):
    x, y = xy; w, h = wh
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                       fc=fc, ec=ec, lw=1.0)
    ax.add_patch(p)
    ax.text(x + w/2, y + h*.67, title, ha="center", va="center", fontsize=title_size, weight="bold")
    if body:
        ax.text(x + w/2, y + h*.31, body, ha="center", va="center", fontsize=body_size,
                color="#333333", linespacing=1.25)
    return p


def fig2c_bubble():
    """Bubble comparison with an annotated and a clean, PPT-editable version."""
    models = [
        "ShallowConvNet + GRU", "EEGNet + GRU", "ShallowConvNet",
        "STFT + small CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP",
    ]
    latency, latency_sd = load_latest_forward_latency(models)
    result_means, _ = load_corrected_main_f1(models)
    ovlp = result_means[1]
    params = np.array([53434, 227365, 19002, 57762, 136902, 4914, 2966])
    # Distinct pastel colors remain legible as opaque text on a white background.
    colors = ["#D95F82", "#8B75B5", "#6C9FD2", "#E59C5A",
              "#72AEC5", "#70B17C", "#B486C5"]
    # Circle area encodes parameter count; large bubbles emphasize model size.
    sizes = 420 + 2300 * np.sqrt(params / params.max())

    # Hand-tuned offsets keep every model label outside its bubble and avoid overlap.
    label_layout = [
        ((-11, 37), "right", "bottom"),   # ShallowConvNet + GRU
        ((-4, 43), "right", "bottom"),    # EEGNet + GRU
        ((9, -24), "left", "top"),        # ShallowConvNet
        ((17, -25), "left", "top"),       # STFT + small CNN
        ((-30, -30), "right", "top"),     # DeepConvNet
        ((7, 27), "left", "bottom"),      # PSD + CNN
        ((8, 22), "left", "bottom"),      # PSD + MLP
    ]

    def draw_bubble(annotate_models):
        fig, ax = plt.subplots(figsize=(6.4, 6.3))
        fig.subplots_adjust(left=.16, right=.95, top=.91, bottom=.18)
        ax.set_xlim(0, 2.72); ax.set_ylim(.60, .94)
        ax.set_xlabel("Model forward latency on RTX 4090 (ms)", fontsize=10)
        ax.set_ylabel("OVLP event F1", fontsize=10)
        ax.grid(True, which="major", color="#C8C8C8", lw=.75, alpha=.52)
        ax.set_axisbelow(True)

        for i in range(len(models)):
            ax.scatter(latency[i], ovlp[i], s=sizes[i], c=[colors[i]], edgecolors="white",
                       linewidths=.8, alpha=.76, zorder=3)
            ax.errorbar(latency[i], ovlp[i], xerr=latency_sd[i], fmt="none",
                        ecolor=colors[i], elinewidth=.8, capsize=2.0, zorder=4)
            ax.text(latency[i], ovlp[i], f"{params[i] / 1000:.2f}K",
                    ha="center", va="center", fontsize=8.0, color="#202020", zorder=5)

        if annotate_models:
            for i, (offset, ha, va) in enumerate(label_layout):
                annotation = ax.annotate(
                    models[i], xy=(latency[i], ovlp[i]), xytext=offset,
                    textcoords="offset points", ha=ha, va=va,
                    fontsize=7.8, weight="bold", color=colors[i], zorder=7,
                    arrowprops=dict(arrowstyle="-", color=colors[i], lw=.75,
                                    shrinkA=18, shrinkB=7),
                )
                annotation.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(.85)
        ax.tick_params(labelsize=8.8, direction="out")
        fig.text(.16, .965,
                 "Circle area encodes trainable parameters; x-error bars show SD across 10 checkpoints.",
                 fontsize=7.0, color="#555555", va="top")
        return fig

    save_all(draw_bubble(annotate_models=True), "Fig2a2_efficiency_bubble")
    save_all(draw_bubble(annotate_models=False), "Fig2a2_efficiency_bubble_clean")


def fig2c_multimetric_bars():
    """Grouped bars using the corrected main-analysis TAES implementation."""
    display_models = [
        "ShallowConvNet\n+ GRU", "EEGNet\n+ GRU", "ShallowConvNet",
        "STFT +\nsmall CNN", "DeepConvNet", "PSD + CNN", "PSD + MLP",
    ]
    source_models = [model.replace("\n", " ") for model in display_models]
    means, sds = load_corrected_main_f1(source_models)
    metric_names = ["Window F1", "OVLP event F1", "TAES event F1"]
    metric_colors = ["#A8CBE3", "#F3B6A4", "#C7B7E5"]
    edge_colors = ["#5B88A6", "#C97862", "#8170AA"]
    x = np.arange(len(display_models))
    width = .23

    fig, ax = plt.subplots(figsize=(7.35, 4.65), facecolor="white")
    fig.subplots_adjust(left=.105, right=.985, top=.84, bottom=.24)
    ax.set_facecolor("white")
    for i in range(3):
        offset = (i - 1) * width
        ax.bar(
            x + offset, means[i], width=width,
            yerr=sds[i], capsize=2.4,
            color=metric_colors[i], edgecolor=edge_colors[i], linewidth=.75,
            error_kw=dict(ecolor=edge_colors[i], elinewidth=.85, capthick=.85),
            label=metric_names[i], zorder=3,
        )
    ax.set_xlim(-.52, len(display_models)-.48); ax.set_ylim(0, 1.04)
    ax.set_ylabel("F1 score (mean ± SD)", fontsize=10)
    ax.set_xlabel("Candidate model", fontsize=10)
    ax.set_xticks(x, display_models)
    ax.tick_params(axis="x", labelsize=7.8, pad=7)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_yticks(np.arange(0, 1.01, .1))
    ax.grid(axis="y", color="#D7D7D7", lw=.65, alpha=.62)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(.8)
    ax.legend(loc="upper right", frameon=False, fontsize=8.0, ncol=3,
              handlelength=1.25, handletextpad=.45, columnspacing=.9)

    fig.text(.018, .965, "c", fontsize=17, weight="bold", va="top")
    fig.text(.105, .955, "Predictive performance across candidate seizure-detection models",
             fontsize=11.5, weight="bold", va="top")
    fig.text(.105, .06, "Bars show mean; error bars show sample SD across 10 independent training seeds.",
             fontsize=7.0, color="#555555")
    save_all(fig, "Fig2a1_multimetric_performance")


def arrow(ax, a, b, color="#404040", lw=1.1, dashed=False):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                linestyle="--" if dashed else "-", mutation_scale=10, shrinkA=2, shrinkB=2))


def fig2b():
    fig, ax = plt.subplots(figsize=(16, 8.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    C = {"acq":"#DDECF7", "display":"#FCE5CE", "store":"#DDEEDB", "prep":"#E9E1F3",
         "shallow":"#D4EFEC", "gru":"#DCE7F5", "out":"#FBE9B7"}
    ax.text(.012, .98, "b", fontsize=16, weight="bold", va="top")
    ax.text(.043, .977, "Wireless acquisition and real-time seizure-inference pipeline",
            fontsize=13, weight="bold", va="top")

    add_box(ax, (.02,.72), (.115,.16), "Wireless headstage", "8-channel BLE packets · 1,000 Hz\n6 EEG + 2 EMG electrodes", C["acq"])
    add_box(ax, (.16,.71), (.145,.18), "BLE receiver and\npacket parser", "Packet validation · unpacking\nTimestamp alignment", C["acq"])
    add_box(ax, (.33,.735), (.115,.13), "Decoded data frame", "EEG · EMG · IMU\n+ timestamps", C["acq"])
    add_box(ax, (.465,.735), (.10,.13), "Copy to\nthree queues", "Independent consumers", "#EDF2F6")
    arrow(ax,(.135,.80),(.16,.80)); arrow(ax,(.305,.80),(.33,.80)); arrow(ax,(.445,.80),(.465,.80))

    # Branch lanes
    ax.add_patch(Rectangle((.59,.685),.39,.225,fc="#FFF9F4",ec="#E4B57D",lw=.8))
    ax.add_patch(Rectangle((.59,.445),.39,.20,fc="#F7FBF6",ec="#91B98D",lw=.8))
    ax.text(.602,.895,"REAL-TIME DISPLAY",fontsize=7.5,weight="bold",color="#A45C19")
    ax.text(.602,.63,"ASYNCHRONOUS STORAGE",fontsize=7.5,weight="bold",color="#39733E")
    add_box(ax,(.61,.75),(.085,.10),"Display queue","",C["display"])
    add_box(ax,(.72,.75),(.09,.10),"Display DSP","",C["display"])
    add_box(ax,(.835,.72),(.125,.16),"10-s scrolling\nwaveforms","EEG spectrum · EMG RMS\nIMU · probability · state",C["display"])
    arrow(ax,(.565,.825),(.61,.80),"#A45C19"); arrow(ax,(.695,.80),(.72,.80)); arrow(ax,(.81,.80),(.835,.80))
    ax.text(.75,.705,"Decoupled GUI refresh",fontsize=6.8,color="#A45C19",style="italic")
    arrow(ax,(.78,.72),(.86,.74),"#A45C19",.8,True)
    add_box(ax,(.61,.495),(.09,.10),"Storage queue","",C["store"])
    add_box(ax,(.73,.49),(.105,.11),"Asynchronous\nfile writer","",C["store"])
    add_box(ax,(.865,.475),(.10,.14),"HDF5 files","Raw EEG/EMG/IMU\n+ timestamps",C["store"])
    ax.plot([.565,.58,.58,.61],[.79,.79,.545,.545],color="#39733E",lw=1.1)
    arrow(ax,(.595,.545),(.61,.545),"#39733E")
    arrow(ax,(.70,.545),(.73,.545)); arrow(ax,(.835,.545),(.865,.545))
    ax.text(.865,.45,"Full-rate raw data storage\nUnaffected by display downsampling",fontsize=6.7,color="#39733E",ha="center")

    # Inference lane
    ax.add_patch(Rectangle((.015,.105),.965,.305,fc="#FBFAFD",ec="#8C6BB1",lw=.9))
    ax.text(.028,.39,"REAL-TIME INFERENCE",fontsize=7.5,weight="bold",color="#67438B")
    add_box(ax,(.03,.225),(.075,.095),"Inference\nqueue","",C["prep"])
    add_box(ax,(.125,.21),(.09,.125),"30-s rolling\nring buffer","",C["prep"])
    add_box(ax,(.235,.20),(.105,.145),"Timestamp\nregularization","Interpolation to 1,000 Hz",C["prep"])
    add_box(ax,(.36,.20),(.09,.145),"Filtering","0.1-Hz high-pass\n50-Hz notch",C["prep"])
    add_box(ax,(.47,.20),(.10,.145),"Preprocessing","Resample to 256 Hz\nRobust normalization",C["prep"])
    add_box(ax,(.59,.19),(.10,.165),"27 overlapping\nEEG windows","4 s/window · 1 s step\n6 EEG × 1,024 samples",C["prep"])
    ax.plot([.565,.575,.575,.067],[.755,.70,.375,.375],color="#67438B",lw=1.1)
    arrow(ax,(.067,.375),(.067,.32),"#67438B")
    for a,b in [((.105,.272),(.125,.272)),((.215,.272),(.235,.272)),((.34,.272),(.36,.272)),((.45,.272),(.47,.272)),((.57,.272),(.59,.272))]: arrow(ax,a,b)

    # tokenizer and GRU
    add_box(ax,(.71,.175),(.105,.195),"ShallowConvNet\ntokenizer",
            "Temporal filtering\n1→40 · kernel 1×75\nSpatial fusion · kernel 6×1\nPooling 75 / stride 15\nProjection → 16-D",C["shallow"],"#168A83",7.7,5.9)
    add_box(ax,(.835,.19),(.075,.165),"GRU","27 × 16 sequence\nhidden = 16\n30-s context",C["gru"],"#3E6FA4",8,6.1)
    add_box(ax,(.93,.19),(.045,.165),"Latest\noutput","p ≥ 0.85\nNormal /\nSeizure",C["out"],"#B28316",7.1,5.8)
    arrow(ax,(.69,.272),(.71,.272)); arrow(ax,(.815,.272),(.835,.272)); arrow(ax,(.91,.272),(.93,.272))
    ax.text(.762,.158,"Single-window spatial–temporal\nfeature extraction",fontsize=6.2,ha="center",color="#08766F")
    ax.text(.872,.158,"Temporal integration",fontsize=6.2,ha="center",color="#315F91")

    # Latency callouts use the fixed deployed checkpoint replay summary.
    with DEPLOYED_LATENCY.open("r", encoding="utf-8-sig", newline="") as handle:
        deployed = next(csv.DictReader(handle))
    # Plot the frozen checkpoint-level summary; sanitized per-call evidence is also retained.
    # The forward-time mean comes from the
    # per-run summary (each run contributes the same number of calls) and the call
    # count comes from the pooled summary rather than a hard-coded string.
    with DEPLOYED_RUN_SUMMARY.open("r", encoding="utf-8-sig", newline="") as handle:
        run_rows = list(csv.DictReader(handle))
    forward_mean = float(np.mean([float(row["model_forward_ms_mean"]) for row in run_rows]))
    n_updates = int(deployed["n_pooled_points"])
    end_mean = float(deployed["mean_end_to_end_ms"])
    end_run_sd = float(deployed["between_run_sd_ms"])
    end_median = float(deployed["pooled_median_ms"])
    end_p95 = float(deployed["pooled_p95_ms"])
    end_max = float(deployed["pooled_max_ms"])

    # Latency callouts
    ax.text(.36,.386,"MODEL FORWARD LATENCY",fontsize=6.7,weight="bold",color="#006A70")
    ax.text(.36,.363,f"{forward_mean:.3f} ms · RTX 4090 · batch size 1",fontsize=6.4,color="#333333")
    ax.plot([.125,.975],[.125,.125],color="#6F5590",lw=1.2)
    ax.plot([.125,.125],[.12,.13],color="#6F5590",lw=1.2); ax.plot([.975,.975],[.12,.13],color="#6F5590",lw=1.2)
    ax.text(.55,.092,
            f"End-to-end GUI replay: mean {end_mean:.1f} ± {end_run_sd:.1f} ms across {len(run_rows)} runs · "
            f"median {end_median:.1f} · p95 {end_p95:.1f} · max {end_max:.1f} ms across {n_updates:,} updates",
            ha="center",fontsize=7.3,weight="bold",color="#563D75")
    ax.text(.55,.068,f"P95 ({end_p95:.1f} ms) is well below the 1-s prediction update interval",
            ha="center",fontsize=6.8,color="#563D75")
    ax.text(.02,.018,"End-to-end GUI replay latency includes ring-buffer handling, timestamp regularization, interpolation, filtering, preprocessing, and model inference. "
            "Controlled forward latency excludes preprocessing, file I/O, and GUI refresh.",fontsize=6.3,color="#555555")
    save_all(fig,"Fig2b_realtime_pipeline")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig2c_multimetric_bars()
    fig2c_bubble()
    fig2b()
    print(f"Wrote figures to {OUT}")
