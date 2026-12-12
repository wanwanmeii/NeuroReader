from __future__ import annotations

"""Export Figure 3 as individually insertable Word/WPS panels.

The source tables, assets, and scientific transformations are shared with
make_fig3_remake.py.  This exporter writes a matched text / text-free set at
600 dpi without changing the existing composite figures.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from PIL import Image


CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root

PACKAGE_ROOT = find_reproduction_root(__file__)
sys.path.insert(0, str(CODE_DIR))
import plot_fig3 as source  # noqa: E402


OUT = PACKAGE_ROOT / "result/fig3" / "word_panels"
WITH_TEXT = OUT / "with_text"
NO_TEXT = OUT / "without_text"
DPI = 600
MANUSCRIPT_ONLY = False

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "axes.labelsize": 10.5, "axes.titlesize": 10.5,
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
    "legend.fontsize": 8.3, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig: plt.Figure, stem: str, with_text: bool) -> None:
    folder = WITH_TEXT if with_text else NO_TEXT
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.png", dpi=DPI, facecolor="white",
                bbox_inches=None, pad_inches=0)
    if not MANUSCRIPT_ONLY:
        fig.savefig(folder / f"{stem}.pdf", dpi=DPI, facecolor="white",
                    bbox_inches=None, pad_inches=0)
    plt.close(fig)


def export_a() -> None:
    """Copy the embedded schematic and provide a same-proportion blank base."""
    WITH_TEXT.mkdir(parents=True, exist_ok=True)
    image = Image.open(source.ASSETS / "a_schematic_original.png").convert("RGB")
    target = (3600, round(3600 * image.height / image.width))
    image = image.resize(target, Image.Resampling.LANCZOS)
    image.save(WITH_TEXT / "a_schematic_original.png", dpi=(DPI, DPI), optimize=True)
    if MANUSCRIPT_ONLY:
        return
    NO_TEXT.mkdir(parents=True, exist_ok=True)
    # This source illustration has all labels baked into its raster pixels.
    # The blank image is a layout base; it deliberately does not pretend to be
    # a label-erased copy of the original illustration.
    blank = Image.new("RGB", image.size, "white")
    blank.save(NO_TEXT / "a_blank_template.png", dpi=(DPI, DPI), optimize=True)
    for raster, stem, folder in ((image, "a_schematic_original", WITH_TEXT),
                                 (blank, "a_blank_template", NO_TEXT)):
        fig = plt.figure(figsize=(6.0, 6.0 * raster.height / raster.width))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(raster)
        ax.axis("off")
        fig.savefig(folder / f"{stem}.pdf", dpi=DPI, facecolor="white", pad_inches=0)
        plt.close(fig)


def export_b(with_text: bool) -> None:
    with np.load(source.DATA / "b_waveform_morlet_input_420_480s.npz",
                 allow_pickle=True) as data:
        eeg = data["eeg"].astype(np.float64)
        fs = float(data["fs"])
        names = [str(v) for v in data["eeg_channel_names"]]
    freqs = np.linspace(1.0, 100.0, 100)
    wavelet = "cmor1.5-1.0"
    x = eeg - np.nanmedian(eeg, axis=0, keepdims=True)
    t = np.arange(x.shape[0], dtype=np.float64) / fs
    med = np.nanmedian(x, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=0, keepdims=True)
    robust = (x - med) / np.maximum(1.4826 * mad, 1e-9)
    shared = np.nanmedian(robust, axis=1)
    scales = pywt.central_frequency(wavelet) * fs / freqs
    try:
        coef, out_freqs = pywt.cwt(shared, scales, wavelet,
                                   sampling_period=1 / fs, method="fft")
    except TypeError:
        coef, out_freqs = pywt.cwt(shared, scales, wavelet,
                                   sampling_period=1 / fs)
    power = 10 * np.log10(np.abs(coef) ** 2 + 1e-18)
    power -= np.nanmedian(power, axis=1, keepdims=True)

    if with_text:
        csv_out = source.OUT / "plot_data"
        csv_out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(np.column_stack([t, eeg]), columns=["time_within_crop_s"] + source.DISPLAY_REGIONS).to_csv(
            csv_out / "waveform_60s.csv", index=False
        )
        pd.DataFrame(power.T, columns=[f"{f:.12g}_hz" for f in out_freqs]).assign(time_s=t).to_csv(
            csv_out / "morlet_power_db.csv", index=False
        )

    fig = plt.figure(figsize=(6.2, 3.2))
    grid = fig.add_gridspec(2, 1, height_ratios=(1.08, 1), hspace=.12,
                            left=.13, right=.85, bottom=.15, top=.98)
    axw = fig.add_subplot(grid[0])
    axs = fig.add_subplot(grid[1], sharex=axw)
    amp = np.nanpercentile(np.abs(x), 98)
    spacing = max(amp * 2.5, 1.0)
    offsets = np.arange(len(names))[::-1] * spacing
    for i, _name in enumerate(names):
        axw.plot(t, x[:, i] + offsets[i], color="#A8A4E6", lw=.62)
    axw.set_xlim(0, 60)
    axw.set_ylim(-spacing * .75, offsets[0] + spacing * .75)
    axw.set_yticks(offsets, names if with_text else [""] * len(names))
    if with_text:
        axw.set_ylabel("Waveform", labelpad=5, fontsize=10.5)
    axw.grid(axis="x", color="#E9ECF6", lw=.55)
    axw.tick_params(axis="x", labelbottom=False)
    mesh = axs.pcolormesh(t, out_freqs, power, cmap=source.SPEC,
                          shading="auto", vmin=-10, vmax=18, rasterized=True)
    axs.set_ylim(0, 100)
    axs.set_yticks([0, 20, 40, 60, 80, 100])
    if with_text:
        axs.set_xlabel("Time within chunk (s)", labelpad=4, fontsize=10.5)
        axs.set_ylabel("Frequency (Hz)", labelpad=5, fontsize=10.5)
    axs.grid(axis="x", color="#E9ECF6", lw=.5)
    cb = fig.colorbar(mesh, ax=axs, fraction=.026, pad=.025)
    if with_text:
        cb.set_label("Morlet power (dB vs median)", labelpad=5, fontsize=9.2)
    cb.ax.tick_params(labelsize=9, length=3, pad=3)
    for ax in (axw, axs):
        ax.tick_params(labelsize=9.2, width=.7, length=3, pad=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(.75)
    save(fig, "b_waveform_morlet", with_text)


def export_c(with_text: bool) -> None:
    data = pd.read_csv(source.DATA / "embedding_kmeans.csv")
    palette_specs = [
        ("c1_recording_state", "condition", source.STATE_COLORS,
         {"baseline": "Baseline", "seizure": "Seizure"}),
        ("c2_analysis_unit", "mouse", source.MOUSE_COLORS,
         dict(zip(source.MICE, ["Mouse 1", "Mouse 2", "Mouse 3", "Mouse 4"]))),
    ]
    for stem, color_col, palette, labels in palette_specs:
        fig, ax = plt.subplots(figsize=(4.8, 4.15))
        fig.subplots_adjust(left=.15, right=.985, bottom=.14, top=.985)
        centers = (data.groupby("kmeans_cluster")[["tsne1", "tsne2"]]
                   .mean().loc[[0, 1]].to_numpy())
        c0, c1 = centers
        delta = c1 - c0
        midpoint = (c0 + c1) / 2
        ys = np.linspace(-48, 40, 240)
        xs = midpoint[0] - delta[1] / delta[0] * (ys - midpoint[1])
        ax.plot(xs, ys, color="#5B5D62", lw=1.15, ls=(0, (4, 2.5)), zorder=1)
        for label, color in palette.items():
            for cluster, marker in ((0, "o"), (1, "^")):
                rows = data[(data[color_col] == label) &
                            (data.kmeans_cluster == cluster)]
                ax.scatter(rows.tsne1, rows.tsne2,
                           s=13 if cluster == 0 else 28, marker=marker,
                           color=color, edgecolors="none", alpha=.72, zorder=2)
        ax.scatter(centers[:, 0], centers[:, 1], marker="*", s=82,
                   color="#E8C66A", edgecolor="white", linewidth=.65, zorder=4)
        ax.set_xlim(-49, 61)
        ax.set_ylim(-48, 40)
        ax.set_xticks([-40, -20, 0, 20, 40, 60])
        ax.set_yticks([-40, -30, -20, -10, 0, 10, 20, 30])
        if with_text:
            ax.set_xlabel("t-SNE 1", labelpad=4, fontsize=10.5)
            ax.set_ylabel("t-SNE 2", labelpad=4, fontsize=10.5)
        ax.tick_params(labelsize=9.2, width=.7, length=3, pad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(.75)
        if with_text:
            handles = [Line2D([], [], marker="o", ls="None", markerfacecolor=c,
                              markeredgecolor="none", markersize=6.3, label=labels[k])
                       for k, c in palette.items()]
            handles += [
                Line2D([], [], marker="o", ls="None", color="#4A4450",
                       markersize=5.3, label="K-means 0"),
                Line2D([], [], marker="^", ls="None", color="#4A4450",
                       markersize=6.1, label="K-means 1"),
                Line2D([], [], marker="*", ls="None", color="#E8C66A",
                       markersize=7.5, label="Center"),
                Line2D([], [], color="#5B5D62", lw=1.15,
                       ls=(0, (4, 2.5)), label="Boundary"),
            ]
            ax.legend(handles=handles, loc="lower right", ncol=2, fontsize=8.2,
                      columnspacing=.8, labelspacing=.28, handlelength=1.15,
                      handletextpad=.42, borderpad=.42, frameon=True,
                      facecolor="white", edgecolor="#D8D8D8", framealpha=.94)
        save(fig, stem, with_text)


def paired_boxes(ax: plt.Axes, categories: list[str], vals: dict,
                 ylabel: str, ylim: tuple[float, float], with_text: bool) -> None:
    rng = np.random.default_rng(20260715)
    offsets = {"baseline": -.16, "seizure": .16}
    for i, category in enumerate(categories):
        values = vals[category]
        for j in range(len(source.MICE)):
            a, b = values["baseline"][j], values["seizure"][j]
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([i-.16, i+.16], [a, b], ls="--", lw=.8,
                        color="#C9C5CF", zorder=0)
        for cond, fill, ink in (("baseline", source.BLUE_FILL, source.BLUE_INK),
                                ("seizure", source.RED_FILL, source.RED_INK)):
            v = np.asarray(values[cond], dtype=float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            x = i + offsets[cond]
            ax.boxplot([v], positions=[x], widths=.25, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor=fill, edgecolor=ink,
                                     linewidth=1.0, alpha=.68),
                       medianprops=dict(color=ink, linewidth=1.5),
                       whiskerprops=dict(color=ink, linewidth=.9),
                       capprops=dict(color=ink, linewidth=.9))
            ax.scatter(x+rng.uniform(-.045, .045, len(v)), v, s=18,
                       color=ink, edgecolor="white", linewidth=.45, zorder=3)
    tick_names = categories if with_text else [""] * len(categories)
    ax.set_xticks(range(len(categories)), tick_names)
    ax.set_ylim(*ylim)
    if with_text:
        ax.set_ylabel(ylabel, labelpad=5, fontsize=10.5)
    ax.tick_params(labelsize=9.0, width=.7, length=3, pad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(.75)
    if with_text:
        ax.legend(handles=[
            Patch(facecolor=source.BLUE_FILL, edgecolor=source.BLUE_INK,
                  label="Baseline"),
            Patch(facecolor=source.RED_FILL, edgecolor=source.RED_INK,
                  label="Seizure")], loc="upper right", ncol=2,
            fontsize=8.3, frameon=False, handlelength=1.15,
            columnspacing=.8, handletextpad=.4)


def export_d(with_text: bool) -> None:
    power = pd.read_csv(source.DATA / "paired_global_power_differences.csv")
    bands = ["delta", "theta", "beta", "low_gamma", "high_gamma"]
    names = ["Delta", "Theta", "Beta", "Low\ngamma", "High\ngamma"]
    pvals = {}
    for band, label in zip(bands, names):
        rows = power[power.band == band].set_index("mouse").reindex(source.MICE)
        pvals[label] = {k: rows[k].to_numpy(float) * 10
                        for k in ("baseline", "seizure")}
    fig, ax = plt.subplots(figsize=(4.8, 3.65))
    fig.subplots_adjust(left=.17, right=.985, bottom=.19, top=.98)
    paired_boxes(ax, names, pvals, "Whole-brain power (dB)", (11, 36), with_text)
    save(fig, "d1_whole_brain_power", with_text)

    events = pd.read_csv(source.DATA / "event_spike_rates_four_mice.csv")
    rate = events.groupby(["mouse", "condition", "region"],
                          as_index=False).spikes_per_minute.median()
    svals = {}
    for region, label in zip(source.REGIONS, source.DISPLAY_REGIONS):
        svals[label] = {}
        for cond in ("baseline", "seizure"):
            rows = rate[(rate.region == region) & (rate.condition == cond)].set_index("mouse")
            svals[label][cond] = rows.spikes_per_minute.reindex(source.MICE).to_numpy(float)
    fig, ax = plt.subplots(figsize=(4.8, 3.65))
    fig.subplots_adjust(left=.17, right=.985, bottom=.19, top=.98)
    paired_boxes(ax, source.DISPLAY_REGIONS, svals,
                 "Spike rate (events/min)", (0, 75), with_text)
    save(fig, "d2_spike_rate", with_text)


def collision(a: Bbox, b: Bbox) -> float:
    return max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * \
        max(0, min(a.y1, b.y1) - max(a.y0, b.y0))


def place_edge_labels(fig: plt.Figure, ax: plt.Axes, edges: pd.DataFrame,
                      value_col: str, w: int, h: int) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts_per_px = 72 / fig.dpi
    node_boxes = []
    for x, y in source.POS.values():
        cx, cy = ax.transData.transform((x*w, y*h))
        node_boxes.append(Bbox.from_bounds(cx-56, cy-56, 112, 112))
    placed = []
    frame = ax.bbox.padded(-8)
    edge_rows = list(edges.itertuples())
    edge_rows.sort(key=lambda row: -np.linalg.norm(
        np.asarray(source.POS[row.region_i]) - np.asarray(source.POS[row.region_j])))
    for row in edge_rows:
        p0 = ax.transData.transform((source.POS[row.region_i][0]*w,
                                     source.POS[row.region_i][1]*h))
        p1 = ax.transData.transform((source.POS[row.region_j][0]*w,
                                     source.POS[row.region_j][1]*h))
        direction = p1 - p0
        length = max(np.linalg.norm(direction), 1)
        normal = np.array([-direction[1], direction[0]]) / length
        label = f"{float(getattr(row, value_col)):+.3f}"
        artist = ax.text(0, 0, label, ha="center", va="center", fontsize=8.3,
                         fontweight="bold", color="#20272B", zorder=5,
                         path_effects=[pe.withStroke(linewidth=1.7,
                                                     foreground="white")])
        best = None
        for t in (.10, .20, .30, .40, .50, .60, .70, .80, .90):
            for offset_pt in (6, -6, 9, -9, 12, -12, 15, -15, 18, -18,
                              21, -21, 24, -24, 27, -27, 30, -30, 3, -3):
                pos = p0 + t*direction + offset_pt/pts_per_px*normal
                data_xy = ax.transData.inverted().transform(pos)
                artist.set_position(data_xy)
                box = artist.get_window_extent(renderer).padded(12)
                label_collision = sum(collision(box, b) for b in placed)
                node_collision = sum(collision(box, b) for b in node_boxes)
                outside = (max(0, frame.x0-box.x0) + max(0, box.x1-frame.x1) +
                           max(0, frame.y0-box.y0) + max(0, box.y1-frame.y1))
                score = (800*label_collision + 8*node_collision +
                         10000*outside + abs(offset_pt)*.08 + abs(t-.5)*2)
                if best is None or score < best[0]:
                    best = score, data_xy, box
        artist.set_position(best[1])
        placed.append(best[2])


def cell_scale(index: int) -> tuple[float, float, dict, str]:
    if index in (0, 1):
        return -.75, .75, {}, "Net node change"
    if index in (2, 3):
        return -.90, .90, {}, "Positive edge sum"
    return -.50, .50, {"extend": "max"}, "Net node change"


def draw_brain(ax: plt.Axes, cell: dict, index: int,
               with_text: bool, label_font: float = 9.0) -> None:
    bg = np.asarray(Image.open(source.ASSETS /
                               "electrode_layout_clean.png").convert("RGB"))
    h, w = bg.shape[:2]
    ax.imshow(bg, extent=(0, w, h, 0), alpha=.4,
              interpolation="bilinear", zorder=0)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    low, high, _extra, _label = cell_scale(index)
    values = cell["positive"] if index in (2, 3) else cell["signed"]
    norm = Normalize(low, high)
    sizesrc = cell["positive"] if index in (2, 3) else {
        region: abs(cell["signed"][region]) for region in source.REGIONS}
    max_size = max(max(sizesrc.values()), 1e-8)
    edges = cell["edges"]
    if edges is not None:
        edge_max = max((abs(float(value)) for value in edges[cell["col"]]),
                       default=1e-6)
        for row in edges.itertuples():
            x1, y1 = source.POS[row.region_i][0]*w, source.POS[row.region_i][1]*h
            x2, y2 = source.POS[row.region_j][0]*w, source.POS[row.region_j][1]*h
            value = float(getattr(row, cell["col"]))
            ax.plot([x1, x2], [y1, y2],
                    color="#F3A6BE" if value > 0 else "#A995CF",
                    lw=.8 + 2.7*abs(value)/max(edge_max, 1e-8),
                    alpha=.92, zorder=2)
    for region, (xx, yy) in source.POS.items():
        ax.scatter([xx*w], [yy*h],
                   s=56 + 144*max(sizesrc[region], 0)/max_size,
                   color=source.DIV(norm(values[region])), edgecolors="white",
                   linewidth=.75, zorder=3)
    if with_text and edges is not None:
        place_edge_labels(plt.gcf(), ax, edges, cell["col"], w, h)


def export_e_maps(cells: list[dict], with_text: bool) -> None:
    headers = ["PLV / Low gamma", "wPLI / Beta",
               "PLV / Low gamma", "wPLI / Beta",
               "Mouse 1", "Mouse 2", "Mouse 3", "Mouse 4"]
    for index, cell in enumerate(cells):
        fig = plt.figure(figsize=(4.0, 3.8))
        ax = fig.add_axes([.04, .055, .72, .87])
        draw_brain(ax, cell, index, with_text)
        low, high, extra, colorbar_label = cell_scale(index)
        cax = fig.add_axes([.785, .17, .025, .66])
        sm = ScalarMappable(norm=Normalize(low, high), cmap=source.DIV)
        cb = fig.colorbar(sm, cax=cax, ticks=[low, 0, high], **extra)
        cb.ax.set_yticklabels([f"{low:+.2f}", "0", f"{high:+.2f}"])
        cb.ax.tick_params(labelsize=9.0, length=3, pad=4)
        if with_text:
            cb.set_label(colorbar_label, fontsize=9.2, labelpad=7)
            fig.text(.40, .965, headers[index], ha="center", va="top",
                     fontsize=10.5)
        save(fig, f"e_map_{index+1:02d}_{cell['name']}", with_text)


def export_e_rows(cells: list[dict], with_text: bool) -> None:
    row_defs = [
        ("e_row1_group", (0, 1), ("PLV / Low gamma", "wPLI / Beta")),
        ("e_row2_positive", (2, 3), ("PLV / Low gamma", "wPLI / Beta")),
        ("e_row3_mouse1_mouse2", (4, 5), ("Mouse 1", "Mouse 2")),
        ("e_row4_mouse3_mouse4", (6, 7), ("Mouse 3", "Mouse 4")),
    ]
    for row_index, (stem, indices, headers) in enumerate(row_defs):
        fig = plt.figure(figsize=(6.2, 3.4))
        positions = ([.035, .075, .355, .84], [.425, .075, .355, .84])
        for col, index in enumerate(indices):
            ax = fig.add_axes(positions[col])
            draw_brain(ax, cells[index], index, with_text)
            if with_text:
                x_center = positions[col][0] + positions[col][2]/2
                fig.text(x_center, .965, headers[col], ha="center", va="top",
                         fontsize=10.5)
        low, high, extra, label = cell_scale(indices[0])
        cax = fig.add_axes([.835, .19, .027, .62])
        sm = ScalarMappable(norm=Normalize(low, high), cmap=source.DIV)
        cb = fig.colorbar(sm, cax=cax, ticks=[low, 0, high], **extra)
        cb.ax.set_yticklabels([f"{low:+.2f}", "0", f"{high:+.2f}"])
        cb.ax.tick_params(labelsize=9.0, length=3, pad=4)
        if with_text:
            cb.set_label(label, fontsize=9.2, labelpad=7)
        save(fig, stem, with_text)


def write_inventory() -> None:
    rows = [
        ("a_schematic_original", "6.0 × 2.09", "embedded source labels; original raster"),
        ("b_waveform_morlet", "6.2 × 3.2", "axis labels 10.5 pt; ticks 9.2 pt"),
        ("c1_recording_state", "4.8 × 4.15", "axis labels 10.5 pt; ticks 9.2 pt; legend 8.2 pt"),
        ("c2_analysis_unit", "4.8 × 4.15", "axis labels 10.5 pt; ticks 9.2 pt; legend 8.2 pt"),
        ("d1_whole_brain_power", "4.8 × 3.65", "axis label 10.5 pt; ticks 9.0 pt; legend 8.3 pt"),
        ("d2_spike_rate", "4.8 × 3.65", "axis label 10.5 pt; ticks 9.0 pt; legend 8.3 pt; regions V(L), S(L), M(L), M(R), S(R), V(R)"),
        ("e rows" if MANUSCRIPT_ONLY else "e maps and rows",
         "6.2 × 3.4" if MANUSCRIPT_ONLY else "4.0 × 3.8 maps; 6.2 × 3.4 rows", "edge values 8.3 pt; headings 10.5 pt; colorbar ticks 9.0 pt"),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "panel_inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        f.write("panel,physical_size_in,text_specification\n")
        for row in rows:
            f.write(",".join('"' + item.replace('"', '""') + '"' for item in row) + "\n")


def main() -> None:
    global OUT, WITH_TEXT, NO_TEXT, MANUSCRIPT_ONLY
    parser = argparse.ArgumentParser(description="Export individual Figure 3 panels for Word/WPS.")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Directory for with_text/ and without_text/ panel exports.")
    parser.add_argument("--manuscript-only", action="store_true", help="Export labeled PNG panels and paired network rows.")
    args = parser.parse_args()
    MANUSCRIPT_ONLY = args.manuscript_only
    OUT = args.output_dir.resolve()
    WITH_TEXT = OUT / "with_text"
    NO_TEXT = OUT / "without_text"
    export_a()
    cells = source.network_cells()
    for with_text in ((True,) if MANUSCRIPT_ONLY else (True, False)):
        export_b(with_text)
        export_c(with_text)
        export_d(with_text)
        if not MANUSCRIPT_ONLY:
            export_e_maps(cells, with_text)
        export_e_rows(cells, with_text)
    write_inventory()
    print(f"Exported individual Word/WPS panels to {OUT} at {DPI} dpi")


if __name__ == "__main__":
    main()
