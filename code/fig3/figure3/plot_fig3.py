from __future__ import annotations

"""Rebuild Figure 3 from frozen tables/assets, or from the NPZ full chain."""

import argparse
from pathlib import Path
import math
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root

PROJECT_ROOT = find_reproduction_root(__file__)
OUT = PROJECT_ROOT / "result/fig3" / "from_tables"
DATA = PROJECT_ROOT / "data/fig3" / "figure_ready"
ASSETS = PROJECT_ROOT / "data/fig3" / "assets"
PANELS = OUT / "panels"
B_SOURCE_NPZ: Path | None = None
B_START_S = 420.0
DPI = 600
PPI = DPI
MICE = ["6_0511", "4_0512", "mouse12", "mouse5"]
REGIONS = ["V1", "S1", "M1", "M2", "S2", "V2"]
DISPLAY_REGIONS = ["V(L)", "S(L)", "M(L)", "M(R)", "S(R)", "V(R)"]
POS = {"M1": (.409, .286), "M2": (.591, .286), "S1": (.285, .485),
       "S2": (.716, .485), "V1": (.318, .700), "V2": (.682, .700)}
STATE_COLORS = {"baseline": "#8DB8D8", "seizure": "#F2B36D"}
MOUSE_COLORS = dict(zip(MICE, ["#8DB8D8", "#F2B36D", "#E8C66A", "#B8A1D9"]))
BLUE_FILL, RED_FILL = "#B8C7E0", "#E7A19A"
BLUE_INK, RED_INK = "#7183A6", "#B96F65"
DIV = LinearSegmentedColormap.from_list(
    "macaron_diverging", ["#A995CF", "#EEE8F6", "#FFFFFF", "#FBE5EC", "#EE9DB8"])
SPEC = LinearSegmentedColormap.from_list(
    "pastel_spec", ["#FBFBFF", "#D8F0F2", "#DAD6F7", "#F6C6D8", "#F7D18B"])

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7,
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "legend.fontsize": 5.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.grid": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})


def px(inches: float) -> int:
    return round(inches * PPI)


# Arial first, then metric-compatible substitutes, so the panels can be rebuilt on a
# machine without Arial. On Windows the first candidate always wins, which keeps the
# reference output byte-identical.
FONT_CANDIDATES = {
    False: (
        r"C:\Windows\Fonts\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    True: (
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
}


def dynamic_font_path(bold: bool) -> Path | None:
    """Locate a sans-serif font through matplotlib when the static list misses."""
    try:
        from matplotlib import font_manager
    except Exception:
        return None
    for family in ("Arial", "Liberation Sans", "Helvetica", "Noto Sans", "DejaVu Sans"):
        try:
            found = font_manager.findfont(
                font_manager.FontProperties(family=family, weight="bold" if bold else "normal"),
                fallback_to_default=False,
            )
        except Exception:
            continue
        path = Path(found)
        if path.is_file():
            return path
    return None


def font_pt(points: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    size = max(1, round(points * DPI / 72))
    for candidate in FONT_CANDIDATES[bold]:
        path = Path(candidate)
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    dynamic = dynamic_font_path(bold)
    if dynamic is not None:
        return ImageFont.truetype(str(dynamic), size)
    # Last resort: Pillow's built-in bitmap font. Text metrics differ, so the panel
    # layout can shift; the plotted values do not.
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def save_plot(fig: plt.Figure, stem: str) -> None:
    png = PANELS / f"{stem}.png"
    fig.savefig(png, dpi=DPI, facecolor="white", bbox_inches=None, pad_inches=0)
    fig.savefig(PANELS / f"{stem}.pdf", dpi=DPI, facecolor="white", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def make_b() -> None:
    """Reuse the colleague's 60 s six-channel/Morlet method on a packaged crop."""
    if B_SOURCE_NPZ is None and (DATA / "b_waveform_morlet_input_420_480s.npz").is_file():
        src = DATA / "b_waveform_morlet_input_420_480s.npz"
        with np.load(src, allow_pickle=True) as d:
            eeg = d["eeg"].astype(np.float64)
            fs = float(d["fs"])
            names = [str(v) for v in d["eeg_channel_names"]]
    else:
        source_npz = B_SOURCE_NPZ or PROJECT_ROOT / "data/fig2/inputs/eeg/mouse5/20260601_5_seizure_2.npz"
        with np.load(source_npz, allow_pickle=True) as d:
            full_eeg = np.asarray(d["eeg"], dtype=np.float64)
            fs = float(np.asarray(d["fs"]).reshape(-1)[0]) if "fs" in d else 500.0
            names = [str(v) for v in d["eeg_channel_names"]] if "eeg_channel_names" in d else [f"Ch{i}" for i in range(2, 2 + full_eeg.shape[1])]
        i0, i1 = int(round(B_START_S * fs)), int(round((B_START_S + 60.0) * fs))
        if i0 < 0 or i1 > len(full_eeg):
            raise ValueError(f"b-panel crop {B_START_S:g}-{B_START_S + 60:g}s is outside {B_SOURCE_NPZ}")
        eeg = full_eeg[i0:i1]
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
        coef, out_freqs = pywt.cwt(shared, scales, wavelet, sampling_period=1 / fs, method="fft")
    except TypeError:
        coef, out_freqs = pywt.cwt(shared, scales, wavelet, sampling_period=1 / fs)
    power = 10 * np.log10(np.abs(coef) ** 2 + 1e-18)
    power -= np.nanmedian(power, axis=1, keepdims=True)

    csv_out = OUT / 'plot_data'
    csv_out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(np.column_stack([t,eeg]),columns=['time_within_crop_s']+DISPLAY_REGIONS).to_csv(csv_out/'waveform_60s.csv',index=False)
    pd.DataFrame(power.T,columns=[f'{f:.12g}_hz' for f in out_freqs]).assign(time_s=t).to_csv(csv_out/'morlet_power_db.csv',index=False)
    fig = plt.figure(figsize=(4.98, 2.43))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=.14,
                          left=.085, right=.955, bottom=.17, top=.98)
    axw = fig.add_subplot(gs[0])
    axs = fig.add_subplot(gs[1], sharex=axw)
    amp = np.nanpercentile(np.abs(x), 98)
    spacing = max(amp * 2.5, 1.0)
    offsets = np.arange(len(names))[::-1] * spacing
    for i, name in enumerate(names):
        axw.plot(t, x[:, i] + offsets[i], color="#A8A4E6", lw=.40)
    axw.set_xlim(0, 60)
    axw.set_ylim(-spacing * .75, offsets[0] + spacing * .75)
    axw.set_yticks(offsets, names)
    axw.set_ylabel("Waveform", labelpad=3)
    axw.grid(axis="x", color="#E9ECF6", lw=.45)
    axw.tick_params(axis="x", labelbottom=False)
    im = axs.pcolormesh(t, out_freqs, power, cmap=SPEC, shading="auto",
                        vmin=-10, vmax=18, rasterized=True)
    axs.set_ylim(0, 100)
    axs.set_yticks([0, 20, 40, 60, 80, 100])
    axs.set_xlabel("Time within chunk (s)", labelpad=2)
    axs.set_ylabel("Frequency (Hz)", labelpad=3)
    axs.grid(axis="x", color="#E9ECF6", lw=.4)
    cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.015)
    cb.set_label("Morlet power (dB vs median)", labelpad=3, fontsize=6.2)
    cb.ax.tick_params(labelsize=5.4, length=2, pad=2)
    for ax in [axw, axs]:
        ax.tick_params(width=.55, length=2.4, pad=2)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_linewidth(.6)
    save_plot(fig, "b_waveform_morlet")


def make_c_panel(data: pd.DataFrame, color_col: str, palette: dict[str, str],
                 with_legend: bool, stem: str) -> None:
    fig, ax = plt.subplots(figsize=(2.50, 2.22))
    fig.subplots_adjust(left=.19, right=.98, bottom=.18, top=.98)
    centers = (data.groupby("kmeans_cluster")[["tsne1", "tsne2"]]
               .mean().loc[[0, 1]].to_numpy())
    c0, c1 = centers
    delta = c1 - c0
    midpoint = (c0 + c1) / 2
    ys = np.linspace(-48, 40, 240)
    xs = midpoint[0] - delta[1] / delta[0] * (ys - midpoint[1])
    ax.plot(xs, ys, color="#5B5D62", lw=.8, ls=(0, (4, 2.5)), zorder=1)
    for label, color in palette.items():
        for cluster, marker in [(0, "o"), (1, "^")]:
            q = data[(data[color_col] == label) & (data.kmeans_cluster == cluster)]
            ax.scatter(q.tsne1, q.tsne2, s=7.5 if cluster == 0 else 18,
                       marker=marker, color=color, edgecolors="none", alpha=.68, zorder=2)
    ax.scatter(centers[:, 0], centers[:, 1], marker="*", s=50, color="#E8C66A",
               edgecolor="white", linewidth=.45, zorder=4)
    ax.set_xlim(-49, 61); ax.set_ylim(-48, 40)
    ax.set_xticks([-40, -20, 0, 20, 40, 60])
    ax.set_yticks([-40, -30, -20, -10, 0, 10, 20, 30])
    ax.set_xlabel("t-SNE 1", labelpad=2); ax.set_ylabel("t-SNE 2", labelpad=2)
    ax.tick_params(labelsize=5.8, width=.55, length=2.3, pad=1.8)
    for sp in ax.spines.values(): sp.set_linewidth(.6)
    if with_legend:
        labels = {"baseline": "Baseline", "seizure": "Seizure",
                  "6_0511": "Mouse 6", "4_0512": "Mouse 4",
                  "mouse12": "Mouse 12", "mouse5": "Mouse 5"}
        handles = [Line2D([], [], marker="o", ls="None", markerfacecolor=c,
                          markeredgecolor="none", markersize=4.0, label=labels[k])
                   for k, c in palette.items()]
        handles += [Line2D([], [], marker="o", ls="None", color="#4A4450", markersize=3.4,
                           label="K-means 0"),
                    Line2D([], [], marker="^", ls="None", color="#4A4450", markersize=4.2,
                           label="K-means 1"),
                    Line2D([], [], marker="*", ls="None", color="#E8C66A", markersize=5.2,
                           label="Center"),
                    Line2D([], [], color="#5B5D62", lw=.8, ls=(0, (4, 2.5)), label="Boundary")]
        ax.legend(handles=handles, loc="lower right", ncol=2, fontsize=4.6,
                  columnspacing=.65, labelspacing=.18, handlelength=.9,
                  handletextpad=.3, borderpad=.27, frameon=True,
                  facecolor="white", edgecolor="#D8D8D8", framealpha=.93)
    save_plot(fig, stem)


def make_c() -> None:
    d = load_csv("embedding_kmeans.csv")
    for suffix, legend in [("legend", True), ("no_legend", False)]:
        make_c_panel(d, "condition", STATE_COLORS, legend, f"c1_recording_state_{suffix}")
        make_c_panel(d, "mouse", MOUSE_COLORS, legend, f"c2_mouse_coloring_{suffix}")


def paired_boxes(ax: plt.Axes, categories: list[str], vals: dict,
                 ylabel: str, ylim: tuple[float, float]) -> None:
    rng = np.random.default_rng(20260715)
    offsets = {"baseline": -.16, "seizure": .16}
    for i, cat in enumerate(categories):
        q = vals[cat]
        for j in range(len(MICE)):
            a, b = q["baseline"][j], q["seizure"][j]
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([i-.16, i+.16], [a, b], ls="--", lw=.55,
                        color="#C9C5CF", zorder=0)
        for cond, fill, ink in [("baseline", BLUE_FILL, BLUE_INK),
                                ("seizure", RED_FILL, RED_INK)]:
            v = np.asarray(q[cond], dtype=float)
            v = v[np.isfinite(v)]
            if not len(v): continue
            x = i + offsets[cond]
            ax.boxplot([v], positions=[x], widths=.25, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor=fill, edgecolor=ink, linewidth=.75, alpha=.68),
                       medianprops=dict(color=ink, linewidth=1.2),
                       whiskerprops=dict(color=ink, linewidth=.7),
                       capprops=dict(color=ink, linewidth=.7))
            ax.scatter(x+rng.uniform(-.045, .045, len(v)), v, s=11,
                       color=ink, edgecolor="white", linewidth=.35, zorder=3)
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.tick_params(labelsize=5.7, width=.55, length=2.2, pad=2)
    for sp in ax.spines.values(): sp.set_linewidth(.6)
    ax.legend(handles=[Patch(facecolor=BLUE_FILL, edgecolor=BLUE_INK, label="Baseline"),
                       Patch(facecolor=RED_FILL, edgecolor=RED_INK, label="Seizure")],
              loc="upper right", ncol=2, fontsize=5.2, frameon=False,
              handlelength=1.0, columnspacing=.65, handletextpad=.3)


def make_d() -> None:
    # d has two paired statistical subpanels; remove subplot titles and keep
    # the manuscript's specified axis titles verbatim.
    power = load_csv("paired_global_power_differences.csv")
    bands = ["delta", "theta", "beta", "low_gamma", "high_gamma"]
    names = ["Delta", "Theta", "Beta", "Low\ngamma", "High\ngamma"]
    pv = {}
    for band, label in zip(bands, names):
        q = power[power.band == band].set_index("mouse").reindex(MICE)
        pv[label] = {k: q[k].to_numpy(float) * 10 for k in ["baseline", "seizure"]}
    fig, ax = plt.subplots(figsize=(2.50, 2.06))
    fig.subplots_adjust(left=.22, right=.98, bottom=.21, top=.97)
    paired_boxes(ax, names, pv, "Whole-brain power (dB)", (11, 36))
    save_plot(fig, "d1_whole_brain_power")

    ev = load_csv("event_spike_rates_four_mice.csv")
    rate = ev.groupby(["mouse", "condition", "region"], as_index=False).spikes_per_minute.median()
    sv = {}
    for region, label in zip(REGIONS, DISPLAY_REGIONS):
        sv[label] = {}
        for cond in ["baseline", "seizure"]:
            q = rate[(rate.region == region) & (rate.condition == cond)].set_index("mouse")
            sv[label][cond] = q.spikes_per_minute.reindex(MICE).to_numpy(float)
    fig, ax = plt.subplots(figsize=(2.50, 2.06))
    fig.subplots_adjust(left=.22, right=.98, bottom=.21, top=.97)
    paired_boxes(ax, DISPLAY_REGIONS, sv, "Spike rate (events/min)", (0, 75))
    save_plot(fig, "d2_spike_rate")


def node_values(edges: pd.DataFrame, col: str, positive_only: bool) -> dict[str, float]:
    out = {r: 0.0 for r in REGIONS}
    for row in edges.itertuples():
        value = float(getattr(row, col))
        if positive_only: value = max(0.0, value)
        out[row.region_i] += value
        out[row.region_j] += value
    return out


def network_cells() -> list[dict]:
    summary = load_csv("group_edge_summary_four_mice.csv")
    paired = load_csv("paired_edge_changes_four_mice.csv")
    cells = []
    for metric, band in [("plv", "low_gamma"), ("wpli", "beta")]:
        all_edges = summary[(summary.metric == metric) & (summary.band == band)].copy()
        top = all_edges.iloc[all_edges["median"].abs().argsort()[::-1][:8]]
        cells.append({"edges": top, "all": all_edges, "col": "median", "name": f"{metric}_{band}"})
    for metric, band in [("plv", "low_gamma"), ("wpli", "beta")]:
        all_edges = summary[(summary.metric == metric) & (summary.band == band)].copy()
        cells.append({"edges": None, "all": all_edges, "col": "median", "name": f"{metric}_{band}_positive"})
    for mouse in MICE:
        all_edges = paired[(paired.mouse == mouse) & (paired.metric == "wpli") &
                           (paired.band == "beta")].copy()
        top = all_edges.iloc[all_edges["change"].abs().argsort()[::-1][:8]]
        cells.append({"edges": top, "all": all_edges, "col": "change", "name": mouse})
    for cell in cells:
        cell["positive"] = node_values(cell["all"], cell["col"], True)
        actual = cell["edges"] if cell["edges"] is not None else cell["all"]
        cell["signed"] = node_values(actual, cell["col"], False)
    return cells


def bbox_overlap(a: Bbox, b: Bbox) -> float:
    return max(0, min(a.x1, b.x1)-max(a.x0, b.x0)) * max(0, min(a.y1, b.y1)-max(a.y0, b.y0))


def place_edge_labels(fig: plt.Figure, ax: plt.Axes, edges: pd.DataFrame,
                      value_col: str, w: int, h: int) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts_per_px = 72 / fig.dpi
    node_boxes = []
    for x, y in POS.values():
        cx, cy = ax.transData.transform((x*w, y*h))
        node_boxes.append(Bbox.from_bounds(cx-48, cy-48, 96, 96))
    placed = []
    frame = ax.bbox.padded(-8)
    for row in edges.itertuples():
        p0 = ax.transData.transform((POS[row.region_i][0]*w, POS[row.region_i][1]*h))
        p1 = ax.transData.transform((POS[row.region_j][0]*w, POS[row.region_j][1]*h))
        d = p1-p0
        length = max(np.linalg.norm(d), 1)
        normal = np.array([-d[1], d[0]]) / length
        label = f"{float(getattr(row, value_col)):+.3f}"
        artist = ax.text(0, 0, label, ha="center", va="center", fontsize=4.9,
                         fontweight="bold", color="#20272B", zorder=5,
                         path_effects=[pe.withStroke(linewidth=1.25, foreground="white")])
        best = None
        for t in [.5, .34, .66, .20, .80]:
            for offset_pt in [4.0, -4.0, 6.0, -6.0, 8.0, -8.0,
                              10.0, -10.0, 12.0, -12.0, 2.0, -2.0]:
                pos = p0+t*d+offset_pt / pts_per_px*normal
                data_xy = ax.transData.inverted().transform(pos)
                artist.set_position(data_xy)
                box = artist.get_window_extent(renderer).padded(2.5)
                collision = sum(bbox_overlap(box, b) for b in placed)
                nc = sum(bbox_overlap(box, b) for b in node_boxes)
                outside = (max(0, frame.x0-box.x0)+max(0, box.x1-frame.x1)+
                           max(0, frame.y0-box.y0)+max(0, box.y1-frame.y1))
                score = 25*collision + 2.2*nc + 1800*outside + abs(offset_pt)*.20 + abs(t-.5)*8
                if best is None or score < best[0]: best = (score, data_xy, box)
        artist.set_position(best[1])
        placed.append(best[2])


def draw_brain_map(cell: dict, index: int) -> None:
    bg = np.asarray(Image.open(ASSETS / "electrode_layout_clean.png").convert("RGB"))
    h, w = bg.shape[:2]
    fig = plt.figure(figsize=(1.205, 1.56))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(bg, extent=(0, w, h, 0), alpha=.4, interpolation="bilinear", zorder=0)
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    cmap = DIV
    if index == 0: norm, values = Normalize(-.75, .75), cell["signed"]
    elif index == 1: norm, values = Normalize(-.75, .75), cell["signed"]
    elif index in [2, 3]: norm, values = Normalize(-.9, .9), cell["positive"]
    else: norm, values = Normalize(-.5, .5), cell["signed"]
    sizesrc = cell["positive"] if index in [2, 3] else {r: abs(cell["signed"][r]) for r in REGIONS}
    max_size = max(max(sizesrc.values()), 1e-8)
    edges = cell["edges"]
    edge_max = max((abs(float(v)) for v in edges[cell["col"]]), default=1e-6) if edges is not None else 1
    if edges is not None:
        for row in edges.itertuples():
            x1, y1 = POS[row.region_i][0]*w, POS[row.region_i][1]*h
            x2, y2 = POS[row.region_j][0]*w, POS[row.region_j][1]*h
            val = float(getattr(row, cell["col"]))
            ax.plot([x1, x2], [y1, y2], color="#F3A6BE" if val > 0 else "#A995CF",
                    lw=.55+2.25*abs(val)/max(edge_max, 1e-8), alpha=.9, zorder=2)
    for region, (xx, yy) in POS.items():
        ax.scatter([xx*w], [yy*h], s=46+122*max(sizesrc[region], 0)/max_size,
                   color=cmap(norm(values[region])), edgecolors="white", linewidth=.55, zorder=3)
    if edges is not None:
        place_edge_labels(fig, ax, edges, cell["col"], w, h)
    save_plot(fig, f"e_map_{index+1:02d}_{cell['name']}")


def pil_cbar(draw: ImageDraw.ImageDraw, x: int, y: int, height: int,
             low: float, high: float, label: str, clipped: bool = False) -> None:
    font = font_pt(5.7)
    title = font_pt(5.2, True)
    draw.multiline_text((x-4, y-px(.25)), label, font=title, fill="#30343A", spacing=1)
    bw = px(.105)
    for iy in range(height):
        f = 1 - iy/max(height-1, 1)
        rgb = tuple(round(255*c) for c in DIV(f)[:3])
        draw.line((x, y+iy, x+bw, y+iy), fill=rgb, width=1)
    draw.rectangle((x, y, x+bw, y+height), outline="#55585C", width=max(1, px(.006)))
    if clipped:
        cap = px(.045)
        draw.polygon([(x-1, y), (x+bw+1, y), (x+bw//2, y-cap)],
                     fill=tuple(round(255*c) for c in DIV(1)[:3]), outline="#55585C")
    for frac, val in [(1, high), (.5, (high+low)/2), (0, low)]:
        yy = y+round((1-frac)*height)
        draw.line((x+bw, yy, x+bw+px(.035), yy), fill="#4F5255", width=max(1, px(.006)))
        draw.text((x+bw+px(.045), yy-px(.047)), f"{val:+.2f}", font=font, fill="#30343A")


def make_e() -> None:
    cells = network_cells()
    for i, cell in enumerate(cells): draw_brain_map(cell, i)
    W, H = px(3.16), px(8.82)
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    title_font = font_pt(5.7)
    row_font = font_pt(5.3, True)
    xmap = [px(.06), px(1.30)]
    mapw, maph = px(1.205), px(1.56)
    row_tops = [px(.20), px(2.20), px(4.36), px(6.50)]
    headings = [["PLV / Low gamma", "wPLI / Beta"],
                ["PLV / Low gamma", "wPLI / Beta"],
                ["Mouse 1", "Mouse 2"], ["Mouse 3", "Mouse 4"]]
    map_ix = [[0, 1], [2, 3], [4, 5], [6, 7]]
    for row in range(4):
        y = row_tops[row]
        show_headers = row == 0 or row >= 2
        hy = y if row == 0 else y+px(.04)
        my = hy+px(.15) if show_headers else y+px(.08)
        for col in range(2):
            if show_headers:
                name = headings[row][col]
                box = draw.textbbox((0, 0), name, font=title_font)
                draw.text((xmap[col]+(mapw-(box[2]-box[0]))//2, hy), name, font=title_font, fill="#30343A")
            src = Image.open(PANELS/f"e_map_{map_ix[row][col]+1:02d}_{cells[map_ix[row][col]]['name']}.png").convert("RGB")
            if src.size != (mapw, maph): src = src.resize((mapw, maph), Image.Resampling.LANCZOS)
            img.paste(src, (xmap[col], my))
    cbx = px(2.66)
    # Three ranges: group row ±0.75, positive-sum row ±0.90, mice rows ±0.50.
    pil_cbar(draw, cbx, row_tops[0]+px(.63), px(1.13), -.75, .75, "Net node\nchange")
    pil_cbar(draw, cbx, row_tops[1]+px(.63), px(1.13), -.90, .90, "Positive edge\nsum")
    pil_cbar(draw, cbx, row_tops[2]+px(.54), px(3.20), -.50, .50,
             "Net node\nchange", clipped=True)
    img.save(PANELS/"e_networks_4rows.png", dpi=(DPI, DPI), optimize=True)
    # Keep a 600 dpi PDF copy of the complete e subpanel.
    fig = plt.figure(figsize=(W/DPI, H/DPI))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
    fig.savefig(PANELS/"e_networks_4rows.pdf", dpi=DPI, facecolor="white", pad_inches=0)
    plt.close(fig)


def assemble(legend: bool) -> Image.Image:
    # Physical layout follows the manually arranged PPTX: a-d in the left
    # column and the four-row network panel e in a tall right column.
    w, h = px(8.90), px(9.20)
    page = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(page)
    labels = font_pt(12.0, True)
    def paste_panel(name: str, x_in: float, y_in: float, width_in: float,
                    height_in: float, letter: str | None = None) -> None:
        source = Image.open(PANELS/name).convert("RGB")
        size = (px(width_in), px(height_in))
        if source.size != size: source = source.resize(size, Image.Resampling.LANCZOS)
        x, y = px(x_in), px(y_in)
        page.paste(source, (x, y))
        if letter:
            draw.text((px(.06), max(0, y-px(.095))), letter, font=labels, fill="#111111")

    a = Image.open(ASSETS/"a_schematic_original.png").convert("RGB")
    aw, ah = px(5.02), px(1.75)
    a = a.resize((aw, ah), Image.Resampling.LANCZOS)
    page.paste(a, (px(.32), px(.16)))
    draw.text((px(.06), px(.065)), "a", font=labels, fill="#111111")
    bfile = PANELS/"b_waveform_morlet.png"
    paste_panel(bfile.name, .32, 2.00, 5.02, 2.45, "b")
    suff = "legend" if legend else "no_legend"
    paste_pair([f"c1_recording_state_{suff}.png", f"c2_mouse_coloring_{suff}.png"],
               page, .32, 4.55, 5.02, 2.26, "c", draw, labels)
    paste_pair(["d1_whole_brain_power.png", "d2_spike_rate.png"],
               page, .32, 6.91, 5.02, 2.13, "d", draw, labels)
    paste_panel("e_networks_4rows.png", 5.52, .16, 3.16, 8.82, None)
    draw.text((px(5.40), px(.065)), "e", font=labels, fill="#111111")
    return page


def paste_pair(names: list[str], page: Image.Image, x_in: float, y_in: float,
               width_in: float, height_in: float, letter: str,
               draw: ImageDraw.ImageDraw, labels: ImageFont.FreeTypeFont) -> None:
    gap = px(.06)
    eachw = (px(width_in)-gap)//2
    x = px(x_in); y = px(y_in)
    for i, name in enumerate(names):
        im = Image.open(PANELS/name).convert("RGB")
        size = (eachw, px(height_in))
        if im.size != size: im = im.resize(size, Image.Resampling.LANCZOS)
        page.paste(im, (x+i*(eachw+gap), y))
    draw.text((px(.06), y-px(.095)), letter, font=labels, fill="#111111")


def main() -> None:
    global OUT, DATA, ASSETS, PANELS, B_SOURCE_NPZ, B_START_S
    parser = argparse.ArgumentParser(description="Rebuild Figure 3 from packaged tables/assets or full NPZ recordings.")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory containing the five figure-ready CSVs and, for table mode, the 60 s b crop.")
    parser.add_argument("--assets-dir", type=Path, default=ASSETS, help="Directory containing the a-panel schematic and electrode-layout image.")
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Output directory for panels and two full-figure variants.")
    parser.add_argument("--b-source-npz", type=Path, default=None, help="Use the complete NPZ and crop the b panel instead of the prepared 60 s crop.")
    parser.add_argument("--b-start-seconds", type=float, default=420.0, help="Start time for the 60 s b-panel crop when --b-source-npz is set.")
    parser.add_argument("--composites",action="store_true",help="Also render optional manual-layout reference composites")
    args = parser.parse_args()
    OUT, DATA, ASSETS = args.output_dir.resolve(), args.data_dir.resolve(), args.assets_dir.resolve()
    PANELS = OUT / "panels"
    B_SOURCE_NPZ = args.b_source_npz.resolve() if args.b_source_npz else None
    B_START_S = args.b_start_seconds
    OUT.mkdir(parents=True, exist_ok=True)
    PANELS.mkdir(parents=True, exist_ok=True)
    make_b()
    make_c()
    make_d()
    make_e()
    for legend in ([True, False] if args.composites else []):
        page = assemble(legend)
        suffix = "with_c_legend" if legend else "without_c_legend"
        page.save(OUT/f"Fig3_remake_{suffix}.png", dpi=(DPI, DPI), optimize=True)
        fig = plt.figure(figsize=(page.width/DPI, page.height/DPI))
        ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(page); ax.axis("off")
        fig.savefig(OUT/f"Fig3_remake_{suffix}.pdf", dpi=DPI, facecolor="white", pad_inches=0)
        plt.close(fig)
    print(f"Rendered Fig. 3 panels and composites at {DPI} dpi into {OUT}")


if __name__ == "__main__":
    main()
