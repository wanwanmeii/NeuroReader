"""Draw free-exploration paper panels a-d from the packaged source tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import configured_path, write_json


STILL_COLOR = "#8DB7E8"
MOVING_COLOR = "#F6B18A"
MIXED_COLOR = "#BDBDBD"
TRACE_COLOR = "#2F3542"
TRAJ_COLOR = "#9FC7F2"
CENTER_COLOR = "#EF7772"
FDR_STAR_COLOR = "#E6862F"
CHANNELS = ["V1", "S1", "M1", "M2", "S2", "V2"]
BANDS = ["delta", "theta", "alpha", "beta"]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    })


def pale_cmap() -> LinearSegmentedColormap:
    colors = plt.get_cmap("coolwarm")(np.linspace(0.0, 1.0, 256))
    colors[:, :3] = colors[:, :3] * 0.55 + 0.45
    return LinearSegmentedColormap.from_list("pale_coolwarm", colors)


def framewise_labels(speed: np.ndarray, threshold: float) -> np.ndarray:
    labels = np.full(len(speed), "mixed", dtype=object)
    finite = np.isfinite(speed)
    labels[finite & (speed < threshold)] = "still"
    labels[finite & (speed >= threshold)] = "moving"
    return labels


def centered_purity_labels(times: np.ndarray, labels: np.ndarray, window_s: float,
                           purity_threshold: float) -> np.ndarray:
    result = np.full(len(labels), "mixed", dtype=object)
    half = window_s / 2.0
    for index, time_s in enumerate(times):
        left = int(np.searchsorted(times, time_s - half, side="left"))
        right = int(np.searchsorted(times, time_s + half, side="right"))
        local = labels[left:right]
        if len(local) == 0:
            continue
        still_fraction = float(np.mean(local == "still"))
        moving_fraction = float(np.mean(local == "moving"))
        if still_fraction >= purity_threshold:
            result[index] = "still"
        elif moving_fraction >= purity_threshold:
            result[index] = "moving"
    return result


def _draw_spans(ax: plt.Axes, x: np.ndarray, labels: np.ndarray) -> None:
    colors = {"still": STILL_COLOR, "moving": MOVING_COLOR, "mixed": MIXED_COLOR}
    alphas = {"still": 0.62, "moving": 0.58, "mixed": 0.42}
    if not len(x):
        return
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            label = str(labels[start])
            ax.axvspan(x[start], x[index - 1], color=colors[label], alpha=alphas[label], linewidth=0)
            start = index


def draw_trajectory(ax: plt.Axes, table: pd.DataFrame, figure_cfg: dict[str, Any]) -> None:
    x = table["x_savgol_cm"].to_numpy(float)
    y = table["y_savgol_cm"].to_numpy(float)
    frame_idx = table["frame_idx"].to_numpy(int)
    gap = np.r_[False, np.diff(frame_idx) > 1]
    x, y = x.copy(), y.copy()
    x[gap] = np.nan
    y[gap] = np.nan
    ax.plot(x, y, color=TRAJ_COLOR, linewidth=0.45, alpha=0.9)
    arena = float(figure_cfg["trajectory_arena_cm"])
    ax.add_patch(Rectangle((0, 0), arena, arena, fill=False, edgecolor="black", linewidth=1.2))
    cx, cy, cw, ch = map(float, figure_cfg["trajectory_center_cm"])
    ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, edgecolor=CENTER_COLOR, linewidth=1.0))
    ax.plot([arena - 10, arena], [3.0, 3.0], color="black", linewidth=2.0, solid_capstyle="butt")
    ax.text(arena - 5, 4.3, "10 cm", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-3, arena + 3)
    ax.set_ylim(-3, arena + 3)
    ax.set_xticks(np.arange(0, arena + 1, 10))
    ax.set_yticks(np.arange(0, arena + 1, 10))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X position (cm)")
    ax.set_ylabel("Y position (cm)")


def draw_speed_timeline(ax: plt.Axes, table: pd.DataFrame, config: dict[str, Any]) -> None:
    protocol, figure_cfg = config["protocol"], config["figure"]
    times = table["time_s"].to_numpy(float)
    speed = table["speed_savgol_cm_s"].to_numpy(float)
    frame_labels = framewise_labels(speed, float(protocol["moving_threshold_cm_s"]))
    centered = centered_purity_labels(
        times, frame_labels, float(protocol["state_window_seconds"]), float(protocol["state_purity"])
    )
    start = float(figure_cfg["speed_example_start_seconds"])
    selected = times >= start
    x = times[selected] - start
    _draw_spans(ax, x, centered[selected])
    ax.plot(x, speed[selected], color=TRACE_COLOR, linewidth=0.55, alpha=0.95)
    ax.set_xlim(0, float(np.nanmax(x)))
    ax.set_ylim(0, 45)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Smoothed speed (cm/s)")
    handles = [
        Patch(facecolor=STILL_COLOR, alpha=0.62, label="still"),
        Patch(facecolor=MOVING_COLOR, alpha=0.58, label="moving"),
        Patch(facecolor=MIXED_COLOR, alpha=0.42, label="mixed / unclassified"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper right", fontsize=7, handlelength=1.2)


def draw_speed_density(ax: plt.Axes, table: pd.DataFrame, config: dict[str, Any], compact: bool = False) -> plt.Axes:
    start = float(config["figure"]["speed_example_start_seconds"])
    xmax = float(config["figure"]["speed_density_xmax_cm_s"])
    bins_count = int(config["figure"]["speed_density_bins"])
    speed = table.loc[table["time_s"] >= start, "speed_savgol_cm_s"].to_numpy(float)
    speed = speed[np.isfinite(speed) & (speed >= 0)]
    edges = np.linspace(0.0, xmax, bins_count + 1)
    counts, edges = np.histogram(speed, bins=edges)
    widths = np.diff(edges)
    centers = (edges[:-1] + edges[1:]) / 2
    denominator = max(len(speed), 1)
    pdf = counts / (denominator * widths)
    cdf = np.cumsum(counts) / denominator
    csv_root = configured_path(config, "derived_root")
    csv_root.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(bin_left_cm_s=edges[:-1],bin_right_cm_s=edges[1:],count=counts,pdf=pdf,cdf=cdf,denominator=denominator)).to_csv(csv_root/'speed_density_plot.csv',index=False)
    pdf_area = float(np.sum(pdf * widths))
    cdf_at_xmax = float(cdf[-1]) if len(cdf) else 0.0
    if not np.isclose(pdf_area, cdf_at_xmax, rtol=0, atol=1e-12):
        raise RuntimeError("Displayed PDF mass and CDF at the x-axis maximum do not match")
    peak = float(np.nanmax(pdf)) if len(pdf) else 0.0

    fig = ax.figure
    spec = ax.get_subplotspec()
    ax.remove()
    grid = spec.subgridspec(2, 1, height_ratios=[1.0, 4.0], hspace=0.0)
    top = fig.add_subplot(grid[0])
    bottom = fig.add_subplot(grid[1], sharex=top)
    lower_ymax = 0.9
    upper_ymin = max(lower_ymax * 1.15, peak * 0.88)
    upper_ymax = max(peak * 1.08, upper_ymin + 0.2)
    bars = dict(width=widths, align="edge", edgecolor="#D9782D", facecolor=MOVING_COLOR, alpha=0.35, linewidth=0.7)
    bottom.bar(edges[:-1], pdf, **bars)
    top.bar(edges[:-1], pdf, **bars)
    bottom.set_ylim(0, lower_ymax)
    top.set_ylim(upper_ymin, upper_ymax)
    bottom.set_xlim(0, xmax)
    label_fs, tick_fs, legend_fs = (6.5, 6.0, 5.8) if compact else (8, 8, 7)
    bottom.set_xlabel("Smoothed speed (cm/s)", fontsize=label_fs)
    bottom.set_ylabel("" if compact else "Probability density", fontsize=label_fs)
    bottom.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    top.tick_params(axis="y", left=False, labelleft=False, bottom=False, labelbottom=False)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    top.spines["left"].set_visible(False)
    top.spines["bottom"].set_visible(False)
    bottom.spines["top"].set_visible(False)
    peak_index = int(np.argmax(pdf)) if len(pdf) else 0
    top.annotate(
        f"Peak PDF: {peak:.2f} (n={int(counts[peak_index]) if len(counts) else 0:,})",
        xy=(centers[peak_index], peak),
        xytext=(max(edges[1], 0.2), upper_ymax - 0.06 * (upper_ymax - upper_ymin)),
        ha="left", va="top", fontsize=label_fs,
    )
    right_bottom = bottom.twinx()
    right_top = top.twinx()
    cdf_x = np.r_[0.0, centers, xmax]
    cdf_y = np.r_[0.0, cdf, cdf[-1] if len(cdf) else 0.0]
    right_bottom.plot(cdf_x, cdf_y, color="#1F77B4", linewidth=1.6,
                      label="Cumulative probability")
    right_top.plot(cdf_x, cdf_y, color="#1F77B4", linewidth=1.6)
    cdf_split = 4.0 / 5.0
    right_bottom.set_ylim(0.0, cdf_split)
    right_top.set_ylim(cdf_split, 1.0)
    # Match the 4:1 panel heights: CDF 0-0.8 below and 0.8-1.0 above.
    right_bottom.set_yticks(np.linspace(0.0, 0.6, 4))
    right_top.set_yticks([cdf_split, 0.9, 1.0])
    right_bottom.set_ylabel("Cumulative probability", fontsize=label_fs)
    right_top.set_ylabel("")
    right_top.spines["bottom"].set_visible(False)
    right_bottom.spines["top"].set_visible(False)
    delta = 0.012
    break_style = dict(transform=top.transAxes, clip_on=False, linewidth=1.0, color="black")
    top.plot((-delta, +delta), (-delta, +delta), **break_style)
    break_style["transform"] = bottom.transAxes
    bottom.plot((-delta, +delta), (1 - delta, 1 + delta), **break_style)
    for tick_ax in (top, bottom, right_top, right_bottom):
        tick_ax.tick_params(labelsize=tick_fs)
    handles = [
        Line2D([0], [0], color="#1F77B4", linewidth=1.8, label="CDF"),
        Patch(edgecolor="#D9782D", facecolor=MOVING_COLOR, alpha=0.35, label="PDF"),
    ]
    top.legend(handles=handles, loc="upper right", frameon=False, fontsize=legend_fs)
    write_json(configured_path(config, "derived_root") / "speed_density_summary.json", {
        "session_id": config["figure"]["example_session_id"],
        "source_start_s": start,
        "valid_speed_samples": int(len(speed)),
        "bin_width_cm_s": float(widths[0]),
        "display_range_cm_s": [0.0, xmax],
        "fraction_within_display_range": float(np.mean(speed <= xmax)) if len(speed) else None,
        "pdf_area_within_display_range": pdf_area,
        "cdf_at_display_max": cdf_at_xmax,
        "pdf_y_axis_break": {
            "main_axis_upper": lower_ymax,
            "upper_axis_lower": upper_ymin,
            "upper_axis_upper": upper_ymax,
            "maximum_bin_density": peak,
            "maximum_bin_count": int(counts[peak_index]) if len(counts) else 0,
            "maximum_bin_speed_interval_cm_s": [float(edges[peak_index]), float(edges[peak_index + 1])]
            if len(edges) > peak_index + 1 else None,
        },
        "fraction_below_moving_threshold": float(np.mean(speed < float(config["protocol"]["moving_threshold_cm_s"]))) if len(speed) else None,
    })
    return bottom


def _matrix_values(group_statistics: pd.DataFrame, band: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.full((6, 6), np.nan)
    p_values = np.full((6, 6), np.nan)
    q_values = np.full((6, 6), np.nan)
    for row in group_statistics.loc[group_statistics["band"].eq(band)].itertuples(index=False):
        left, right = row.channel_pair.split("-")
        i, j = CHANNELS.index(left), CHANNELS.index(right)
        values[i, j] = values[j, i] = float(row.mean_diff_raw)
        p_values[i, j] = p_values[j, i] = float(row.p_uncorrected)
        q_values[i, j] = q_values[j, i] = float(row.q_bh_within_band)
    np.fill_diagonal(values, 0.0)
    return values, p_values, q_values


def draw_matrix(ax: plt.Axes, band: str, arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
                norm: Normalize, config: dict[str, Any], typography: str = "small",
                show_ylabel: bool = True) -> Any:
    values, p_values, q_values = arrays
    small = typography == "small"
    title_fs, tick_fs, axis_fs, star_fs = (8, 6, 7, 14) if small else (11, 9, 10, 18)
    image = ax.imshow(values, cmap=pale_cmap(), norm=norm)
    ax.set_title(band.capitalize(), fontsize=title_fs, pad=3)
    labels = config["figure"]["channel_display_names"]
    ax.set_xticks(range(6), labels=labels, rotation=45, ha="right", fontsize=tick_fs)
    ax.set_yticks(range(6), labels=labels if show_ylabel else [], fontsize=tick_fs)
    ax.tick_params(axis="both", length=2.5, width=0.7, labelsize=tick_fs)
    if show_ylabel:
        ax.set_ylabel("Coherence", fontsize=axis_fs)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            if np.isfinite(q_values[i, j]) and q_values[i, j] < 0.05:
                ax.text(j, i, "*", ha="center", va="center", color=FDR_STAR_COLOR,
                        fontsize=star_fs + 1, fontweight="bold")
            elif np.isfinite(p_values[i, j]) and p_values[i, j] < 0.05:
                ax.text(j, i, "*", ha="center", va="center", color="black",
                        fontsize=star_fs, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _save(fig: plt.Figure, target: Path, dpi: int = 600, *, png_only: bool = False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    if not png_only:
        fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def create_speed_density_figure(config: dict[str, Any]) -> None:
    """Redraw only panel c from the already-smoothed example track."""
    setup_style()
    example_id = config["figure"]["example_session_id"]
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError("figure.example_session_id must identify the frozen example track")
    smoothed = configured_path(config, "derived_root") / "smoothed_tracks" / f"{example_id}.csv"
    if not smoothed.is_file():
        raise FileNotFoundError(f"Run smoothing first; missing {smoothed}")
    table = pd.read_csv(smoothed)
    output_root = configured_path(config, "figures_root")
    fig, ax = plt.subplots(figsize=(3.2, 2.6), constrained_layout=True)
    draw_speed_density(ax, table, config)
    _save(fig, output_root / "c_mouse4_speed_distribution")


def create_figures(config: dict[str, Any], group_statistics: pd.DataFrame, *, png_only: bool = False) -> None:
    setup_style()
    example_id = config["figure"]["example_session_id"]
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError("figure.example_session_id must identify the frozen example track")
    smoothed = configured_path(config, "derived_root") / "smoothed_tracks" / f"{example_id}.csv"
    if not smoothed.is_file():
        raise FileNotFoundError(f"Run smoothing first; missing {smoothed}")
    table = pd.read_csv(smoothed)
    output_root = configured_path(config, "figures_root")
    output_root.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.0, 3.0), constrained_layout=True)
    draw_trajectory(ax, table, config["figure"])
    _save(fig, output_root / "a_mouse4_trajectory", png_only=png_only)

    fig, ax = plt.subplots(figsize=(7.2, 2.6), constrained_layout=True)
    draw_speed_timeline(ax, table, config)
    _save(fig, output_root / "b_mouse4_speed_state_timeline", png_only=png_only)

    fig, ax = plt.subplots(figsize=(3.2, 2.6), constrained_layout=True)
    draw_speed_density(ax, table, config)
    _save(fig, output_root / "c_mouse4_speed_distribution", png_only=png_only)

    limit = float(config["figure"]["matrix_color_limit"])
    norm = Normalize(vmin=-limit, vmax=limit)
    matrices = {band: _matrix_values(group_statistics, band) for band in BANDS}
    for typography, directory in (("large", "d_large_font"),):
        for band in BANDS:
            fig, ax = plt.subplots(figsize=(3.7, 3.4), constrained_layout=True)
            image = draw_matrix(ax, band, matrices[band], norm, config, typography)
            text_scale = 6 if typography == "small" else 9
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            colorbar.set_label("Moving - still", fontsize=text_scale + 1)
            colorbar.ax.tick_params(labelsize=text_scale)
            _save(fig, output_root / directory / f"d_{band}_coherence_difference", png_only=png_only)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Required YAML parameter file")
    parser.add_argument("--panel", choices=("all", "c"), default="all",
                        help="Redraw all a-d panels, or only speed-distribution panel c")
    parser.add_argument("--png-only", action="store_true")
    args = parser.parse_args()
    from common import load_config

    config = load_config(args.config)
    if args.panel == "c":
        create_speed_density_figure(config)
        print("Redrew Fig. 4c only at 600 dpi.")
        return
    statistics = configured_path(config, "derived_root") / "coh_group_statistics.csv"
    if not statistics.is_file():
        raise FileNotFoundError(f"Run the analysis first; missing {statistics}")
    create_figures(config, pd.read_csv(statistics), png_only=args.png_only)


if __name__ == "__main__":
    main()

