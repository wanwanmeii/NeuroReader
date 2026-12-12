"""Stage 4: draw reproducible standalone manuscript panels f, g, h, and i."""

from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from common import (
    BEHAVIOR_DIR,
    DISPLAY_CHANNELS,
    FIGURE_DIR,
    ARENA_PATH,
    ROOT,
    STAT_DIR,
    WINDOW_DIR,
    read_parameters,
    read_sessions,
    session_key,
    nanmean_no_warning,
    write_csv,
)


BLUE = "#82B6E8"
ORANGE = "#F5A872"
RED = "#D94A3A"
FDR_ORANGE = "#E68613"
CHANNELS = ("V1", "S1", "M1", "M2", "S2", "V2")
SEED_ORDER = CHANNELS


def pale_cmap() -> LinearSegmentedColormap:
    base = plt.get_cmap("coolwarm")(np.linspace(0.0, 1.0, 256))
    base[:, :3] = base[:, :3] * 0.55 + 0.45
    return LinearSegmentedColormap.from_list("social_pale_coolwarm", base)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    statistics = pd.read_csv(STAT_DIR / "paired_statistics.csv")
    values = pd.read_csv(STAT_DIR / "subject_state_values.csv")
    return statistics, values


def plot_f_contact_bout_density() -> None:
    bouts = pd.read_csv(BEHAVIOR_DIR / "contact_bouts.csv")
    durations = bouts["duration_s"].dropna().to_numpy(float)
    xmax = 3.2
    bins = np.arange(0.0, xmax + 0.0334, 0.033333)
    shown = durations[durations <= xmax]
    fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    ax.hist(shown, bins=bins, density=True, color=ORANGE, edgecolor=ORANGE, alpha=0.55, linewidth=0.55)
    ax.set_xlim(0.0, xmax)
    ax.set_xlabel("Contact bout duration (s)")
    ax.set_ylabel("Density")
    ax.set_title("Contact bout probability density", fontsize=10, pad=5)
    save_figure(fig, "f_contact_duration_density")


def plot_g_representative_trajectory() -> None:
    params = read_parameters()
    sessions = read_sessions()
    representative = params["representative_trajectory"]
    selected = sessions[
        sessions["mouse"].eq(representative["mouse"])
        & sessions["session"].eq(representative["session"])
    ]
    if len(selected) != 1:
        raise ValueError(f"Representative trajectory is not unique: {representative}")
    row = selected.iloc[0]
    key = session_key(row)
    tracks = pd.read_csv(BEHAVIOR_DIR / f"{key}_frames.csv")
    windows = pd.read_csv(WINDOW_DIR / f"{key}_windows.csv")
    setup_registry = json.loads(ARENA_PATH.read_text(encoding="utf-8"))
    setup = setup_registry["camera_setups"][str(row["arena_setup_id"])]
    width = float(setup["width_cm"])
    height = float(setup["height_cm"])

    fig, ax = plt.subplots(figsize=(5.0, 4.6), constrained_layout=True)
    for track_index, color, label in ((0, BLUE, "Mouse A"), (1, ORANGE, "Mouse B")):
        ax.plot(
            tracks[f"raw_t{track_index}_center_x_cm"],
            tracks[f"raw_t{track_index}_center_y_cm"],
            color=color,
            linewidth=0.65,
            alpha=0.78,
            label=label,
            zorder=2,
        )

    contact_centers = windows.loc[windows["label"].eq("contact"), "center_s"].to_numpy(float)
    frame_indices = np.rint(contact_centers * float(row["video_fps_hz"])).astype(int)
    points = []
    for frame in frame_indices:
        if not len(tracks):
            continue
        nearest = int(np.argmin(np.abs(tracks["frame_idx"].to_numpy(int) - frame)))
        xy = np.asarray(
            [
                [tracks.loc[nearest, "raw_t0_center_x_cm"], tracks.loc[nearest, "raw_t0_center_y_cm"]],
                [tracks.loc[nearest, "raw_t1_center_x_cm"], tracks.loc[nearest, "raw_t1_center_y_cm"]],
            ],
            dtype=float,
        )
        center = nanmean_no_warning(xy, axis=0)
        if np.isfinite(center).all():
            points.append(center)
    if points:
        points_array = np.asarray(points, dtype=float)
        ax.scatter(points_array[:, 0], points_array[:, 1], s=13, color=RED, alpha=0.78, label="Contact", zorder=5)

    ax.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color="black", linewidth=1.25, zorder=1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-2, width + 2)
    ax.set_ylim(-2, height + 2)
    ax.set_xlabel("X position (cm)")
    ax.set_ylabel("Y position (cm)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, borderaxespad=0.0)
    bar_x0 = 1.035
    bar_x1 = bar_x0 + 10.0 / (width + 4.0)
    ax.plot([bar_x0, bar_x1], [0.12, 0.12], transform=ax.transAxes, clip_on=False, color="black", linewidth=2.8)
    ax.text((bar_x0 + bar_x1) / 2, 0.16, "10 cm", transform=ax.transAxes, clip_on=False, ha="center", va="bottom", fontsize=8)
    save_figure(fig, "g_representative_two_mouse_tracks")


def significance_color(p: float, q: float) -> str | None:
    if np.isfinite(q) and q < 0.05:
        return FDR_ORANGE
    if np.isfinite(p) and p < 0.05:
        return "black"
    return None


def plot_h_high_gamma_matrix() -> None:
    statistics, _ = load_stats()
    selected = statistics[statistics["band"].eq("high_gamma")]
    matrix = np.full((len(CHANNELS), len(CHANNELS)), np.nan)
    index = {channel: position for position, channel in enumerate(CHANNELS)}
    stat_lookup = {}
    for row in selected.itertuples(index=False):
        i, j = index[row.source], index[row.target]
        matrix[i, j] = matrix[j, i] = float(row.mean_difference_contact_minus_nonsocial)
        stat_lookup[tuple(sorted((row.source, row.target)))] = (float(row.p_two_sided), float(row.q_bh_within_band))

    finite = matrix[np.isfinite(matrix)]
    vmax = max(float(np.max(np.abs(finite))) if finite.size else 0.08, 0.08)
    fig, ax = plt.subplots(figsize=(4.8, 4.25), constrained_layout=True)
    image = ax.imshow(matrix, cmap=pale_cmap(), vmin=-vmax, vmax=vmax)
    labels = [DISPLAY_CHANNELS[channel] for channel in CHANNELS]
    ax.set_xticks(range(len(CHANNELS)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(CHANNELS)), labels)
    ax.set_title("Coherence high gamma", fontsize=11, pad=7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)
    for source_index, source in enumerate(CHANNELS):
        for target_index, target in enumerate(CHANNELS):
            if source_index == target_index or not np.isfinite(matrix[source_index, target_index]):
                continue
            p, q = stat_lookup[tuple(sorted((source, target)))]
            color = significance_color(p, q)
            if color:
                ax.text(target_index, source_index, "*", ha="center", va="center", color=color, fontsize=14, fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Contact - non-contact")
    save_figure(fig, "h_high_gamma_difference_matrix")


def stable_jitter(seed: str, count: int) -> np.ndarray:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    integer_seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(integer_seed).normal(0.0, 0.012, size=count)


def draw_seed_axis(ax: plt.Axes, seed: str, state_values: pd.DataFrame, statistics: pd.DataFrame, show_legend: bool = False) -> None:
    seed_values = state_values[state_values["feature"].str.startswith("coh_high_gamma_")].copy()
    pairs = statistics[statistics["band"].eq("high_gamma")]
    pair_stats = {
        tuple(sorted((row.source, row.target))): (float(row.p_two_sided), float(row.q_bh_within_band))
        for row in pairs.itertuples(index=False)
    }
    targets = [channel for channel in CHANNELS if channel != seed]
    for y, target in enumerate(targets):
        feature = f"coh_high_gamma_{'__'.join(sorted((seed, target), key=CHANNELS.index))}"
        subset = seed_values[seed_values["feature"].eq(feature)]
        values = subset.pivot(index="subject", columns="label", values="value")
        for state, color, offset in (("nonsocial", BLUE, -0.10), ("contact", ORANGE, 0.10)):
            if state not in values:
                continue
            observations = values[state].dropna().to_numpy(float)
            if not observations.size:
                continue
            jitter = stable_jitter(f"{seed}:{target}:{state}", len(observations))
            ax.scatter(observations, y + offset + jitter, s=15, color=color, alpha=0.62, edgecolor="none", zorder=3)
            q25, median, q75 = np.nanpercentile(observations, [25, 50, 75])
            ax.plot([q25, q75], [y + offset, y + offset], color=color, linewidth=2.1, solid_capstyle="round", zorder=4)
            ax.scatter([median], [y + offset], marker="|", s=105, color=color, linewidth=2.0, zorder=5)
        p, q = pair_stats.get(tuple(sorted((seed, target))), (np.nan, np.nan))
        color = significance_color(p, q)
        if color:
            ax.text(1.03, y, "*", color=color, fontsize=13, fontweight="bold", va="center", ha="left", clip_on=False)

    ax.set_title(DISPLAY_CHANNELS[seed], fontsize=10, pad=4)
    ax.set_yticks(range(len(targets)), [DISPLAY_CHANNELS[channel] for channel in targets])
    ax.set_xlim(0.0, 1.10)
    ax.set_ylim(-0.55, len(targets) - 0.45)
    ax.invert_yaxis()
    ax.set_xlabel("Coherence")
    ax.grid(False)
    if show_legend:
        handles = [
            Line2D([0], [0], color=BLUE, marker="o", linewidth=2, markersize=4, label="Non-contact"),
            Line2D([0], [0], color=ORANGE, marker="o", linewidth=2, markersize=4, label="Contact"),
        ]
        ax.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.14), ncol=2)


def plot_i_seed_profiles() -> None:
    statistics, state_values = load_stats()
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), sharex=True, constrained_layout=False)
    for position, (ax, seed) in enumerate(zip(axes.ravel(), SEED_ORDER, strict=True)):
        draw_seed_axis(ax, seed, state_values, statistics, show_legend=(position == 1))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.12, top=0.87, wspace=0.42, hspace=0.48)
    save_figure(fig, "i_high_gamma_seed_statistics")

    for seed in SEED_ORDER:
        fig, ax = plt.subplots(figsize=(3.5, 3.25), constrained_layout=True)
        draw_seed_axis(ax, seed, state_values, statistics)
        save_figure(fig, f"i_seed_{DISPLAY_CHANNELS[seed]}")


def main() -> None:
    set_style()
    plot_f_contact_bout_density()
    plot_g_representative_trajectory()
    plot_h_high_gamma_matrix()
    plot_i_seed_profiles()
    print(f"Saved standalone figures under {FIGURE_DIR}")
    from paper_panels import export_paper_panels

    export_paper_panels()


if __name__ == "__main__":
    main()
