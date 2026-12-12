"""Export approved social Fig. 4 assets without free-exploration dependencies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator
from PIL import Image

from common import (
    ARENA_PATH,
    BEHAVIOR_DIR,
    CHANNELS,
    CODE_ROOT,
    RESULT_ROOT,
    ROOT,
    STAT_DIR,
    WINDOW_DIR,
    nanmean_no_warning,
    read_parameters,
    read_sessions,
    session_key,
    sha256_file,
)


OUT = RESULT_ROOT / "individual_panels"
PHOTO = ROOT / "data/fig4/social/figure_assets/social_photo_0917.png"
DISPLAY = dict(zip(CHANNELS, ("V(L)", "S(L)", "M(L)", "M(R)", "S(R)", "V(R)"), strict=True))
BLUE = "#82B6E8"
ORANGE = "#F2A579"
RED = "#D94A3A"
FDR_ORANGE = "#D97918"
MATRIX_STAR_PT = 17.0
SEED_STAR_PT = 10.0
FORMATS = ("png", "svg", "pdf", "tif")
STEMS = (
    "Fig4_f_contact_bout_duration_density",
    "Fig4_g_social_tracks_and_contact",
    "Fig4_g_shared_legend",
    "Fig4_h_high_gamma_social_coherence_matrix",
    "Fig4_h_shared_colorbar",
    *[f"Fig4_i_seed_{channel.lower()}_coherence" for channel in CHANNELS],
    "Fig4_i_shared_legend",
)


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.0, "axes.labelsize": 10.0,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
        "axes.linewidth": 0.65, "xtick.major.width": 0.65,
        "ytick.major.width": 0.65, "axes.spines.top": True,
        "axes.spines.right": True, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def pale_cmap() -> LinearSegmentedColormap:
    colors = plt.get_cmap("coolwarm")(np.linspace(0, 1, 256))
    colors[:, :3] = colors[:, :3] * 0.56 + 0.44
    return LinearSegmentedColormap.from_list("paper_pale_coolwarm", colors)


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", length=2.0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def new_axis(figsize: tuple[float, float], margins: tuple[float, float, float, float]):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)
    left, right, bottom, top = margins
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return fig, ax


def load_data() -> dict:
    representative = read_parameters()["representative_trajectory"]
    sessions = read_sessions()
    selected = sessions.loc[
        sessions["mouse"].eq(representative["mouse"])
        & sessions["session"].eq(representative["session"])
    ]
    if len(selected) != 1:
        raise ValueError("Expected exactly one representative social session")
    row = selected.iloc[0]
    key = session_key(row)
    paths = {
        "bouts": BEHAVIOR_DIR / "contact_bouts.csv",
        "social_stats": STAT_DIR / "paired_statistics.csv",
        "subject_values": STAT_DIR / "subject_state_values.csv",
        "frames": BEHAVIOR_DIR / f"{key}_frames.csv",
        "windows": WINDOW_DIR / f"{key}_windows.csv",
    }
    data = {name: pd.read_csv(path) for name, path in paths.items()}
    registry = json.loads(ARENA_PATH.read_text(encoding="utf-8"))
    data.update(social_row=row, arena=registry["camera_setups"][str(row["arena_setup_id"])])
    data["source_paths"] = [*paths.values(), ARENA_PATH, PHOTO,
                            Path(__file__).parent / "config" / "parameters.json",
                            Path(__file__).parent / "config" / "sessions.csv"]
    if not PHOTO.is_file():
        raise FileNotFoundError(f"Missing approved social photo: {PHOTO}")
    return data


def density_values(durations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    durations = np.asarray(durations, float)
    durations = durations[np.isfinite(durations)]
    if not len(durations):
        raise ValueError("No finite contact bout durations")
    bins = np.arange(0.0, 3.2 + 0.03334, 1 / 30)
    counts, edges = np.histogram(durations, bins=bins)
    return edges, counts / (len(durations) * np.diff(edges))


def draw_bout_density(ax: plt.Axes, bouts: pd.DataFrame) -> None:
    edges, density = density_values(bouts["duration_s"].to_numpy(float))
    ax.bar(edges[:-1], density, width=np.diff(edges), align="edge", color=ORANGE,
           edgecolor="#D9782D", alpha=0.53, linewidth=0.28)
    ax.set(xlim=(0, 3.2), xlabel="Contact bout duration (s)", ylabel="Probability density")
    style_axis(ax)


def contact_locations(frames: pd.DataFrame, windows: pd.DataFrame, fps: float) -> np.ndarray:
    indices = frames["frame_idx"].to_numpy(int)
    if not len(indices):
        return np.empty((0, 2))
    points = []
    for center_s in windows.loc[windows["label"].eq("contact"), "center_s"]:
        nearest = int(np.argmin(np.abs(indices - float(center_s) * fps)))
        xy = np.asarray([[frames.iloc[nearest][f"raw_t{i}_center_x_cm"],
                          frames.iloc[nearest][f"raw_t{i}_center_y_cm"]] for i in (0, 1)], float)
        center = nanmean_no_warning(xy, axis=0)
        if np.isfinite(center).all():
            points.append(center)
    return np.asarray(points, float).reshape(-1, 2)


def draw_social_tracks(ax: plt.Axes, data: dict) -> None:
    frames, arena = data["frames"], data["arena"]
    width, height = float(arena["width_cm"]), float(arena["height_cm"])
    for idx, color, name in ((0, BLUE, "Mouse A"), (1, ORANGE, "Mouse B")):
        ax.plot(frames[f"raw_t{idx}_center_x_cm"], frames[f"raw_t{idx}_center_y_cm"],
                color=color, lw=0.45, alpha=0.60, label=name, rasterized=True)
    xy = contact_locations(frames, data["windows"], float(data["social_row"]["video_fps_hz"]))
    if len(xy):
        ax.scatter(xy[:, 0], xy[:, 1], s=4, color=RED, alpha=0.68, label="Contact", zorder=4)
    ax.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color="#202020", lw=0.75, zorder=1)
    ax.set(xlim=(-2, width + 2), ylim=(-2, height + 2))
    ax.set_aspect("equal", adjustable="box")
    bar_start = 1.015
    bar_end = bar_start + 10.0 / (width + 4.0)
    ax.plot([bar_start, bar_end], [0.055, 0.055], transform=ax.transAxes,
            color="#111111", lw=1.6, clip_on=False)
    ax.text((bar_start + bar_end) / 2, 0.075, "10 cm", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.0, clip_on=False)
    style_axis(ax)


def significance_color(p: float, q: float) -> str | None:
    if np.isfinite(q) and q < 0.05:
        return FDR_ORANGE
    if np.isfinite(p) and p < 0.05:
        return "#222222"
    return None


def matrix_arrays(stats: pd.DataFrame) -> tuple[np.ndarray, dict, float]:
    selected = stats.loc[stats["band"].eq("high_gamma")]
    matrix = np.full((6, 6), np.nan)
    lookup = {}
    index = {channel: i for i, channel in enumerate(CHANNELS)}
    for row in selected.itertuples(index=False):
        pair = tuple(sorted((row.source, row.target)))
        if row.source == row.target or pair in lookup:
            raise ValueError(f"Duplicated or diagonal high-gamma pair: {pair}")
        i, j = index[row.source], index[row.target]
        matrix[i, j] = matrix[j, i] = float(row.mean_difference_contact_minus_nonsocial)
        lookup[pair] = (float(row.p_two_sided), float(row.q_bh_within_band))
    if len(lookup) != 15 or not np.isfinite(matrix[~np.eye(6, dtype=bool)]).all():
        raise ValueError("Expected all 15 finite, unique high-gamma channel pairs")
    return matrix, lookup, max(float(np.nanmax(np.abs(matrix))), 0.08)


def draw_social_matrix(ax: plt.Axes, stats: pd.DataFrame):
    matrix, lookup, limit = matrix_arrays(stats)
    image = ax.imshow(matrix, cmap=pale_cmap(), vmin=-limit, vmax=limit, interpolation="nearest")
    labels = [DISPLAY[channel] for channel in CHANNELS]
    ax.set_xticks(range(6), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(6), labels=labels)
    ax.tick_params(length=0, pad=1.5, labelsize=8.0)
    for i, source in enumerate(CHANNELS):
        for j, target in enumerate(CHANNELS):
            if i == j:
                continue
            color = significance_color(*lookup[tuple(sorted((source, target)))])
            if color:
                ax.text(j, i, "*", ha="center", va="center", color=color,
                        fontsize=MATRIX_STAR_PT, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    return image


def stable_jitter(seed: str, count: int) -> np.ndarray:
    integer = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little")
    return np.random.default_rng(integer).normal(0, 0.012, count)


def draw_seed_profile(ax: plt.Axes, seed: str, values: pd.DataFrame, stats: pd.DataFrame) -> None:
    _, lookup, _ = matrix_arrays(stats)
    targets = [channel for channel in CHANNELS if channel != seed]
    for y, target in enumerate(targets):
        feature = f"coh_high_gamma_{'__'.join(sorted((seed, target), key=CHANNELS.index))}"
        wide = values.loc[values["feature"].eq(feature)].pivot(index="subject", columns="label", values="value")
        for state, color, offset in (("nonsocial", BLUE, -0.09), ("contact", ORANGE, 0.09)):
            if state not in wide:
                continue
            observations = wide[state].dropna().to_numpy(float)
            if not len(observations):
                continue
            jitter = stable_jitter(f"{seed}:{target}:{state}", len(observations))
            ax.scatter(observations, y + offset + jitter, s=7, color=color,
                       alpha=0.62, edgecolor="none", zorder=3)
            q25, median, q75 = np.nanpercentile(observations, [25, 50, 75])
            ax.plot([q25, q75], [y + offset] * 2, color=color, lw=1.5,
                    solid_capstyle="round", zorder=4)
            ax.scatter([median], [y + offset], marker="|", s=62, color=color,
                       linewidth=1.5, zorder=5)
        color = significance_color(*lookup[tuple(sorted((seed, target)))])
        if color:
            ax.text(1.03, y, "*", color=color, fontsize=SEED_STAR_PT,
                    fontweight="bold", va="center", ha="left", clip_on=False)
    ax.set_xlim(0, 1.10)
    ax.set_ylim(-0.55, len(targets) - 0.45)
    ax.invert_yaxis()
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks(range(len(targets)), [DISPLAY[channel] for channel in targets])
    ax.tick_params(length=1.8, pad=3, labelsize=8.0)
    ax.grid(axis="x", color="#E5E8EA", lw=0.35, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def remove_all_but_numeric_ticks(fig: plt.Figure) -> None:
    numeric = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
    for ax in fig.axes:
        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        if ax.get_legend():
            for text in ax.get_legend().get_texts():
                text.set_text("")
        for artist in list(ax.texts):
            artist.remove()
        for axis in (ax.xaxis, ax.yaxis):
            ticks = axis.get_majorticklocs()
            current = [label.get_text().strip().replace("\N{MINUS SIGN}", "-") for label in axis.get_ticklabels()]
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(FixedFormatter([text if numeric.fullmatch(text) else "" for text in current]))
            axis.offsetText.set_text("")
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_text("")
    for artist in list(fig.texts):
        artist.remove()


def save_panel(fig: plt.Figure, output: Path, stem: str, formats: tuple[str, ...]) -> list[Path]:
    files = []
    for suffix in formats:
        path = output / f"{stem}.{suffix}"
        kwargs = {"dpi": 600, "facecolor": "white"}
        if suffix == "tif":
            # Raw TIFF avoids the local libtiff compression crash. No resizing.
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", **kwargs)
            buffer.seek(0)
            with Image.open(buffer) as image:
                image.convert("RGB").save(path, dpi=(600, 600), compression="raw")
        else:
            fig.savefig(path, **kwargs)
        files.append(path)
    return files


def save_pair(fig: plt.Figure, output: Path, stem: str, formats: tuple[str, ...], *, with_variants: bool) -> list[Path]:
    files = save_panel(fig, output, stem, formats)
    if with_variants:
        remove_all_but_numeric_ticks(fig)
        files.extend(save_panel(fig, output, f"{stem}_no_text", formats))
    plt.close(fig)
    return files


def write_audit(output: Path, data: dict, files: list[Path], formats: tuple[str, ...], with_variants: bool) -> None:
    _, lookup, limit = matrix_arrays(data["social_stats"])
    sources = []
    for path in data["source_paths"]:
        code_source = path.is_relative_to(CODE_ROOT)
        anchor = CODE_ROOT if code_source else ROOT
        sources.append({"root": "workflow_code" if code_source else "package",
                        "relative_path": path.relative_to(anchor).as_posix(),
                        "sha256": sha256_file(path)})
    summary = {
        "source_files": sources, "formats": list(formats), "dpi": 600, "with_variants": with_variants,
        "tiff_mode": "RGB", "tiff_compression": "raw (uncompressed, lossless)",
        "channel_order": [DISPLAY[channel] for channel in CHANNELS],
        "matrix_star_pt": MATRIX_STAR_PT, "seed_star_pt": SEED_STAR_PT,
        "symmetric_color_limits": [-limit, limit],
        "high_gamma_unique_pairs": len(lookup),
        "high_gamma_nominal_pairs": sum(p < 0.05 for p, q in lookup.values()),
        "high_gamma_fdr_pairs": sum(q < 0.05 for p, q in lookup.values()),
        "statistics_recomputed": False,
        "representative_session": str(data["social_row"]["session"]),
    }
    (output / "export_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "panel_sha256.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("relative_path", "size_bytes", "sha256"))
        for path in sorted(files):
            writer.writerow((path.name, path.stat().st_size, sha256_file(path)))


def export_paper_panels(output: Path = OUT, formats: tuple[str, ...] = FORMATS, *, with_variants: bool = True) -> Path:
    if not formats or len(set(formats)) != len(formats) or set(formats) - set(FORMATS):
        raise ValueError(f"Choose distinct formats from {FORMATS}")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = load_data()
    plot_data = output / 'plot_data'
    plot_data.mkdir(exist_ok=True)
    edges,density = density_values(data['bouts']['duration_s'].to_numpy(float))
    pd.DataFrame(dict(bin_left_s=edges[:-1],bin_right_s=edges[1:],density=density)).to_csv(plot_data/'contact_duration_density.csv',index=False)
    xy=contact_locations(data['frames'],data['windows'],float(data['social_row']['video_fps_hz']))
    pd.DataFrame(xy,columns=['x_cm','y_cm']).to_csv(plot_data/'contact_locations.csv',index=False)
    data['frames'][['frame_idx','time_s']+[f'raw_t{i}_center_{axis}_cm' for i in (0,1) for axis in ('x','y')]].to_csv(plot_data/'representative_tracks.csv',index=False)
    files = []
    # Isolate publication typography from the older, larger review panels.
    with plt.rc_context():
        set_style()
        photo = output / "Fig4_e_social_recording_photo.png"
        shutil.copy2(PHOTO, photo)
        files.append(photo)
        if "tif" in formats:
            photo_tif = output / "Fig4_e_social_recording_photo.tif"
            with Image.open(PHOTO) as image:
                image.convert("RGB").save(photo_tif, dpi=(600, 600), compression="raw")
            files.append(photo_tif)

        fig, ax = new_axis((2.05, 1.55), (0.20, 0.98, 0.25, 0.98))
        draw_bout_density(ax, data["bouts"])
        ax.set_xlabel("Contact bout duration (s)", fontsize=10.0, labelpad=4)
        ax.set_ylabel("Probability density", fontsize=10.0, labelpad=4)
        ax.tick_params(labelsize=8.0, pad=3)
        files.extend(save_pair(fig, output, STEMS[0], formats, with_variants=with_variants))

        fig, ax = new_axis((2.85, 2.15), (0.16, 0.78, 0.20, 0.85))
        draw_social_tracks(ax, data)
        ax.set_xlabel("X position (cm)", fontsize=10.0, labelpad=4)
        ax.set_ylabel("Y position (cm)", fontsize=10.0, labelpad=4)
        ax.tick_params(labelsize=8.0, pad=3)
        files.extend(save_pair(fig, output, STEMS[1], formats, with_variants=with_variants))

        fig, ax = plt.subplots(figsize=(2.50, 0.38), constrained_layout=False)
        ax.axis("off")
        handles = [Line2D([0], [0], color=BLUE, lw=1.3, label="Mouse A"),
                   Line2D([0], [0], color=ORANGE, lw=1.3, label="Mouse B"),
                   Line2D([0], [0], color=RED, marker="o", lw=0, markersize=3.0, label="Contact")]
        ax.legend(handles=handles, frameon=False, ncol=3, loc="center",
                  columnspacing=0.9, handlelength=1.0, fontsize=8.0)
        files.extend(save_pair(fig, output, STEMS[2], formats, with_variants=with_variants))

        fig, ax = new_axis((2.50, 2.30), (0.32, 0.98, 0.32, 0.96))
        draw_social_matrix(ax, data["social_stats"])
        ax.tick_params(axis="x", labelsize=8.0, pad=3)
        ax.tick_params(axis="y", labelsize=8.0, pad=3)
        files.extend(save_pair(fig, output, STEMS[3], formats, with_variants=with_variants))

        _, _, limit = matrix_arrays(data["social_stats"])
        fig = plt.figure(figsize=(1.15, 2.30), constrained_layout=False)
        ax = fig.add_axes([0.08, 0.06, 0.15, 0.92])
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(-limit, limit), cmap=pale_cmap()), cax=ax)
        colorbar.set_label("Contact \N{MINUS SIGN} non-contact", fontsize=10.0, labelpad=5)
        colorbar.ax.tick_params(labelsize=8.0, length=2.0, pad=2)
        files.extend(save_pair(fig, output, STEMS[4], formats, with_variants=with_variants))

        for seed in CHANNELS:
            fig, ax = new_axis((2.60, 1.75), (0.28, 0.92, 0.25, 0.88))
            draw_seed_profile(ax, seed, data["subject_values"], data["social_stats"])
            ax.set_xlabel("Coherence", fontsize=10.0, labelpad=4)
            ax.set_ylabel("Target electrode", fontsize=10.0, labelpad=4)
            ax.tick_params(axis="x", labelsize=8.0, pad=3)
            ax.tick_params(axis="y", labelsize=8.0, pad=3)
            files.extend(save_pair(fig, output, f"Fig4_i_seed_{seed.lower()}_coherence", formats, with_variants=with_variants))

        fig, ax = plt.subplots(figsize=(4.50, 0.38), constrained_layout=False)
        ax.axis("off")
        handles = [Line2D([0], [0], color=BLUE, marker="o", lw=1.4, markersize=3.0, label="Non-contact"),
                   Line2D([0], [0], color=ORANGE, marker="o", lw=1.4, markersize=3.0, label="Contact"),
                   Line2D([0], [0], color="#222222", marker="$*$", lw=0, markersize=5.0, label="Nominal p < 0.05")]
        high_gamma = data["social_stats"].loc[data["social_stats"]["band"].eq("high_gamma")]
        if high_gamma["q_bh_within_band"].lt(.05).any():
            handles.append(Line2D([0], [0], color=FDR_ORANGE, marker="$*$", lw=0,
                                  markersize=5.0, label="BH-FDR q < 0.05"))
        ax.legend(handles=handles, frameon=False, ncol=len(handles), loc="center", columnspacing=0.9,
                  handlelength=1.1, fontsize=8.0)
        files.extend(save_pair(fig, output, STEMS[-1], formats, with_variants=with_variants))
    write_audit(output, data, files, formats, with_variants)
    print(f"Exported {len(files)} approved social assets to {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    parser.add_argument("--text-only", action="store_true", help="Omit text-free layout variants.")
    args = parser.parse_args()
    export_paper_panels(args.output, tuple(args.formats), with_variants=not args.text_only)


if __name__ == "__main__":
    main()
