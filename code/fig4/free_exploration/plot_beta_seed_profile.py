"""Draw the approved free-exploration beta seed coherence panels.

The plot uses mouse-level values and frozen paired-test tables produced by the
main free-exploration pipeline. It does not recompute neural features or tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import configured_path, load_config


SEED_ORDER = ("M1", "S1", "V1", "M2", "S2", "V2")
STATES = ("still_low_displacement", "moving_locomotor")
BLUE = "#82B6E8"
ORANGE = "#F2A579"
FDR_ORANGE = "#D97918"
OUTPUT_STEM = "Fig4_e_free_beta_seed_profile"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pair_key(value: str) -> frozenset[str]:
    channels = value.split("-")
    if len(channels) != 2 or channels[0] == channels[1]:
        raise ValueError(f"Invalid channel-pair identifier: {value!r}")
    return frozenset(channels)


def load_tables(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    derived = configured_path(config, "derived_root")
    values_path = derived / "mouse_state_coherence.csv"
    stats_path = derived / "coh_group_statistics.csv"
    if not values_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            "Run run_reproduction.py first; the beta seed plot needs its derived tables."
        )

    values = pd.read_csv(values_path)
    stats = pd.read_csv(stats_path)
    value_columns = {"mouse_id", "channel_pair", "band", "state", "coherence_raw"}
    stats_columns = {"channel_pair", "band", "p_uncorrected", "q_bh_within_band"}
    if missing := value_columns.difference(values.columns):
        raise ValueError(f"Mouse coherence table lacks columns: {sorted(missing)}")
    if missing := stats_columns.difference(stats.columns):
        raise ValueError(f"Group statistics table lacks columns: {sorted(missing)}")

    values = values.loc[values["band"].eq("beta")].copy()
    stats = stats.loc[stats["band"].eq("beta")].copy()
    display_cfg = config["figure"]
    channels = list(display_cfg["channel_order"])
    display_names = list(display_cfg["channel_display_names"])
    if len(channels) != 6 or len(display_names) != len(channels):
        raise ValueError("Expected six aligned internal and display channel names.")
    display = dict(zip(channels, display_names, strict=True))

    mice = sorted(values["mouse_id"].astype(str).unique())
    if len(mice) != 4:
        raise ValueError(f"Expected four analyzed mice for this panel; found {mice}.")
    if values.duplicated(["mouse_id", "channel_pair", "state"]).any():
        raise ValueError("Mouse-level beta values are not unique by pair and state.")
    if stats["channel_pair"].map(_pair_key).duplicated().any() or len(stats) != 15:
        raise ValueError("Expected exactly 15 unique beta channel-pair tests.")
    if set(values["state"].unique()) != set(STATES):
        raise ValueError(f"Expected beta state values {STATES}.")
    return values, stats, display


def _make_figure(values: pd.DataFrame, stats: pd.DataFrame,
                 display: dict[str, str], *, no_text: bool) -> plt.Figure:
    value_lookup: dict[frozenset[str], dict[tuple[str, str], float]] = {}
    for row in values.itertuples(index=False):
        pair = _pair_key(str(row.channel_pair))
        value_lookup.setdefault(pair, {})[(str(row.mouse_id), str(row.state))] = float(row.coherence_raw)
    test_lookup = {
        _pair_key(str(row.channel_pair)): (float(row.p_uncorrected), float(row.q_bh_within_band))
        for row in stats.itertuples(index=False)
    }

    mice = sorted(values["mouse_id"].astype(str).unique())
    channels = list(display)
    expected_pairs = {
        frozenset((channels[i], channels[j]))
        for i in range(len(channels))
        for j in range(i + 1, len(channels))
    }
    if set(value_lookup) != expected_pairs or set(test_lookup) != expected_pairs:
        raise ValueError("Beta values/tests do not cover the same 15 channel pairs.")
    if any((mouse, state) not in value_lookup[pair]
           for pair in expected_pairs for mouse in mice for state in STATES):
        raise ValueError("At least one mouse/pair/state beta value is missing.")

    with plt.rc_context({
        "font.family": "Arial", "font.size": 8.0, "axes.labelsize": 10.0,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.linewidth": 0.65, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    }):
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 5.75), constrained_layout=False)
        for ax, seed in zip(axes.flat, SEED_ORDER, strict=True):
            targets = [channel for channel in display if channel != seed]
            for y, target in enumerate(targets):
                pair = frozenset((seed, target))
                pair_data = value_lookup[pair]
                for state, color, offset in (
                    (STATES[0], BLUE, -0.12),
                    (STATES[1], ORANGE, 0.12),
                ):
                    observations = np.asarray(
                        [pair_data[(mouse, state)] for mouse in mice], dtype=float
                    )
                    center = y + offset
                    jitter = np.linspace(-0.035, 0.035, len(observations))
                    ax.scatter(observations, center + jitter, s=23, color=color,
                               alpha=0.60, edgecolor="white", linewidth=0.35, zorder=3)
                    q25, median, q75 = np.quantile(observations, [0.25, 0.50, 0.75])
                    ax.hlines(center, q25, q75, color=color, lw=2.2, zorder=4)
                    ax.vlines([q25, median, q75], center - 0.045, center + 0.045,
                              color=color, lw=1.7, zorder=4)

                p_value, q_value = test_lookup[pair]
                if not no_text:
                    if np.isfinite(q_value) and q_value < 0.05:
                        star_color, star_size = FDR_ORANGE, 16
                    elif np.isfinite(p_value) and p_value < 0.05:
                        star_color, star_size = "#222222", 14
                    else:
                        continue
                    ax.text(1.025, y, "*", color=star_color, fontsize=star_size,
                            fontweight="bold", va="center", ha="left", clip_on=False)

            ax.set_xlim(0, 1.10)
            ax.set_ylim(len(targets) - 0.45, -0.55)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks(range(len(targets)),
                          [display[channel] if not no_text else "" for channel in targets])
            ax.set_title(display[seed] if not no_text else "", fontsize=11, pad=5)
            ax.tick_params(axis="both", labelsize=8.5, length=2.0, pad=2.5)
            ax.grid(axis="x", color="#E5E8EA", lw=0.55, zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_linewidth(0.65)
            if not no_text:
                ax.set_xlabel("Coherence")

        if not no_text:
            legend = [
                Line2D([0], [0], color=BLUE, marker="o", lw=1.5, markersize=4.5,
                       label="Still"),
                Line2D([0], [0], color=ORANGE, marker="o", lw=1.5, markersize=4.5,
                       label="Moving"),
                Line2D([0], [0], color="#222222", marker="*", lw=0, markersize=14,
                       label="Nominal p < 0.05"),
                Line2D([0], [0], color=FDR_ORANGE, marker="*", lw=0, markersize=16,
                       label="BH-FDR q < 0.05"),
            ]
            fig.legend(handles=legend, frameon=False, ncol=4, loc="upper center",
                       bbox_to_anchor=(0.5, 0.995), columnspacing=1.25,
                       handletextpad=0.45, handlelength=1.2, fontsize=9.5)
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.12, top=0.83,
                            wspace=0.25, hspace=0.40)
    return fig


def export(config_path: str | Path = "config.yaml", output: str | Path | None = None) -> Path:
    config = load_config(config_path)
    values, stats, display = load_tables(config)
    destination = Path(output) if output is not None else (
        configured_path(config, "figures_root") / "seed_profile_panels"
    )
    if not destination.is_absolute():
        destination = (Path.cwd() / destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    files = []
    for no_text, suffix in ((False, ""), (True, "_no_text")):
        fig = _make_figure(values, stats, display, no_text=no_text)
        stem = f"{OUTPUT_STEM}{suffix}"
        with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42,
                             "ps.fonttype": 42, "savefig.facecolor": "white"}):
            for extension in ("png", "svg"):
                path = destination / f"{stem}.{extension}"
                kwargs = {"facecolor": "white", "bbox_inches": None, "pad_inches": 0}
                if extension == "png":
                    kwargs["dpi"] = 600
                fig.savefig(path, **kwargs)
                files.append(path)
        plt.close(fig)

    derived = configured_path(config, "derived_root")
    metadata = {
        "figure": OUTPUT_STEM,
        "band": "beta",
        "mouse_count": int(values["mouse_id"].nunique()),
        "channel_pair_tests": int(stats["channel_pair"].nunique()),
        "display_order": [display[channel] for channel in SEED_ORDER],
        "statistics": "paired mouse-level tests from coh_group_statistics.csv; stars show nominal p or within-band BH-FDR q < 0.05",
        "inputs": {
            path.name: {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in (derived / "mouse_state_coherence.csv", derived / "coh_group_statistics.csv")
        },
        "outputs": [path.name for path in files],
    }
    (destination / "export_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Exported beta seed panels to {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    export(args.config, args.output)


if __name__ == "__main__":
    main()
