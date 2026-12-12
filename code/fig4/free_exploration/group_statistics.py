"""Mouse-level paired inference and within-band BH-FDR adjustment."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """BH adjusted p-values, leaving missing tests missing."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    finite = np.isfinite(p_values)
    if not finite.any():
        return adjusted
    selected = p_values[finite]
    order = np.argsort(selected)
    ranked = selected[order]
    m = len(ranked)
    corrected_sorted = ranked * m / np.arange(1, m + 1)
    corrected_sorted = np.minimum.accumulate(corrected_sorted[::-1])[::-1]
    corrected_sorted = np.clip(corrected_sorted, 0.0, 1.0)
    corrected = np.empty_like(corrected_sorted)
    corrected[order] = corrected_sorted
    adjusted[finite] = corrected
    return adjusted


def mouse_level_values(session_values: pd.DataFrame) -> pd.DataFrame:
    """Average sessions within each mouse/state before paired group tests."""
    return (
        session_values.groupby(["mouse_id", "channel_pair", "band", "state"], as_index=False)
        .agg(coherence_raw=("coherence_raw", "mean"), coherence_z=("coherence_z", "mean"))
    )


def calculate_group_statistics(session_values: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mouse_values = mouse_level_values(session_values)
    rows = []
    for (pair, band), group in mouse_values.groupby(["channel_pair", "band"], sort=True):
        z = group.pivot(index="mouse_id", columns="state", values="coherence_z")
        raw = group.pivot(index="mouse_id", columns="state", values="coherence_raw")
        if {"still_low_displacement", "moving_locomotor"}.issubset(z.columns):
            paired = z[["still_low_displacement", "moving_locomotor"]].dropna()
            raw_paired = raw.reindex(paired.index)[["still_low_displacement", "moving_locomotor"]].dropna()
        else:
            paired = pd.DataFrame(columns=["still_low_displacement", "moving_locomotor"])
            raw_paired = pd.DataFrame(columns=["still_low_displacement", "moving_locomotor"])

        if len(paired) >= 2:
            differences = paired["moving_locomotor"] - paired["still_low_displacement"]
            t_value, p_value = stats.ttest_rel(
                paired["moving_locomotor"], paired["still_low_displacement"], alternative="two-sided"
            )
            sd = float(differences.std(ddof=1))
            effect = float(differences.mean() / sd) if sd > 0 else math.nan
            raw_difference = raw_paired["moving_locomotor"] - raw_paired["still_low_displacement"]
        else:
            differences = pd.Series(dtype=float)
            raw_difference = pd.Series(dtype=float)
            t_value, p_value, effect = math.nan, math.nan, math.nan

        rows.append({
            "channel_pair": pair,
            "band": band,
            "n_mice": int(len(paired)),
            "mean_diff_z": float(differences.mean()) if len(differences) else math.nan,
            "mean_diff_raw": float(raw_difference.mean()) if len(raw_difference) else math.nan,
            "paired_t": float(t_value) if np.isfinite(t_value) else math.nan,
            "p_uncorrected": float(p_value) if np.isfinite(p_value) else math.nan,
            "paired_effect_size_dz": effect,
            "direction_consistency_fraction": float((differences > 0).mean()) if len(differences) else math.nan,
            "mice": "|".join(paired.index.astype(str)),
        })

    results = pd.DataFrame(rows)
    results["q_bh_within_band"] = np.nan
    for _band, indexes in results.groupby("band").groups.items():
        results.loc[indexes, "q_bh_within_band"] = benjamini_hochberg(
            results.loc[indexes, "p_uncorrected"].to_numpy(float)
        )
    alpha = 0.05
    results["significance_label"] = np.where(
        results["q_bh_within_band"] < alpha,
        "within-band FDR-significant",
        np.where(results["p_uncorrected"] < alpha, "nominally significant", "not significant"),
    )
    return mouse_values, results

