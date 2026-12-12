"""Stage 3: aggregate overlapping windows into events and test at mouse level."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from common import FEATURE_DIR, PARAMS_PATH, ROOT, STAT_DIR, benjamini_hochberg, read_parameters, read_sessions, session_key, write_csv


META_COLUMNS = {
    "mouse", "session", "event_id", "window_id", "start_s", "end_s", "center_s",
    "label", "contact_frac", "nonsocial_frac", "valid_frac", "sample_start", "sample_stop",
}
PAIR_RE = re.compile(
    r"^coh_(?P<band>delta|theta|alpha|beta|low_gamma|high_gamma|high_frequency)_"
    r"(?P<source>V1|S1|M1|M2|S2|V2)__(?P<target>V1|S1|M1|M2|S2|V2)$"
)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        if column in META_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[column]) and PAIR_RE.match(str(column)):
            columns.append(column)
    return columns


def assign_events(features: pd.DataFrame, step_seconds: float, max_gap_steps: int) -> pd.DataFrame:
    if features.empty:
        return features.copy()
    frame = features.sort_values(["mouse", "session", "start_s"]).copy()
    event_ids = []
    current = -1
    previous_key = previous_label = None
    previous_start = None
    max_gap = step_seconds * max_gap_steps
    for row in frame.itertuples(index=False):
        key = (row.mouse, row.session)
        start = float(row.start_s)
        new_event = (
            key != previous_key
            or row.label != previous_label
            or previous_start is None
            or start - previous_start > max_gap + 1e-9
        )
        if new_event:
            current += 1
        event_ids.append(current)
        previous_key, previous_label, previous_start = key, row.label, start
    frame["event_id"] = event_ids
    return frame


def main() -> None:
    params = read_parameters()
    sessions = read_sessions()
    all_features = []
    for _, row in sessions.iterrows():
        path = FEATURE_DIR / f"{session_key(row)}_window_features.csv"
        data = pd.read_csv(path)
        if not data.empty:
            all_features.append(data)
    if not all_features:
        raise RuntimeError("No accepted EEG windows found; cannot run paired inference")

    features = pd.concat(all_features, ignore_index=True)
    columns = feature_columns(features)
    event_windows = assign_events(
        features,
        float(params["window_step_seconds"]),
        int(params["event_gap_max_steps"]),
    )
    group_keys = ["mouse", "session", "event_id", "label"]
    meta = event_windows.groupby(group_keys, as_index=False).agg(
        start_s=("start_s", "min"),
        end_s=("end_s", "max"),
        n_windows=("window_id", "count"),
        mean_contact_fraction=("contact_frac", "mean"),
        mean_nonsocial_fraction=("nonsocial_frac", "mean"),
        mean_valid_fraction=("valid_frac", "mean"),
    )
    values = event_windows.groupby(group_keys, as_index=False)[columns].mean(numeric_only=True)
    events = meta.merge(values, on=group_keys, validate="one_to_one")
    STAT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(events, STAT_DIR / "event_features.csv")

    events["subject"] = events["mouse"]
    subject_keys = ["subject", "label"]
    subject_counts = events.groupby(subject_keys, as_index=False).agg(
        n_events=("event_id", "nunique"),
        n_sessions=("session", "nunique"),
    )
    subject_means = events.groupby(subject_keys, as_index=False)[columns].mean(numeric_only=True)
    subjects = subject_counts.merge(subject_means, on=subject_keys, validate="one_to_one")
    write_csv(subjects, STAT_DIR / "subject_state_values_wide.csv")
    long_subjects = subjects.melt(
        id_vars=["subject", "label", "n_events", "n_sessions"],
        value_vars=columns,
        var_name="feature",
        value_name="value",
    )
    write_csv(long_subjects, STAT_DIR / "subject_state_values.csv")

    paired_rows = []
    for feature in columns:
        pair_match = PAIR_RE.match(feature)
        if pair_match is None:
            continue
        wide = subjects.pivot(index="subject", columns="label", values=feature)
        if "contact" not in wide or "nonsocial" not in wide:
            continue
        paired = wide[["contact", "nonsocial"]].dropna()
        if len(paired) < 2:
            continue
        difference = paired["contact"].to_numpy(float) - paired["nonsocial"].to_numpy(float)
        test = stats.ttest_1samp(difference, popmean=0.0, alternative="two-sided")
        paired_rows.append(
            {
                "feature": feature,
                "band": pair_match.group("band"),
                "source": pair_match.group("source"),
                "target": pair_match.group("target"),
                "n_mice": int(len(paired)),
                "mean_contact": float(paired["contact"].mean()),
                "mean_nonsocial": float(paired["nonsocial"].mean()),
                "mean_difference_contact_minus_nonsocial": float(difference.mean()),
                "t_statistic": float(test.statistic),
                "p_two_sided": float(test.pvalue),
                "test": "two-sided one-sample t-test on mouse-level contact minus nonsocial values",
            }
        )
    paired_stats = pd.DataFrame(paired_rows)
    paired_stats["q_bh_within_band"] = np.nan
    for _, indices in paired_stats.groupby("band").groups.items():
        paired_stats.loc[list(indices), "q_bh_within_band"] = benjamini_hochberg(
            paired_stats.loc[list(indices), "p_two_sided"].to_numpy(float)
        )
    paired_stats["nominal_significant_p_lt_0_05"] = paired_stats["p_two_sided"] < 0.05
    paired_stats["fdr_significant_q_lt_0_05"] = paired_stats["q_bh_within_band"] < 0.05
    write_csv(paired_stats, STAT_DIR / "paired_statistics.csv")

    per_subject_pairs = []
    for feature in columns:
        pair_match = PAIR_RE.match(feature)
        if pair_match is None:
            continue
        wide = subjects.pivot(index="subject", columns="label", values=feature)
        if "contact" not in wide or "nonsocial" not in wide:
            continue
        paired = wide[["contact", "nonsocial"]].dropna()
        for subject, pair in paired.iterrows():
            per_subject_pairs.append(
                {
                    "subject": subject,
                    "feature": feature,
                    "band": pair_match.group("band"),
                    "source": pair_match.group("source"),
                    "target": pair_match.group("target"),
                    "contact": float(pair["contact"]),
                    "nonsocial": float(pair["nonsocial"]),
                    "difference_contact_minus_nonsocial": float(pair["contact"] - pair["nonsocial"]),
                }
            )
    write_csv(pd.DataFrame(per_subject_pairs), STAT_DIR / "paired_mouse_values.csv")

    summary = {
        "n_sessions_in_manifest": int(len(sessions)),
        "n_mice_in_manifest": int(sessions["mouse"].nunique()),
        "n_feature_windows": int(len(features)),
        "n_events": int(len(events)),
        "n_mice_with_paired_contact_nonsocial": int(
            subjects.groupby("subject")["label"].nunique().eq(2).sum()
        ),
        "window_to_event": "Same label within mouse and session; successive accepted window starts separated by no more than 2 x step (0.5 s) are one event. Average feature windows within each event.",
        "event_to_mouse": "Average event values within each mouse and state across its sessions; events are equally weighted.",
        "test": "Two-sided one-sample t-test of mouse-level contact-minus-nonsocial differences against zero.",
        "fdr": "Benjamini-Hochberg separately within each frequency band across the 15 unique channel pairs.",
    }
    (STAT_DIR / "statistics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Saved statistics: {len(events)} events, "
        f"{summary['n_mice_with_paired_contact_nonsocial']} mice with paired states, "
        f"{len(paired_stats)} band-pair tests."
    )


if __name__ == "__main__":
    main()
