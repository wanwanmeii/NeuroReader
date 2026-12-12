from __future__ import annotations

import math

import pandas as pd

from utils.online_event_eval import EVENT_COLUMNS, taes_counts


def _events(*rows: tuple[str, float, float]) -> pd.DataFrame:
    records = []
    event_counts: dict[str, int] = {}
    for source, start, end in rows:
        event_index = event_counts.get(source, 0)
        event_counts[source] = event_index + 1
        records.append(
            {
                "source_npy": source,
                "event_index": event_index,
                "event_start_s": float(start),
                "event_end_s": float(end),
                "event_duration_s": float(end - start),
                "n_bins": int(round(end - start)),
            }
        )
    return pd.DataFrame(records, columns=EVENT_COLUMNS)


def test_unmatched_hypothesis_is_absolute_false_alarm() -> None:
    counts = taes_counts(_events(), _events(("a.npy", 20.0, 25.0)))
    assert counts["taes_hit"] == 0.0
    assert counts["taes_miss"] == 0.0
    assert counts["taes_false_alarm"] == 1.0


def test_unmatched_reference_is_absolute_miss() -> None:
    counts = taes_counts(_events(("a.npy", 20.0, 25.0)), _events())
    assert counts["taes_hit"] == 0.0
    assert counts["taes_miss"] == 1.0
    assert counts["taes_false_alarm"] == 0.0


def test_perfect_match() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 20.0)),
        _events(("a.npy", 10.0, 20.0)),
    )
    assert counts["taes_hit"] == 1.0
    assert counts["taes_miss"] == 0.0
    assert counts["taes_false_alarm"] == 0.0


def test_partial_overlap_uses_reference_duration() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 20.0)),
        _events(("a.npy", 5.0, 15.0)),
    )
    assert math.isclose(counts["taes_hit"], 0.5)
    assert math.isclose(counts["taes_miss"], 0.5)
    assert math.isclose(counts["taes_false_alarm"], 0.5)


def test_one_reference_multiple_hypotheses_accumulates_partial_credit() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 20.0)),
        _events(("a.npy", 10.0, 14.0), ("a.npy", 16.0, 20.0)),
    )
    assert math.isclose(counts["taes_hit"], 0.8)
    assert math.isclose(counts["taes_miss"], 0.2)
    assert counts["taes_false_alarm"] == 0.0


def test_one_hypothesis_multiple_references_counts_later_references_as_misses() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 15.0), ("a.npy", 20.0, 25.0)),
        _events(("a.npy", 10.0, 25.0)),
    )
    assert counts["taes_hit"] == 1.0
    assert counts["taes_miss"] == 1.0
    assert counts["taes_false_alarm"] == 1.0


def test_sources_are_isolated() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 20.0)),
        _events(("b.npy", 10.0, 20.0)),
    )
    assert counts["taes_hit"] == 0.0
    assert counts["taes_miss"] == 1.0
    assert counts["taes_false_alarm"] == 1.0


def test_correct_event_plus_unrelated_event_reduces_precision() -> None:
    counts = taes_counts(
        _events(("a.npy", 10.0, 20.0)),
        _events(("a.npy", 10.0, 20.0), ("a.npy", 30.0, 35.0)),
    )
    precision = counts["taes_hit"] / (
        counts["taes_hit"] + counts["taes_false_alarm"]
    )
    assert counts["taes_false_alarm"] == 1.0
    assert precision == 0.5
