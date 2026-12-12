"""Reduce a standard SLEAP analysis CSV to only points needed for smoothing.

The exported table contains no model, training, or SLEAP project information.
Duplicate rows per frame are resolved using the exact final-analysis rule:
most finite x/y coordinates first, then greatest instance score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BODY_FIELDS = {
    "body1_x": "body1.x",
    "body1_y": "body1.y",
    "body1_score": "body1.score",
    "body2_x": "body2.x",
    "body2_y": "body2.y",
    "body2_score": "body2.score",
}


def compact_sleap_csv(source: Path) -> pd.DataFrame:
    frame = pd.read_csv(source)
    required = {"frame_idx", "instance.score", *BODY_FIELDS.values()}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"SLEAP CSV {source} is missing required columns: {missing}")
    coordinate_columns = [name for name in frame if name.endswith(".x") or name.endswith(".y")]
    frame["finite_coord_count"] = frame[coordinate_columns].notna().sum(axis=1)
    frame["_instance_score_sort"] = frame["instance.score"].fillna(-np.inf)
    selected = (
        frame.sort_values(["frame_idx", "finite_coord_count", "_instance_score_sort"])
        .drop_duplicates("frame_idx", keep="last")
        .sort_values("frame_idx")
    )
    output = selected[["frame_idx", "finite_coord_count", "instance.score", *BODY_FIELDS.values()]].copy()
    output = output.rename(columns={"instance.score": "instance_score", **{v: k for k, v in BODY_FIELDS.items()}})
    output["frame_idx"] = output["frame_idx"].astype(int)
    return output.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="SLEAP *.analysis.csv input")
    parser.add_argument("output_csv", type=Path, help="Compact portable point table")
    args = parser.parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)
    result = compact_sleap_csv(args.input_csv)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(result)} selected frames to {args.output_csv}")


if __name__ == "__main__":
    main()
