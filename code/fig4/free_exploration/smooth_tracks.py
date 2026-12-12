"""Recreate approved SLEAP body-center smoothing and arena-calibrated speed."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from common import DATA_ROOT, PACKAGE_ROOT, configured_path, data_path, load_arena_registry, read_manifest


def _odd_frames(seconds: float, fps: float, minimum: int = 3) -> int:
    count = max(minimum, int(round(seconds * fps)))
    return count + 1 if count % 2 == 0 else count


def _homography(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Solve the same four-corner projective transform as the analysis code."""
    rows = []
    for (x, y), (u, v) in zip(source_xy, target_xy, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vectors = np.linalg.svd(np.asarray(rows, dtype=float))
    transform = vectors[-1].reshape(3, 3)
    if abs(transform[2, 2]) > 1e-9:
        transform = transform / transform[2, 2]
    return transform


def _apply_homography(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    xy1 = np.column_stack([points, np.ones(len(points), dtype=float)])
    projected = xy1 @ transform.T
    denominator = projected[:, 2:3]
    return projected[:, :2] / np.where(np.abs(denominator) > 1e-9, denominator, np.nan)


def _smooth_coordinate(values: np.ndarray, protocol: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fps = float(protocol["fps"])
    median_n = _odd_frames(float(protocol["rolling_median_seconds"]), fps)
    sg_n = _odd_frames(
        float(protocol["savitzky_golay_seconds"]),
        fps,
        minimum=int(protocol["savitzky_golay_polyorder"]) + 2,
    )
    polyorder = int(protocol["savitzky_golay_polyorder"])
    if sg_n <= polyorder:
        sg_n = polyorder + 3
        if sg_n % 2 == 0:
            sg_n += 1
    max_gap = int(round(float(protocol["interpolation_max_gap_seconds"]) * fps))

    median = pd.Series(values).rolling(median_n, center=True, min_periods=2).median().to_numpy(float)
    interpolated = pd.Series(median).interpolate(
        method="linear", limit=max_gap, limit_area="inside"
    ).to_numpy(float)
    sg_input = pd.Series(interpolated).ffill().bfill().to_numpy(float)
    if np.isfinite(sg_input).sum() < sg_n:
        smoothed = interpolated.copy()
    else:
        smoothed = savgol_filter(sg_input, window_length=sg_n, polyorder=polyorder, mode="nearest")
        smoothed[~np.isfinite(interpolated)] = np.nan
    return median, interpolated, smoothed


def smooth_one(source_csv: Path, mouse_id: str, session_id: str, setup_id: str,
               registry: dict[str, Any], protocol: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(source_csv)
    required = {
        "frame_idx", "body1_x", "body1_y", "body1_score", "body2_x", "body2_y", "body2_score"
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Compact pose file {source_csv} lacks columns: {missing}")
    setup = registry.get(setup_id)
    if setup is None:
        raise KeyError(f"Arena setup {setup_id!r} is not in the bundled registry")

    x_nodes = np.vstack([frame["body1_x"].to_numpy(float), frame["body2_x"].to_numpy(float)])
    y_nodes = np.vstack([frame["body1_y"].to_numpy(float), frame["body2_y"].to_numpy(float)])
    scores = np.vstack([frame["body1_score"].to_numpy(float), frame["body2_score"].to_numpy(float)])
    good = np.isfinite(scores) & (scores >= float(protocol["score_threshold"]))
    x_nodes[~good] = np.nan
    y_nodes[~good] = np.nan
    def nanmean_by_frame(values: np.ndarray) -> np.ndarray:
        finite_values = ~np.isnan(values)
        counts = finite_values.sum(axis=0)
        sums = np.nansum(values, axis=0)
        return np.divide(sums, counts, out=np.full(values.shape[1], np.nan), where=counts > 0)

    x_raw = nanmean_by_frame(x_nodes)
    y_raw = nanmean_by_frame(y_nodes)

    x_median, x_interp, x_sg = _smooth_coordinate(x_raw, protocol)
    y_median, y_interp, y_sg = _smooth_coordinate(y_raw, protocol)
    pixel_corners = np.asarray(setup["pixel_corners"], dtype=float)
    physical_corners = np.asarray(setup["physical_corners_cm"], dtype=float)
    transform = _homography(pixel_corners, physical_corners)

    coords = {
        "raw": _apply_homography(np.column_stack([x_raw, y_raw]), transform),
        "median": _apply_homography(np.column_stack([x_median, y_median]), transform),
        "savgol": _apply_homography(np.column_stack([x_sg, y_sg]), transform),
    }
    fps = float(protocol["fps"])
    speed = np.hypot(np.diff(coords["savgol"][:, 0], prepend=np.nan),
                     np.diff(coords["savgol"][:, 1], prepend=np.nan)) * fps
    speed[(speed < 0) | (speed > float(protocol["maximum_valid_speed_cm_s"]))] = np.nan

    return pd.DataFrame({
        "mouse_id": mouse_id,
        "session_id": session_id,
        "frame_idx": frame["frame_idx"].astype(int),
        "time_s": frame["frame_idx"].to_numpy(float) / fps,
        "body1_score": scores[0],
        "body2_score": scores[1],
        "n_good_body_nodes": good.sum(axis=0),
        "x_raw_px": x_raw,
        "y_raw_px": y_raw,
        "x_median_px": x_median,
        "y_median_px": y_median,
        "x_interpolated_px": x_interp,
        "y_interpolated_px": y_interp,
        "x_savgol_px": x_sg,
        "y_savgol_px": y_sg,
        "x_raw_cm": coords["raw"][:, 0],
        "y_raw_cm": coords["raw"][:, 1],
        "x_median_cm": coords["median"][:, 0],
        "y_median_cm": coords["median"][:, 1],
        "x_savgol_cm": coords["savgol"][:, 0],
        "y_savgol_cm": coords["savgol"][:, 1],
        "speed_savgol_cm_s": speed,
    })


def smooth_all(config: dict[str, Any]) -> pd.DataFrame:
    manifest = read_manifest(config)
    registry = load_arena_registry(config)
    output_root = configured_path(config, "derived_root") / "smoothed_tracks"
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for row in manifest.itertuples(index=False):
        source = data_path(row.pose_path)
        if not source.is_file():
            raise FileNotFoundError(f"Required compact pose input is missing: {source}")
        table = smooth_one(source, row.mouse_id, row.session_id, row.arena_setup_id, registry, config["protocol"])
        target = output_root / f"{row.session_id}.csv"
        table.to_csv(target, index=False)
        summaries.append({
            "mouse_id": row.mouse_id,
            "session_id": row.session_id,
            "record_type": row.record_type,
            "arena_setup_id": row.arena_setup_id,
            "n_frames": len(table),
            "valid_speed_frames": int(table["speed_savgol_cm_s"].notna().sum()),
            "median_speed_cm_s": float(table["speed_savgol_cm_s"].median()),
            "pose_file": target.relative_to(PACKAGE_ROOT).as_posix(),
        })
        print(f"[smooth] {row.session_id}: {len(table)} frames", flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_root / "smoothing_summary.csv", index=False)
    return summary

