"""Arena geometry registry utilities for free-exploration analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib.path import Path as MplPath


EPS = 1e-9


def load_arena_registry(path: Path | str | None) -> dict[str, Any]:
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def save_arena_registry(path: Path | str, registry: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(registry, handle, sort_keys=False, allow_unicode=True)


def get_setup(registry: dict[str, Any], setup_id: str | None) -> dict[str, Any] | None:
    if not setup_id:
        return None
    if "camera_setups" in registry:
        return registry.get("camera_setups", {}).get(setup_id)
    value = registry.get(setup_id)
    return value if isinstance(value, dict) else None


def setup_for_session(registry: dict[str, Any], session_id: str) -> tuple[str | None, dict[str, Any] | None]:
    session_map = registry.get("session_to_setup", {}) or {}
    setup_id = session_map.get(session_id)
    if setup_id is None and "_session" in session_id:
        base_session_id = session_id.rsplit("_session", 1)[0]
        setup_id = session_map.get(base_session_id)
    setup = get_setup(registry, setup_id)
    return setup_id, setup


def homography_from_points(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Return 3x3 homography that maps source points to target points."""
    source_xy = np.asarray(source_xy, dtype=float)
    target_xy = np.asarray(target_xy, dtype=float)
    if source_xy.shape != target_xy.shape or source_xy.shape[0] < 4 or source_xy.shape[1] != 2:
        raise ValueError("Need at least four paired 2D points for homography")
    rows = []
    for (x, y), (u, v) in zip(source_xy, target_xy, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) > EPS:
        h = h / h[2, 2]
    return h


def apply_homography(points_xy: np.ndarray, h: np.ndarray) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=float)
    flat = points_xy.reshape(-1, 2)
    ones = np.ones((len(flat), 1), dtype=float)
    projected = np.concatenate([flat, ones], axis=1) @ h.T
    denom = projected[:, 2:3]
    out = projected[:, :2] / np.where(np.abs(denom) > EPS, denom, np.nan)
    return out.reshape(points_xy.shape)


def geometry_pixel_polygon(setup: dict[str, Any]) -> np.ndarray:
    if "arena_polygon_px" in setup and setup["arena_polygon_px"]:
        return np.asarray(setup["arena_polygon_px"], dtype=float)
    if "pixel_corners" in setup and setup["pixel_corners"]:
        return np.asarray(setup["pixel_corners"], dtype=float)
    raise ValueError("Arena setup has neither arena_polygon_px nor pixel_corners")


def geometry_physical_polygon_cm(setup: dict[str, Any]) -> np.ndarray | None:
    if "physical_corners_cm" in setup and setup["physical_corners_cm"]:
        return np.asarray(setup["physical_corners_cm"], dtype=float)
    if "pixel_corners" in setup and "width_cm" in setup and "height_cm" in setup:
        return np.asarray(
            [
                [0.0, 0.0],
                [float(setup["width_cm"]), 0.0],
                [float(setup["width_cm"]), float(setup["height_cm"])],
                [0.0, float(setup["height_cm"])],
            ],
            dtype=float,
        )
    return None


def pixel_to_cm_homography(setup: dict[str, Any]) -> np.ndarray | None:
    physical = geometry_physical_polygon_cm(setup)
    if physical is None or "pixel_corners" not in setup:
        return None
    return homography_from_points(np.asarray(setup["pixel_corners"], dtype=float), physical)


def points_inside_pixel_geometry(x: np.ndarray, y: np.ndarray, setup: dict[str, Any]) -> np.ndarray:
    polygon = geometry_pixel_polygon(setup)
    points = np.column_stack([x, y])
    finite = np.isfinite(points).all(axis=1)
    inside = np.zeros(len(points), dtype=bool)
    if finite.any():
        inside[finite] = MplPath(polygon).contains_points(points[finite])
    return inside


def geometry_bounding_rect_px(setup: dict[str, Any]) -> tuple[float, float, float, float]:
    polygon = geometry_pixel_polygon(setup)
    return (
        float(np.nanmin(polygon[:, 0])),
        float(np.nanmin(polygon[:, 1])),
        float(np.nanmax(polygon[:, 0])),
        float(np.nanmax(polygon[:, 1])),
    )


def assign_bins_from_geometry(
    x_px: np.ndarray,
    y_px: np.ndarray,
    setup: dict[str, Any],
    bin_side_cm: float,
) -> tuple[np.ndarray, np.ndarray, int, int, int, dict[str, Any]]:
    """Assign pixel points to a physical cm grid inside a registered arena."""
    h = pixel_to_cm_homography(setup)
    if h is None:
        px_per_cm = float(setup.get("px_per_cm", math.nan))
        if not np.isfinite(px_per_cm) or px_per_cm <= 0:
            raise ValueError("Non-homography arena geometry requires px_per_cm")
        rect = geometry_bounding_rect_px(setup)
        cm = np.column_stack([(x_px - rect[0]) / px_per_cm, (y_px - rect[1]) / px_per_cm])
        polygon_px = geometry_pixel_polygon(setup)
        physical_polygon = np.column_stack([(polygon_px[:, 0] - rect[0]) / px_per_cm, (polygon_px[:, 1] - rect[1]) / px_per_cm])
    else:
        cm = apply_homography(np.column_stack([x_px, y_px]), h)
        physical_polygon = geometry_physical_polygon_cm(setup)
        if physical_polygon is None:
            raise ValueError("Homography arena geometry requires physical_corners_cm")
    min_x = float(np.nanmin(physical_polygon[:, 0]))
    max_x = float(np.nanmax(physical_polygon[:, 0]))
    min_y = float(np.nanmin(physical_polygon[:, 1]))
    max_y = float(np.nanmax(physical_polygon[:, 1]))
    n_x = max(1, int(math.ceil((max_x - min_x) / bin_side_cm)))
    n_y = max(1, int(math.ceil((max_y - min_y) / bin_side_cm)))
    ix = np.floor((cm[:, 0] - min_x) / bin_side_cm).astype(float)
    iy = np.floor((cm[:, 1] - min_y) / bin_side_cm).astype(float)
    inside_polygon = MplPath(physical_polygon).contains_points(cm)
    inside_grid = np.isfinite(cm).all(axis=1) & inside_polygon & (ix >= 0) & (ix < n_x) & (iy >= 0) & (iy < n_y)
    bin_ids = np.full(len(x_px), -1, dtype=int)
    bin_ids[inside_grid] = iy[inside_grid].astype(int) * n_x + ix[inside_grid].astype(int)
    n_bins_total = n_x * n_y
    valid_bin_mask = np.zeros(n_bins_total, dtype=bool)
    centers = []
    for row in range(n_y):
        for col in range(n_x):
            centers.append([min_x + (col + 0.5) * bin_side_cm, min_y + (row + 0.5) * bin_side_cm])
    centers = np.asarray(centers, dtype=float)
    valid_bin_mask[:] = MplPath(physical_polygon).contains_points(centers)
    used_ids = np.flatnonzero(valid_bin_mask)
    remap = np.full(n_bins_total, -1, dtype=int)
    remap[used_ids] = np.arange(len(used_ids))
    valid_inside = inside_grid & (bin_ids >= 0) & valid_bin_mask[np.maximum(bin_ids, 0)]
    bin_ids[valid_inside] = remap[bin_ids[valid_inside]]
    bin_ids[~valid_inside] = -1
    meta = {
        "n_x_bins_raw": int(n_x),
        "n_y_bins_raw": int(n_y),
        "n_valid_bins": int(len(used_ids)),
        "bin_side_cm": float(bin_side_cm),
        "physical_bounds_cm": [min_x, min_y, max_x, max_y],
        "valid_bin_ids_raw": used_ids.astype(int).tolist(),
    }
    return bin_ids, valid_inside, int(len(used_ids)), n_x, n_y, meta
