"""Interactively annotate reachable arena geometry and save a registry YAML.

Examples:
    python code/fig4/sleap_postprocessing/arena_tools/annotate_arena_geometry.py ^
      --video data/fig4/social/mouse5/videos/20260601_5_social.mp4 ^
      --registry code/fig4/social/config/arena_registry.json ^
      --setup-id social_mouse5_setup_A ^
      --session-id 20260601_5_social ^
      --mode rectangle ^
      --width-cm 40 --height-cm 40

    python code/fig4/sleap_postprocessing/arena_tools/annotate_arena_geometry.py ^
      --video data/fig4/social/mouse13/video/20260624_13_social.mp4 ^
      --registry code/fig4/social/config/arena_registry.json ^
      --setup-id social_mouse13_setup_A ^
      --session-id 20260624_13_social ^
      --mode polygon ^
      --px-per-cm 12.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from arena_geometry import load_arena_registry, save_arena_registry


def read_frame(video_path: Path, frame_index: int = 0) -> np.ndarray:
    reader = imageio.get_reader(video_path)
    try:
        return np.asarray(reader.get_data(frame_index))
    finally:
        reader.close()


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def collect_points(frame: np.ndarray, mode: str, setup_id: str) -> list[list[float]]:
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(frame)
    if mode == "rectangle":
        title = (
            f"{setup_id}: click 4 reachable arena inner corners in order:\n"
            "top-left -> top-right -> bottom-right -> bottom-left, then close the window"
        )
        n = 4
    else:
        title = (
            f"{setup_id}: click polygon vertices around reachable arena inner boundary.\n"
            "Finish with Enter or middle/right mouse button, then close the window"
        )
        n = -1
    ax.set_title(title)
    ax.set_axis_off()
    points = plt.ginput(n=n, timeout=0)
    plt.close(fig)
    if mode == "rectangle" and len(points) != 4:
        raise RuntimeError(f"Rectangle mode requires exactly 4 points, got {len(points)}")
    if mode == "polygon" and len(points) < 3:
        raise RuntimeError(f"Polygon mode requires at least 3 points, got {len(points)}")
    return [[float(x), float(y)] for x, y in points]


def build_setup(args: argparse.Namespace, points: list[list[float]]) -> dict[str, Any]:
    bins = parse_float_list(args.entropy_sensitivity_bins_cm)
    setup: dict[str, Any] = {
        "arena_shape": args.mode,
        "source_video": str(args.video),
        "primary_entropy_bin_cm": float(args.primary_entropy_bin_cm),
        "entropy_sensitivity_bins_cm": bins,
        "explored_bin_cm": float(args.explored_bin_cm),
        "approved_by": args.approved_by,
        "geometry_version": args.geometry_version,
        "notes": args.notes,
    }
    if args.mode == "rectangle":
        if args.width_cm is None or args.height_cm is None:
            raise ValueError("Rectangle mode requires --width-cm and --height-cm")
        setup["pixel_corners"] = points
        setup["physical_corners_cm"] = [
            [0.0, 0.0],
            [float(args.width_cm), 0.0],
            [float(args.width_cm), float(args.height_cm)],
            [0.0, float(args.height_cm)],
        ]
        setup["width_cm"] = float(args.width_cm)
        setup["height_cm"] = float(args.height_cm)
    else:
        setup["arena_polygon_px"] = points
        if args.px_per_cm is not None:
            setup["px_per_cm"] = float(args.px_per_cm)
        if args.width_cm is not None:
            setup["width_cm"] = float(args.width_cm)
        if args.height_cm is not None:
            setup["height_cm"] = float(args.height_cm)
    return setup


def write_preview(frame: np.ndarray, points: list[list[float]], output: Path, title: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=float)
    closed = np.vstack([pts, pts[0]])
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(frame)
    ax.plot(closed[:, 0], closed[:, 1], color="#E45756", lw=2)
    ax.scatter(pts[:, 0], pts[:, 1], color="#F58518", s=30)
    for idx, (x, y) in enumerate(pts, start=1):
        ax.text(x, y, str(idx), color="white", fontsize=10, bbox={"facecolor": "black", "alpha": 0.5, "pad": 2})
    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--setup-id", required=True)
    parser.add_argument("--session-id", action="append", default=[])
    parser.add_argument("--mode", choices=["rectangle", "polygon"], default="rectangle")
    parser.add_argument("--width-cm", type=float)
    parser.add_argument("--height-cm", type=float)
    parser.add_argument("--px-per-cm", type=float)
    parser.add_argument("--primary-entropy-bin-cm", type=float, default=3.0)
    parser.add_argument("--entropy-sensitivity-bins-cm", default="2.0,3.0,4.0")
    parser.add_argument("--explored-bin-cm", type=float, default=5.0)
    parser.add_argument("--approved-by", default="user")
    parser.add_argument("--geometry-version", default="v1")
    parser.add_argument("--notes", default="")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--preview-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = read_frame(args.video, args.frame_index)
    points = collect_points(frame, args.mode, args.setup_id)
    registry = load_arena_registry(args.registry)
    registry.setdefault("camera_setups", {})
    registry.setdefault("session_to_setup", {})
    registry["camera_setups"][args.setup_id] = build_setup(args, points)
    for session_id in args.session_id:
        registry["session_to_setup"][session_id] = args.setup_id
    save_arena_registry(args.registry, registry)
    preview = args.preview_output or args.registry.parent / "arena_registry_qc" / f"{args.setup_id}_annotation_preview.png"
    write_preview(frame, points, preview, f"{args.setup_id}: saved arena geometry")
    print(
        json.dumps(
            {
                "registry": str(args.registry),
                "setup_id": args.setup_id,
                "session_ids": args.session_id,
                "n_points": len(points),
                "preview": str(preview),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
