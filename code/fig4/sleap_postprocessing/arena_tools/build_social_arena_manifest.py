"""Build a manual arena-registration manifest for data/fig4/social videos.

Example:
    python code/fig4/sleap_postprocessing/arena_tools/build_social_arena_manifest.py ^
        --data-root data/fig4/social ^
        --output result/fig4/social/arena_registration.csv

The output lists original social `.mp4` files that should be opened with
`code/fig4/sleap_postprocessing/arena_tools/annotate_arena_geometry.py`. Label/tracker/prediction videos
are ignored. `mouse10` and `mouse_free` are excluded by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/fig4/social"
DEFAULT_OUTPUT = PROJECT_ROOT / "result/fig4/social" / "arena_registration.csv"
DEFAULT_REGISTRY = PROJECT_ROOT / "code/fig4/social" / "config" / "arena_registry.json"
DEFAULT_EXCLUDE_MICE = ("mouse10", "mouse_free")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--exclude-mice", nargs="*", default=list(DEFAULT_EXCLUDE_MICE))
    parser.add_argument("--default-width-cm", type=float, default=40.0)
    parser.add_argument("--default-height-cm", type=float, default=40.0)
    parser.add_argument(
        "--existing-registry",
        default=str(DEFAULT_REGISTRY),
        help="Optional existing registry used to fill per-session width/height in generated commands.",
    )
    return parser.parse_args()


def is_original_video(path: Path) -> bool:
    stem = path.stem.lower()
    return (
        path.suffix.lower() == ".mp4"
        and "social" in stem
        and "label" not in stem
        and "tracker" not in stem
        and "prediction" not in stem
    )


def load_registered_sizes(path: Path) -> dict[str, tuple[float, float]]:
    if not path.exists():
        return {}
    registry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    setups = registry.get("camera_setups", {}) or {}
    session_map = registry.get("session_to_setup", {}) or {}
    sizes: dict[str, tuple[float, float]] = {}
    for session_id, setup_id in session_map.items():
        setup = setups.get(setup_id, {}) or {}
        if "width_cm" in setup and "height_cm" in setup:
            sizes[str(session_id)] = (float(setup["width_cm"]), float(setup["height_cm"]))
    return sizes


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    rows = []
    excluded = set(args.exclude_mice or [])
    registered_sizes = load_registered_sizes(Path(args.existing_registry))
    for mouse_dir in sorted(p for p in data_root.glob("mouse*") if p.is_dir()):
        if mouse_dir.name in excluded:
            continue
        for video_dir_name in ("videos", "video"):
            video_dir = mouse_dir / video_dir_name
            if not video_dir.exists():
                continue
            for video in sorted(video_dir.glob("*.mp4")):
                if not is_original_video(video):
                    continue
                session_id = video.stem
                setup_id = f"{mouse_dir.name}_{session_id}_arena"
                width_cm, height_cm = registered_sizes.get(
                    session_id,
                    (float(args.default_width_cm), float(args.default_height_cm)),
                )
                rows.append(
                    {
                        "mouse": mouse_dir.name,
                        "session_id": session_id,
                        "video_path": str(video),
                        "suggested_setup_id": setup_id,
                        "suggested_width_cm": width_cm,
                        "suggested_height_cm": height_cm,
                        "annotate_command": (
                            "python code/fig4/sleap_postprocessing/arena_tools/annotate_arena_geometry.py "
                            f"--video \"{video}\" "
                            "--registry code/fig4/social/config/arena_registry.json "
                            f"--setup-id {setup_id} "
                            f"--session-id {session_id} "
                            "--mode rectangle "
                            f"--width-cm {width_cm:g} --height-cm {height_cm:g}"
                        ),
                    }
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"[DONE] {output} rows={len(rows)}")


if __name__ == "__main__":
    main()
