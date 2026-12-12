"""Path helpers shared by the Fig. 3 seizure-statistics workflow."""

from __future__ import annotations

from pathlib import Path


def find_reproduction_root(start: str | Path) -> Path:
    """Locate the repository from a Fig. 3 workflow script."""
    for candidate in Path(start).resolve().parents:
        if all((candidate / folder).is_dir() for folder in ("code/fig3", "data/fig3", "data/fig2")):
            return candidate
    raise FileNotFoundError(f"Could not find the reproduction root from {Path(start).resolve()}")


def resolve_fig3_npz(root: str | Path, mouse: str, filename: str) -> Path:
    """Prefer the three frozen Fig. 3 mouse12 NPZs, then shared canonical inputs."""
    root = Path(root)
    candidates = (
        root / "data/fig3" / "npz_overrides" / mouse / filename,
        root / "data/fig2" / "inputs" / "eeg" / mouse / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Fig. 3 NPZ not found: {mouse}/{filename}")
