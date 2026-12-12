"""Run the Figure 3 statistical stages from curated NPZ recordings and render the figure."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root, resolve_fig3_npz

ROOT = find_reproduction_root(__file__)
CODE = Path(__file__).resolve().parent
RESULTS = ROOT / "result/fig3" / "from_npz"

def run(script: Path, *args: str) -> None:
    print(f"\n>>> {script.relative_to(ROOT)} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(script), *args], cwd=ROOT, check=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Skip alternate Fig. 3 renders.")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    run(CODE / "02_connectivity_wpli" / "run_connectivity_npz_plv_wpli.py", "--metric", "both")

    # The energy and t-SNE modules consume this stable cache layout. Copy only
    # the two connectivity products they require; do not point them at source repos.
    cache = RESULTS / "analysis_cache" / "connectivity"
    for metric in ("plv", "wpli"):
        src = RESULTS / "connectivity_npz" / metric
        dst = cache / metric
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("accepted_manifest.csv", f"event_edges_{metric}.csv"):
            shutil.copy2(src / name, dst / name)

    run(CODE / "01_energy_bandpower" / "run_energy_bandpower_npz.py", "--no-plots")
    run(CODE / "07_spikes" / "run_spike_event_reproduction.py")
    run(CODE / "05_tsne" / "run_six_feature_tsne_kmeans.py")
    run(CODE / "prepare_figure_tables.py")
    run(CODE / "verify_fig3_reproduction.py")

    if args.tables_only:
        return

    crop_source = resolve_fig3_npz(ROOT, "mouse5", "20260601_5_seizure_2.npz")
    run(
        CODE.parent / "figure3" / "plot_fig3.py",
        "--data-dir", str(RESULTS / "figure_data"),
        "--assets-dir", str(ROOT / "data/fig3" / "assets"),
        "--output-dir", str(RESULTS / "fig3"),
        "--b-source-npz", str(crop_source),
        "--b-start-seconds", "420",
    )
    print(f"\nCompleted NPZ-to-Fig. 3 reproduction: {RESULTS / 'fig3'}", flush=True)

if __name__ == "__main__":
    main()
