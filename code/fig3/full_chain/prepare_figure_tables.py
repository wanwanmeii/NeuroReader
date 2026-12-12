"""Bridge the collaborator's NPZ analysis outputs to the five Fig. 3 plotting tables."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root

ROOT = find_reproduction_root(__file__)
ANALYSIS = ROOT / "result/fig3" / "from_npz"
OUT = ANALYSIS / "figure_data"
UNITS = ["6_0511", "4_0512", "mouse12", "mouse5"]

def analysis_unit(recording_id: str, mouse: str) -> str:
    recording_id, mouse = str(recording_id), str(mouse)
    if recording_id.startswith("0511_6"):
        return "6_0511"
    if recording_id.startswith("0512_4"):
        return "4_0512"
    return mouse

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tsne = pd.read_csv(ANALYSIS / "tsne_kmeans_six_variants" / "psd_pca" / "embedding_kmeans.csv")
    tsne["mouse"] = [analysis_unit(r, m) for r, m in zip(tsne.recording_id, tsne.mouse)]
    if set(tsne.mouse) != set(UNITS):
        raise RuntimeError(f"Unexpected t-SNE analysis units: {sorted(tsne.mouse.unique())}")
    tsne.to_csv(OUT / "embedding_kmeans.csv", index=False)

    power = pd.read_csv(ANALYSIS / "energy_bandpower" / "paired_global_power_differences.csv")
    power["mouse"] = [analysis_unit(r, m) for r, m in zip(power.recording_id, power.mouse)] if "recording_id" in power else power.mouse
    power.to_csv(OUT / "paired_global_power_differences.csv", index=False)

    spikes = pd.read_csv(ANALYSIS / "spikes" / "event_region_spike_rate.csv")
    spikes["mouse"] = [analysis_unit(r, m) for r, m in zip(spikes.recording_id, spikes.mouse)]
    spikes.to_csv(OUT / "event_spike_rates_four_mice.csv", index=False)

    event_tables = []
    conn_root = ANALYSIS / "connectivity_npz"
    for metric in ("plv", "wpli"):
        event = pd.read_csv(conn_root / metric / f"event_edges_{metric}.csv")
        event["mouse"] = [analysis_unit(r, m) for r, m in zip(event.recording_id, event.mouse)]
        event = event.rename(columns={metric: "value"})
        event["metric"] = metric
        event_tables.append(event)
    events = pd.concat(event_tables, ignore_index=True)
    unit = events.groupby(
        ["mouse", "condition", "metric", "band", "edge", "region_i", "region_j"],
        as_index=False,
    ).value.median()
    paired = unit.pivot(
        index=["mouse", "metric", "band", "edge", "region_i", "region_j"],
        columns="condition", values="value",
    ).dropna().reset_index()
    paired["change"] = paired["seizure"] - paired["baseline"]
    paired.to_csv(OUT / "paired_edge_changes_four_mice.csv", index=False)
    summary = paired.groupby(
        ["metric", "band", "edge", "region_i", "region_j"], as_index=False
    ).change.agg(median="median", positive=lambda x: int((x > 0).sum()))
    summary.to_csv(OUT / "group_edge_summary_four_mice.csv", index=False)

    report = {
        "embedding_rows": int(len(tsne)),
        "analysis_units": sorted(tsne.mouse.unique().tolist()),
        "power_rows": int(len(power)),
        "spike_event_region_rows": int(len(spikes)),
        "paired_edge_rows": int(len(paired)),
        "group_edge_rows": int(len(summary)),
        "source_methods": "run_all_analysis_final.py connectivity() and spikes()/tsne_six_variants() table lineage; no statistical re-estimation beyond the recorded aggregation order.",
    }
    (OUT / "table_build_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
