"""Compare NPZ-derived Fig. 3 tables with the frozen ready-to-plot tables."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import find_reproduction_root

ROOT=find_reproduction_root(__file__)
REF=ROOT/"data/fig3"/"figure_ready"
NEW=ROOT/"result/fig3"/"from_npz"/"figure_data"
TABLES={
 "paired_global_power_differences.csv":(["mouse","band"],["baseline","seizure","baseline_global_log10_power","seizure_global_log10_power","paired_db_change"]),
 "event_spike_rates_four_mice.csv":(["sample_unit","mouse","condition","recording_id","event_id","region"],["n_events","duration_s","spikes_per_minute","median_amplitude","median_duration_ms"]),
 "group_edge_summary_four_mice.csv":(["metric","band","edge","region_i","region_j"],["median","positive"]),
 "paired_edge_changes_four_mice.csv":(["mouse","metric","band","edge","region_i","region_j"],["baseline","seizure","change"]),
}
def main():
 report={"tables":{},"passed":True}
 for name,(keys,values) in TABLES.items():
  a=pd.read_csv(REF/name).sort_values(keys).reset_index(drop=True)
  b=pd.read_csv(NEW/name).sort_values(keys).reset_index(drop=True)
  keys_equal=len(a)==len(b) and a[keys].astype(str).equals(b[keys].astype(str))
  diffs={}
  numeric_ok=True
  if keys_equal:
   for col in values:
    x=pd.to_numeric(a[col],errors="coerce").to_numpy(); y=pd.to_numeric(b[col],errors="coerce").to_numpy()
    maxdiff=float(np.nanmax(np.abs(x-y))) if len(x) else 0.0
    equal=bool(np.allclose(x,y,equal_nan=True,rtol=1e-6,atol=1e-8))
    diffs[col]={"max_abs_difference":maxdiff,"within_tolerance":equal}
    numeric_ok &= equal
  item={"rows_reference":len(a),"rows_rerun":len(b),"keys_equal":bool(keys_equal),"numeric_values_equal":bool(numeric_ok),"columns":diffs}
  report["tables"][name]=item
  report["passed"] &= bool(keys_equal and numeric_ok)
 name="embedding_kmeans.csv"; keys=["mouse","condition","recording_id","event_id","window_index"]
 a=pd.read_csv(REF/name).sort_values(keys).reset_index(drop=True)
 b=pd.read_csv(NEW/name).sort_values(keys).reset_index(drop=True)
 keys_equal=len(a)==len(b) and a[keys].astype(str).equals(b[keys].astype(str))
 ari=float(adjusted_rand_score(a.kmeans_cluster,b.kmeans_cluster)) if keys_equal else float("nan")
 item={"rows_reference":len(a),"rows_rerun":len(b),"keys_equal":bool(keys_equal),
       "adjusted_rand_index":ari,"threshold":0.98,
       "note":"t-SNE coordinates are not compared pointwise because the embedding can shift under numerical/library/platform changes."}
 report["tables"][name]=item
 report["passed"] &= bool(keys_equal and ari>=0.98)
 out=NEW/"verification_summary.json"
 out.write_text(json.dumps(report,indent=2),encoding="utf-8")
 print(json.dumps(report,indent=2))
 if not report["passed"]: raise SystemExit("Numerical reproduction check failed; inspect verification_summary.json")
if __name__=="__main__": main()
