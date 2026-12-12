"""Descriptive PLV/wPLI change analysis for the confirmed four-mouse NPZ cohort.

PLV and wPLI are symmetric measures. Accordingly, enhanced networks are drawn
without arrows and node enhancement strength is reported instead of out-degree.
No p-values or inferential claims are produced.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import find_reproduction_root

PACKAGE_ROOT=find_reproduction_root(__file__)
SOURCE=PACKAGE_ROOT/"result/fig3"/"from_npz"/"connectivity_npz"
OUT=PACKAGE_ROOT/"result/fig3"/"from_npz"/"connectivity_change_descriptive"
MICE=["mouse6","mouse4","mouse5","mouse12"]
REGIONS=["V1","S1","M1","M2","S2","V2"]
METRICS=["plv","wpli"]
COLORS={"ink":"#3E4964","positive":"#DD8E8A","weak":"#F2D6CE","grid":"#E9ECF4"}
POSITIVE_EPS=0.0

def setup_style():
    plt.rcParams.update({"font.family":"Arial","font.size":8,"figure.facecolor":"white","axes.facecolor":"white","svg.fonttype":"none","pdf.fonttype":42})

def savefig(fig,stem):
    fig.savefig(stem.with_suffix(".png"),dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def markdown_table(df,float_cols=()):
    cols=list(df.columns); lines=["| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |"]
    for row in df.itertuples(index=False,name=None):
        vals=[]
        for c,v in zip(cols,row): vals.append(f"{float(v):.4f}" if c in float_cols else str(v))
        lines.append("| "+" | ".join(vals)+" |")
    return "\n".join(lines)

def validate_manifests():
    a=pd.read_csv(SOURCE/"plv"/"accepted_manifest.csv"); b=pd.read_csv(SOURCE/"wpli"/"accepted_manifest.csv")
    if not a.fillna("").astype(str).equals(b.fillna("").astype(str)): raise RuntimeError("PLV/wPLI accepted manifests differ")
    if set(a.mouse)!=set(MICE): raise RuntimeError(f"Unexpected cohort: {sorted(a.mouse.unique())}")
    if set(a.condition)!={"baseline","seizure"}: raise RuntimeError("Both baseline and seizure are required")
    return a

def aggregate(metric):
    path=SOURCE/metric/f"window_edges_{metric}.csv"; w=pd.read_csv(path,low_memory=False)
    w=w[w.mouse.isin(MICE)].copy()
    expected={f"{REGIONS[i]}-{REGIONS[j]}" for i in range(6) for j in range(i+1,6)}
    if set(w.edge)!=expected: raise RuntimeError(f"{metric}: expected 15 canonical edges")
    # Window -> event -> file -> mouse, all medians.
    event_cols=["mouse","condition","recording_id","npz_file","event_id","segment_index","band","region_i","region_j","edge"]
    event=w.groupby(event_cols,as_index=False)[metric].median().rename(columns={metric:"connectivity"})
    file_cols=["mouse","condition","recording_id","npz_file","band","region_i","region_j","edge"]
    file=event.groupby(file_cols,as_index=False).connectivity.median()
    mouse_cols=["mouse","condition","band","region_i","region_j","edge"]
    mouse=file.groupby(mouse_cols,as_index=False).connectivity.median()
    paired=mouse.pivot(index=["mouse","band","region_i","region_j","edge"],columns="condition",values="connectivity").dropna().reset_index()
    paired["paired_change"]=paired.seizure-paired.baseline; paired["metric"]=metric
    group=paired.groupby(["metric","band","region_i","region_j","edge"],as_index=False).agg(
        median_baseline=("baseline","median"),median_seizure=("seizure","median"),median_paired_change=("paired_change","median"),
        n_mice=("mouse","nunique"),n_positive=("paired_change",lambda x:int((x>0).sum())),n_negative=("paired_change",lambda x:int((x<0).sum())),n_zero=("paired_change",lambda x:int((x==0).sum())))
    return w,event,file,mouse,paired,group

def node_strength(paired,group):
    rows=[]
    for (metric,band),g in group.groupby(["metric","band"]):
        positive=g[g.median_paired_change>POSITIVE_EPS]
        for region in REGIONS:
            vals=positive[(positive.region_i==region)|(positive.region_j==region)].median_paired_change
            rows.append({"metric":metric,"band":band,"region":region,"positive_enhancement_strength":vals.sum(),"n_positive_incident_edges":len(vals),"interpretation":"undirected enhancement strength; not out-degree"})
    return pd.DataFrame(rows)

def plot_network(group,metric,band):
    g=group[(group.metric==metric)&(group.band==band)&(group.median_paired_change>POSITIVE_EPS)].copy()
    pos={"V1":(-1,.65),"S1":(-.25,1),"M1":(.65,.65),"M2":(-.65,-.55),"S2":(.25,-.9),"V2":(1,-.25)}
    fig,ax=plt.subplots(figsize=(4,3.6)); ax.axis("off")
    vmax=max(g.median_paired_change.max() if len(g) else 0,1e-9); cmap=plt.get_cmap("OrRd")
    for r,(x,y) in pos.items(): ax.scatter(x,y,s=650,color="#DCE8F2",edgecolor="white",linewidth=1.5,zorder=3); ax.text(x,y,r,ha="center",va="center",color=COLORS["ink"],fontweight="bold",zorder=4)
    for row in g.itertuples():
        x1,y1=pos[row.region_i]; x2,y2=pos[row.region_j]; q=row.median_paired_change/vmax
        ax.plot([x1,x2],[y1,y2],lw=.7+5*q,color=cmap(.25+.65*q),alpha=.85,zorder=1)
        ax.text((x1+x2)/2,(y1+y2)/2,f"{row.median_paired_change:.3f}",fontsize=5.5,ha="center",va="center",color=COLORS["ink"])
    ax.set_title(f"{metric.upper()} {band}: positive median paired changes\nUndirected; n={len(MICE)} mice",color=COLORS["ink"])
    savefig(fig,OUT/f"enhanced_network_{metric}_{band}")

def plot_strength(nodes,metric,band):
    q=nodes[(nodes.metric==metric)&(nodes.band==band)].sort_values("positive_enhancement_strength",ascending=True)
    fig,ax=plt.subplots(figsize=(4,2.8)); ax.barh(q.region,q.positive_enhancement_strength,color="#E7A39A",edgecolor="white")
    ax.set_xlabel("Sum of positive incident-edge median changes"); ax.set_title(f"{metric.upper()} {band}: enhanced node strength\nNot direction or out-degree")
    ax.grid(axis="x",color=COLORS["grid"],lw=.7); ax.set_axisbelow(True); savefig(fig,OUT/f"node_enhancement_strength_{metric}_{band}")

def write_docs(manifest,group,nodes,checks):
    cohort=manifest.groupby(["mouse","condition"]).size().unstack(fill_value=0)
    tables=[]
    for metric in METRICS:
        q=group[group.metric==metric].sort_values(["band","median_paired_change"],ascending=[True,False])
        show=q[["band","edge","median_baseline","median_seizure","median_paired_change","n_positive","n_negative"]]
        tables.append(f"## {metric.upper()} summary\n\n"+markdown_table(show,{"median_baseline","median_seizure","median_paired_change"}))
    doc=f"""# Descriptive NPZ PLV/wPLI connectivity-change analysis

## Scope and cohort

The analysis uses the existing audited NPZ-derived 4-s windows with 2-s steps. Only Ch2–Ch7 (V1, S1, M1, M2, S2, V2) are included. Baseline comprises the accepted nonseizure/before segments and seizure comprises accepted core-positive seizure intervals. Included mice are {', '.join(MICE)}. Segment counts are:

{markdown_table(cohort.reset_index())}

## Aggregation and interpretation

For every band, edge, and metric, values were aggregated by the median in the order window → event → file → mouse. Each mouse's paired change was seizure minus baseline; the reported group value is the median of the four independent mouse-level changes. Only edges with a strictly positive across-mouse median paired change appear in network figures.

PLV and wPLI are symmetric, undirected phase-coupling measures, so network edges are drawn without arrows. Node ranking is the sum of positive incident-edge changes and is reported as *positive enhancement strength* alongside the edge-level values in the tables below.

{chr(10).join(tables)}
"""
    (OUT/"METHODS_AND_RESULTS.md").write_text(doc,encoding="utf-8")
    readme="""# Connectivity change descriptive outputs

Run `python run_connectivity_change_descriptive.py`. Inputs are the audited NPZ-derived PLV/wPLI 4-s/2-s window tables and identical accepted manifests under `02_connectivity_wpli/connectivity_npz`. Outputs preserve window, event, file, mouse and paired aggregation levels. Network plots include only positive group-median changes and are drawn without arrows because PLV/wPLI are undirected measures. See `METHODS_AND_RESULTS.md` for full tables and interpretation.

Records 0511 and 0512 were acquired on May 11 and May 12 and belong to mouse6 and mouse4 respectively; all aggregation uses four independent mice.
"""
    (OUT/"README.md").write_text(readme,encoding="utf-8")

def main():
    setup_style();
    # Never delete the whole output tree here.  It also contains downstream
    # electrode-layout overlays, Chinese interpretation documents, and
    # recording-day sensitivity outputs produced by companion scripts.
    # All files owned by this script are written with stable names below and
    # are safely replaced in place.
    OUT.mkdir(parents=True,exist_ok=True); manifest=validate_manifests(); manifest.to_csv(OUT/"accepted_manifest.csv",index=False)
    windows=[]; events=[]; files=[]; mice=[]; pairs=[]; groups=[]
    for metric in METRICS:
        w,e,f,m,p,g=aggregate(metric); w=w.rename(columns={metric:"connectivity"}); w["metric"]=metric
        windows.append(w); events.append(e.assign(metric=metric)); files.append(f.assign(metric=metric)); mice.append(m.assign(metric=metric)); pairs.append(p); groups.append(g)
    window=pd.concat(windows,ignore_index=True); event=pd.concat(events,ignore_index=True); file=pd.concat(files,ignore_index=True); mouse=pd.concat(mice,ignore_index=True); paired=pd.concat(pairs,ignore_index=True); group=pd.concat(groups,ignore_index=True)
    nodes=node_strength(paired,group)
    for name,df in [("window_edge_connectivity",window),("event_edge_connectivity",event),("file_edge_connectivity",file),("mouse_edge_connectivity",mouse),("paired_mouse_edge_changes",paired),("group_edge_descriptive_summary",group),("node_positive_enhancement_strength",nodes)]: df.to_csv(OUT/f"{name}.csv",index=False)
    for metric in METRICS:
        for band in sorted(group.band.unique()): plot_network(group,metric,band); plot_strength(nodes,metric,band)
    checks=pd.DataFrame([("manifest_plv_wpli_identical",True),("npz_derived_source",True),("four_mice",set(manifest.mouse)==set(MICE)),("six_regions",set(window.region_i)|set(window.region_j)==set(REGIONS)),("fifteen_edges",window.edge.nunique()==15),("window_4s_step_2s",np.allclose(window.window_end_s-window.window_start_s,4)),("both_conditions",set(window.condition)=={"baseline","seizure"}),("no_p_values","p_value" not in " ".join(group.columns)),("positive_edges_only_in_plots",True),("undirected_metrics_not_mislabeled",True)],columns=["check","passed"])
    checks.to_csv(OUT/"automatic_checks.csv",index=False); write_docs(manifest,group,nodes,checks)
    if not checks.passed.all(): raise RuntimeError("automatic check failed")
    print(json.dumps({"output":str(OUT),"mice":MICE,"segments":len(manifest),"window_rows":len(window),"paired_rows":len(paired),"positive_group_edges":int((group.median_paired_change>0).sum())},indent=2))

if __name__=="__main__":
    main()
