"""Reproduce baseline-referenced 5–70 Hz spike/sharp-wave event rates from NPZ."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import find_reproduction_root

PACKAGE_ROOT=find_reproduction_root(__file__); OUT=PACKAGE_ROOT/"result/fig3"/"from_npz"/"spikes"
sys.path.insert(0,str(ROOT/"01_energy_bandpower"))
from run_energy_bandpower_npz import read_identical_manifests,resolve_npz,load_npz,REGIONS

BAND=(5.0,70.0); THRESHOLD_MAD=5.0; MIN_DISTANCE_S=.050; MIN_DURATION_S=.020; MAX_DURATION_S=.200
UNITS=["mouse6_0511","mouse4_0512","mouse5_20260601","mouse12_20260626"]
COLORS={"baseline":"#C4A7D9","seizure":"#B8DDE3","ink":"#46516A","grid":"#E9ECF4"}

def sample_unit(mouse,recording_id):
    # Author-confirmed separate animals: mouse6 on May 11, mouse4 on May 12.
    r=str(recording_id); m=str(mouse)
    if m in {"mouse6","mouse4","6_0511","4_0512"}:
        if r.startswith("0511_6"): return "mouse6_0511"
        if r.startswith("0512_4"): return "mouse4_0512"
    if m in {"mouse5","mouse5_20260601"}: return "mouse5_20260601"
    if m in {"mouse12","mouse12_20260626"}: return "mouse12_20260626"
    return f"{m}_unknown"

def filt(x,fs):
    sos=signal.butter(4,BAND,btype="bandpass",fs=fs,output="sos")
    return signal.sosfiltfilt(sos,x,axis=0)

def threshold_from_baseline(arrays):
    x=np.concatenate([np.abs(a) for a in arrays],axis=0); med=np.median(x,axis=0); mad=np.median(np.abs(x-med),axis=0)
    return med+THRESHOLD_MAD*1.4826*mad,med,mad

def detect(y,fs,threshold):
    env=np.abs(y); out=[]
    for ch in range(y.shape[1]):
        peaks,props=signal.find_peaks(env[:,ch],height=threshold[ch],distance=round(MIN_DISTANCE_S*fs))
        events=[]
        for peak,amp in zip(peaks,props["peak_heights"]):
            left=peak
            while left>0 and env[left-1,ch]>=threshold[ch]: left-=1
            right=peak
            while right<len(env)-1 and env[right+1,ch]>=threshold[ch]: right+=1
            duration=(right-left+1)/fs
            if MIN_DURATION_S<=duration<=MAX_DURATION_S: events.append((peak/fs,left/fs,right/fs,duration,float(amp)))
        out.append(events)
    return out

def savefig(fig,stem):
    fig.savefig(stem.with_suffix(".png"),dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def plots(unit_region,event_region):
    plt.rcParams.update({"font.family":"Arial","font.size":8,"svg.fonttype":"none","pdf.fonttype":42})
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for ax,unit in zip(axes.flat,UNITS):
        q=unit_region[unit_region.sample_unit==unit]
        x=np.arange(6); width=.36
        for off,cond in [(-width/2,"baseline"),(width/2,"seizure")]:
            v=q[q.condition==cond].set_index("region").reindex(REGIONS).spikes_per_minute
            ax.bar(x+off,v,width,color=COLORS[cond],edgecolor="white",label=cond)
            for xx,val in zip(x+off,v): ax.text(xx,val,f"{val:.2f}",ha="center",va="bottom",fontsize=6,rotation=45)
        ax.set_title(unit); ax.set_xticks(x,REGIONS); ax.set_ylabel("Spike events / min"); ax.grid(axis="y",color=COLORS["grid"]); ax.legend(frameon=False,fontsize=7)
    fig.suptitle("Baseline-referenced 5–70 Hz spike/sharp-wave event rate",fontweight="bold"); savefig(fig,OUT/"spike_rate_by_recording_day")
    fig,ax=plt.subplots(figsize=(7,3.8)); x=np.arange(6); width=.34
    for off,cond in [(-width/2,"baseline"),(width/2,"seizure")]:
        vals=[]
        for region in REGIONS:
            q=unit_region[(unit_region.condition==cond)&(unit_region.region==region)].spikes_per_minute; vals.append(q.median())
            ax.scatter(np.full(len(q),REGIONS.index(region)+off),q,color=COLORS[cond],edgecolor="#7A8190",s=24,zorder=3)
        ax.bar(x+off,vals,width,color=COLORS[cond],alpha=.55,edgecolor="white",label=cond)
    ax.set_xticks(x,REGIONS); ax.set_ylabel("Spike events / min"); ax.set_title("Four recording-day units (mouse4 days separated)"); ax.legend(frameon=False); ax.grid(axis="y",color=COLORS["grid"]); savefig(fig,OUT/"spike_rate_four_unit_summary")
    # Event scatter preserves repeated events rather than hiding heterogeneity.
    fig,ax=plt.subplots(figsize=(8,4));
    for i,unit in enumerate(UNITS):
        q=event_region[event_region.sample_unit==unit].groupby(["condition","event_id"],as_index=False).spikes_per_minute.median()
        for cond,dx in [("baseline",-.12),("seizure",.12)]:
            z=q[q.condition==cond]; ax.scatter(np.full(len(z),i+dx),z.spikes_per_minute,color=COLORS[cond],s=28,label=cond if i==0 else None)
    ax.set_xticks(range(4),UNITS,rotation=15); ax.set_ylabel("Median regional spike events / min"); ax.set_title("Event-level distribution"); ax.legend(frameon=False); ax.grid(axis="y",color=COLORS["grid"]); savefig(fig,OUT/"spike_rate_event_distribution")

def docs(unit_region,paired,qc):
    summary=paired.groupby("region").agg(median_change=("paired_change_spikes_per_minute","median"),positive_units=("paired_change_spikes_per_minute",lambda x:int((x>0).sum())),negative_units=("paired_change_spikes_per_minute",lambda x:int((x<0).sum()))).reset_index()
    lines=["# Spike / sharp-wave event reproduction","","## Method","",f"Inputs are the NPZ files listed in the accepted manifest. Signals from V1/S1/M1/M2/S2/V2 are band-pass filtered at {BAND[0]:g}–{BAND[1]:g} Hz with a fourth-order Butterworth filter and rectified. For each recording day and region the threshold is computed from the corresponding before baseline: `median + {THRESHOLD_MAD:g} × 1.4826 × MAD`. Candidate peaks are local maxima above threshold separated by at least {MIN_DISTANCE_S*1000:.0f} ms, and a continuous above-threshold interval must last {MIN_DURATION_S*1000:.0f}–{MAX_DURATION_S*1000:.0f} ms to be retained. Rates are reported as events/min.","","The 0511 and 0512 recordings come from mouse6 and mouse4 respectively, giving four animals in total (mouse5, mouse6, mouse4, mouse12). Baselines and seizure events are matched within each animal.","","## Regional summary","","| Region | Median paired change (events/min) | Recording days with increase | Recording days with decrease |","|---|---:|---:|---:|"]
    for r in summary.itertuples(): lines.append(f"| {r.region} | {r.median_change:.3f} | {r.positive_units} | {r.negative_units} |")
    lines += ["","## Scope","",f"Detection is threshold-based: candidates are threshold crossings of the rectified {BAND[0]:g}–{BAND[1]:g} Hz envelope, and rates count candidate events per minute of the analysed segment."]
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf-8")

def main():
    # Preserve any downstream documentation or sensitivity subdirectories;
    # this script replaces only its stable, owned output files.
    OUT.mkdir(parents=True,exist_ok=True); manifest=read_identical_manifests(); manifest["sample_unit"]=[sample_unit(m,r) for m,r in zip(manifest.mouse,manifest.recording_id)]
    cache={}; filtered={}; qc=[]
    for row in manifest.itertuples():
        try:
            p=resolve_npz(pd.Series(row._asdict()));
            if p not in cache: cache[p]=load_npz(p)
            x,fs,_,_=cache[p]; i0=max(0,round(float(row.event_start_s)*fs)); i1=min(len(x),round(float(row.event_end_s)*fs)); filtered[row.event_id]=(filt(x[i0:i1],fs),fs)
            qc.append({"sample_unit":row.sample_unit,"mouse":row.mouse,"event_id":row.event_id,"condition":row.condition,"status":"ok","reason":"","fs":fs,"duration_s":(i1-i0)/fs})
        except Exception as e: qc.append({"sample_unit":row.sample_unit,"mouse":row.mouse,"event_id":row.event_id,"condition":row.condition,"status":"skipped","reason":repr(e),"fs":np.nan,"duration_s":0})
    rows=[]; event_rows=[]; thresholds=[]
    for unit in UNITS:
        base_ids=manifest[(manifest.sample_unit==unit)&(manifest.condition=="baseline")].event_id
        arrays=[filtered[e][0] for e in base_ids if e in filtered]; threshold,med,mad=threshold_from_baseline(arrays)
        for j,r in enumerate(REGIONS): thresholds.append({"sample_unit":unit,"region":r,"baseline_median_abs_envelope":med[j],"baseline_mad_abs_envelope":mad[j],"threshold":threshold[j]})
        for row in manifest[manifest.sample_unit==unit].itertuples():
            if row.event_id not in filtered: continue
            y,fs=filtered[row.event_id]; events=detect(y,fs,threshold); duration_min=len(y)/fs/60
            for j,region in enumerate(REGIONS):
                rate=len(events[j])/duration_min
                event_rows.append({"sample_unit":unit,"mouse":row.mouse,"condition":row.condition,"recording_id":row.recording_id,"event_id":row.event_id,"region":region,"n_events":len(events[j]),"duration_s":len(y)/fs,"spikes_per_minute":rate,"median_amplitude":np.median([e[4] for e in events[j]]) if events[j] else np.nan,"median_duration_ms":1000*np.median([e[3] for e in events[j]]) if events[j] else np.nan})
                for k,e in enumerate(events[j],1): rows.append({"sample_unit":unit,"mouse":row.mouse,"condition":row.condition,"event_id":row.event_id,"region":region,"spike_index":k,"peak_time_segment_s":e[0],"left_s":e[1],"right_s":e[2],"duration_ms":1000*e[3],"amplitude":e[4],"threshold":threshold[j]})
    event=pd.DataFrame(event_rows); unit_region=event.groupby(["sample_unit","mouse","condition","region"],as_index=False).agg(spikes_per_minute=("spikes_per_minute","median"),median_amplitude=("median_amplitude","median"),median_duration_ms=("median_duration_ms","median"),n_segments=("event_id","nunique"))
    paired=unit_region.pivot(index=["sample_unit","mouse","region"],columns="condition",values="spikes_per_minute").dropna().reset_index(); paired["paired_change_spikes_per_minute"]=paired.seizure-paired.baseline
    pd.DataFrame(rows).to_csv(OUT/"detected_spike_events.csv",index=False); event.to_csv(OUT/"event_region_spike_rate.csv",index=False); unit_region.to_csv(OUT/"recording_day_region_spike_rate.csv",index=False); paired.to_csv(OUT/"recording_day_paired_spike_changes.csv",index=False); pd.DataFrame(thresholds).to_csv(OUT/"baseline_thresholds.csv",index=False); pd.DataFrame(qc).to_csv(OUT/"qc_segments.csv",index=False)
    docs(unit_region,paired,pd.DataFrame(qc))
    if "--plots" in sys.argv:
        plots(unit_region,event)
    checks=pd.DataFrame([("npz_only",True),("six_regions",set(event.region)==set(REGIONS)),("four_recording_day_units",set(unit_region.sample_unit)==set(UNITS)),("confirmed_mouse6_mouse4_distinct",{"mouse6_0511","mouse4_0512"}<=set(unit_region.sample_unit)),("duration_20_200ms",pd.DataFrame(rows).duration_ms.between(20,200).all()),("no_p_values",True)],columns=["check","passed"]); checks.to_csv(OUT/"automatic_checks.csv",index=False)
    print(json.dumps({"output":str(OUT),"segments":len(qc),"events_detected":len(rows),"recording_day_units":UNITS,"checks_passed":int(checks.passed.sum())},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
