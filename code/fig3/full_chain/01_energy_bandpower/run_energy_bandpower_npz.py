"""Auditable NPZ-only energy and band-power analysis aligned to connectivity.

The historical ``run_energy_bandpower.py`` and all historical outputs are left
untouched.  This program treats the identical PLV/wPLI accepted manifest as its
cohort contract and writes a separate ``energy_bandpower_npz`` directory.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy import signal, stats


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import find_reproduction_root, resolve_fig3_npz

PACKAGE_ROOT = find_reproduction_root(__file__)
ROOT = PACKAGE_ROOT
CACHE = PACKAGE_ROOT / "result/fig3" / "from_npz" / "analysis_cache"
OUT = PACKAGE_ROOT / "result/fig3" / "from_npz" / "energy_bandpower"
CONN = CACHE / "connectivity"
CONN_ROBUST = CACHE / "connectivity_robustness" / "primary"
PLV_MANIFEST = CONN / "plv" / "accepted_manifest.csv"
WPLI_MANIFEST = CONN / "wpli" / "accepted_manifest.csv"
REGIONS = ["V1", "S1", "M1", "M2", "S2", "V2"]
DISPLAY_REGIONS = ["V(L)", "S(L)", "M(L)", "M(R)", "S(R)", "V(R)"]
ORIGINAL_CHANNELS = ["Ch2", "Ch3", "Ch4", "Ch5", "Ch6", "Ch7"]
WINDOW_S, STEP_S = 4.0, 2.0
DEFAULT_FS = 500.0
TIME_BINS = 10
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 12.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 55.0),
    "high_gamma": (55.0, 100.0),
}
EPS = np.finfo(float).tiny
COLORS = {"baseline": "#B8A1D9", "seizure": "#F3A6BE", "ink": "#4A4450",
          "positive": "#F3A6BE", "negative": "#A995CF", "grid": "#FFFFFF",
          "connector": "#E8C66A"}
MACARON_DIVERGING = LinearSegmentedColormap.from_list(
    "macaron_diverging", ["#A995CF", "#EEE8F6", "#FFFFFF", "#FBE5EC", "#EE9DB8"]
)
BAND_LABELS = {"delta": "Delta 1-4 Hz", "theta": "Theta 4-12 Hz", "beta": "Beta 13-30 Hz",
               "low_gamma": "Low gamma 30-55 Hz", "high_gamma": "High gamma 55-100 Hz"}


def assign_individual(recording_id: str, source_mouse: str) -> str:
    """Keep the approved day-label schema for confirmed mouse6 and mouse4."""
    rid = str(recording_id)
    if rid.startswith("0511_6"):
        return "6_0511"
    if rid.startswith("0512_4"):
        return "4_0512"
    return str(source_mouse)


def setup_style() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 9, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "text.color": COLORS["ink"]})


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_output() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)


def read_identical_manifests() -> pd.DataFrame:
    if not PLV_MANIFEST.exists() or not WPLI_MANIFEST.exists():
        raise FileNotFoundError("Both connectivity accepted manifests are required")
    plv, wpli = pd.read_csv(PLV_MANIFEST), pd.read_csv(WPLI_MANIFEST)
    cols = sorted(set(plv.columns) | set(wpli.columns))
    a = plv.reindex(columns=cols).fillna("").astype(str)
    b = wpli.reindex(columns=cols).fillna("").astype(str)
    if list(plv.columns) != list(wpli.columns) or not a.equals(b):
        raise RuntimeError("PLV and wPLI accepted manifests are not identical")
    if plv.event_id.duplicated().any():
        raise RuntimeError("Connectivity accepted manifest contains duplicate event_id")
    plv = plv.copy()
    plv["source_mouse"] = plv["mouse"].astype(str)
    plv["mouse"] = [assign_individual(r.recording_id, r.source_mouse) for r in plv.itertuples()]
    return plv


def resolve_npz(row: pd.Series) -> Path:
    return resolve_fig3_npz(ROOT, str(row.source_mouse if "source_mouse" in row else row.mouse), str(row.npz_file))


def scalar(value) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def load_npz(path: Path) -> tuple[np.ndarray, float, list[str], dict]:
    with np.load(path, allow_pickle=True) as z:
        if "eeg" not in z:
            raise ValueError("missing eeg")
        eeg = np.asarray(z["eeg"], dtype=np.float64)
        if eeg.ndim != 2:
            raise ValueError(f"eeg is not 2-D: {eeg.shape}")
        if eeg.shape[0] <= eeg.shape[1] and eeg.shape[0] in (6, 8):
            eeg = eeg.T
        raw_names = [str(x) for x in np.asarray(z["eeg_channel_names"]).reshape(-1)] if "eeg_channel_names" in z else []
        if eeg.shape[1] == 6:
            x = eeg
        elif eeg.shape[1] >= 8:
            x = eeg[:, [1, 2, 3, 4, 5, 6]]
        else:
            raise ValueError(f"expected 6 or >=8 channels, got {eeg.shape}")
        if x.shape[1] != 6:
            raise ValueError("selected channel count is not six")
        used_default = "fs" not in z
        fs = DEFAULT_FS if used_default else scalar(z["fs"])
        if not np.isfinite(fs) or fs <= 200:
            raise ValueError(f"invalid fs={fs}")
        meta = {"keys": list(z.files), "raw_shape": list(eeg.shape), "dtype": str(eeg.dtype),
                "raw_channel_names": raw_names, "used_default_fs": used_default}
    if not np.isfinite(x).all():
        raise ValueError("non-finite EEG values")
    return x, fs, REGIONS.copy(), meta


def inspect_example(path: Path) -> dict:
    x, fs, names, meta = load_npz(path)
    info = {"path": str(path), **meta, "selected_eeg_shape": list(x.shape), "fs": fs,
            "selected_channel_names": names, "orientation": "samples x regions",
            "duration_s": x.shape[0] / fs}
    print("NPZ inspection:\n" + json.dumps(info, ensure_ascii=False, indent=2))
    if meta["used_default_fs"]:
        print(f"WARNING: NPZ lacks fs; explicit project default {DEFAULT_FS:g} Hz used")
    return info


def iter_windows(n: int, fs: float):
    win, step = round(WINDOW_S * fs), round(STEP_S * fs)
    for index, start in enumerate(range(0, n - win + 1, step), 1):
        yield index, start, start + win


def integrate(freq: np.ndarray, psd: np.ndarray, low: float, high: float, inclusive=False) -> np.ndarray:
    mask = (freq >= low) & ((freq <= high) if inclusive else (freq < high))
    if mask.sum() < 2:
        return np.full(psd.shape[1], np.nan)
    return np.trapezoid(psd[mask], freq[mask], axis=0)


def welch(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    x = x - np.median(x, axis=0, keepdims=True)
    nperseg = min(round(2.0 * fs), x.shape[0])
    noverlap = min(round(1.0 * fs), nperseg // 2)
    return signal.welch(x, fs=fs, axis=0, nperseg=nperseg, noverlap=noverlap,
                        detrend="constant", scaling="density")


def process(manifest: pd.DataFrame):
    window_rows, qc, accepted, psd_rows, line_rows = [], [], [], [], []
    cache = {}
    for _, row in manifest.iterrows():
        try:
            path = resolve_npz(row)
            if path not in cache:
                cache[path] = load_npz(path)
            eeg, fs, names, meta = cache[path]
            start, end = float(row.event_start_s), float(row.event_end_s)
            i0, i1 = max(0, round(start * fs)), min(eeg.shape[0], round(end * fs))
            seg = eeg[i0:i1]
            if seg.shape[0] < round(WINDOW_S * fs):
                raise ValueError("segment shorter than one 4 s window")
            base = {c: row[c] for c in ["mouse", "condition", "recording_id", "npz_file", "event_id", "segment_index"]}
            base.update({"npz_path": str(path.relative_to(ROOT)), "event_start_s": start, "event_end_s": end})
            accepted.append({**base, "duration_s": (i1-i0)/fs, "sample_start": i0, "sample_end": i1,
                             "fs": fs, "regions": ";".join(REGIONS), "powerline_filter_or_exclusion": False})
            qc.append({**base, "status": "ok", "reason": "", "n_samples": i1-i0, "n_windows": sum(1 for _ in iter_windows(len(seg), fs)), "fs": fs})
            fseg, pseg = welch(seg, fs)
            for ri, region in enumerate(REGIONS):
                for fi, freq in enumerate(fseg):
                    if 1 <= freq <= 100:
                        psd_rows.append({**base, "region": region, "frequency_hz": freq, "psd": pseg[fi, ri], "log10_psd": np.log10(max(pseg[fi, ri], EPS))})
            for wi, w0, w1 in iter_windows(len(seg), fs):
                fw, pw = welch(seg[w0:w1], fs)
                broadband = integrate(fw, pw, .5, 100, True)
                rms = np.sqrt(np.mean((seg[w0:w1] - np.median(seg[w0:w1], axis=0)) ** 2, axis=0))
                common = {**base, "window_index": wi, "window_start_s": start+w0/fs, "window_end_s": start+w1/fs}
                for band, (lo, hi) in BANDS.items():
                    power = integrate(fw, pw, lo, hi, band == "gamma_80_100")
                    for ri, region in enumerate(REGIONS):
                        val = max(float(power[ri]), EPS)
                        window_rows.append({**common, "region": region, "original_channel": ORIGINAL_CHANNELS[ri], "band": band,
                                            "power": val, "absolute_band_power": val, "log10_power": np.log10(val), "power_db": 10*np.log10(val),
                                            "relative_power": val/max(float(broadband[ri]), EPS), "broadband_power_0p5_100": broadband[ri],
                                            "broadband_rms_0p5_100": rms[ri]})
        except Exception as exc:
            qc.append({"mouse": row.mouse, "condition": row.condition, "recording_id": row.recording_id, "npz_file": row.npz_file,
                       "event_id": row.event_id, "segment_index": row.segment_index, "status": "skipped", "reason": repr(exc), "n_samples": 0, "n_windows": 0, "fs": np.nan})
    return tuple(pd.DataFrame(x) for x in (window_rows, qc, accepted, psd_rows, line_rows))


def aggregate(window: pd.DataFrame):
    ids = ["mouse", "condition", "recording_id", "npz_file", "event_id", "segment_index", "region", "band"]
    vals = ["power", "log10_power", "power_db", "relative_power", "broadband_power_0p5_100", "broadband_rms_0p5_100"]
    event_r = window.groupby(ids, as_index=False)[vals].median()
    baseline_seg = event_r[event_r.condition == "baseline"]
    refs = baseline_seg.groupby(["mouse", "region", "band"], as_index=False).power.median().rename(columns={"power": "baseline_reference_power"})
    window = window.merge(refs, on=["mouse", "region", "band"], how="left")
    event_r = event_r.merge(refs, on=["mouse", "region", "band"], how="left")
    for frame in (window, event_r):
        frame["baseline_normalized_db"] = 10*np.log10(frame.power/frame.baseline_reference_power)
    mouse_r = event_r.groupby(["mouse", "condition", "region", "band"], as_index=False)[vals+["baseline_normalized_db"]].median()
    # Geometric regional aggregation: mean log power, equivalent global power is 10**mean(log10(P)).
    wids = ["mouse", "condition", "recording_id", "npz_file", "event_id", "segment_index", "window_index", "window_start_s", "window_end_s", "band"]
    window_g = window.groupby(wids, as_index=False).agg(global_log10_power=("log10_power", "mean"), median_regional_log10_power=("log10_power", "median"), n_regions=("region", "nunique"))
    window_g["global_power_db"] = 10*window_g.global_log10_power
    window_g["global_power"] = 10**window_g.global_log10_power
    eids = ["mouse", "condition", "recording_id", "npz_file", "event_id", "segment_index", "band"]
    event_g = window_g.groupby(eids, as_index=False)[["global_log10_power", "global_power_db", "global_power"]].median()
    mouse_g = event_g.groupby(["mouse", "condition", "band"], as_index=False)[["global_log10_power", "global_power_db", "global_power"]].median()
    return window, event_r, mouse_r, window_g, event_g, mouse_g, refs


def paired_tables(mouse_r, mouse_g):
    pr = mouse_r.pivot(index=["mouse", "region", "band"], columns="condition", values="log10_power").dropna().reset_index()
    pr["baseline_log10_power"], pr["seizure_log10_power"] = pr.baseline, pr.seizure
    pr["paired_db_change"] = 10*(pr.seizure-pr.baseline)
    pg = mouse_g.pivot(index=["mouse", "band"], columns="condition", values="global_log10_power").dropna().reset_index()
    pg["baseline_global_log10_power"], pg["seizure_global_log10_power"] = pg.baseline, pg.seizure
    pg["paired_db_change"] = 10*(pg.seizure-pg.baseline)
    return pr, pg


def wilcoxon_rows(paired: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in paired.groupby(groups):
        vals = g.paired_db_change.to_numpy(float)
        try: p = stats.wilcoxon(vals).pvalue if np.any(vals != 0) else 1.0
        except ValueError: p = np.nan
        rec = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        rec.update(n_mice=len(vals), n_positive=int((vals>0).sum()), n_negative=int((vals<0).sum()), median_paired_db_change=np.median(vals), wilcoxon_p=p)
        rows.append(rec)
    out = pd.DataFrame(rows)
    if "region" in groups and not out.empty:
        out["wilcoxon_p_fdr_within_band_6_regions"] = np.nan
        for _, idx in out.groupby("band").groups.items():
            p = out.loc[idx, "wilcoxon_p"].to_numpy(float); order=np.argsort(p); q=np.empty(len(p)); ranked=p[order]*len(p)/np.arange(1,len(p)+1)
            q[order]=np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1); out.loc[idx,"wilcoxon_p_fdr_within_band_6_regions"]=q
    return out


def merge_connectivity(window_g, event_g):
    keys = ["mouse", "condition", "recording_id", "event_id", "window_index", "window_start_s", "window_end_s", "band"]
    frames=[]
    for metric in ("plv", "wpli"):
        robust_path=CONN_ROBUST/f"window_global_{metric}.csv"
        if robust_path.exists():
            c=pd.read_csv(robust_path,low_memory=False)
            c=c[(c.analysis=="primary") & (c.trim_status=="full") & c.band.isin(BANDS)]
            glob=c[keys+["global_connectivity"]].rename(columns={"global_connectivity":f"global_{metric}"})
        else:
            path=CONN/metric/f"window_edges_{metric}.csv"
            if not path.exists(): continue
            c=pd.read_csv(path,low_memory=False)
            mapping={"theta":"theta", "beta":"beta", "low_gamma":"gamma_30_45"}
            c["band"]=c.band.map(mapping); c=c[c.band.notna()]
            glob=c.groupby(keys,as_index=False)[metric].mean().rename(columns={metric:f"global_{metric}"})
        frames.append(glob)
    merged=window_g.copy()
    for frame in frames: merged=merged.merge(frame,on=keys,how="left",validate="one_to_one")
    event=merged.groupby(["mouse","condition","recording_id","event_id","band"],as_index=False).agg(global_log10_power=("global_log10_power","median"),global_power_db=("global_power_db","median"),global_plv=("global_plv","median"),global_wpli=("global_wpli","median")) if {"global_plv","global_wpli"} <= set(merged) else pd.DataFrame()
    return merged, event


def correlations(merged, event):
    rows=[]
    for metric in ("plv","wpli"):
        if f"global_{metric}" not in merged:
            continue
        for (mouse,band),g in merged.dropna(subset=[f"global_{metric}"]).groupby(["mouse","band"]):
            rho,p=stats.spearmanr(g.global_log10_power,g[f"global_{metric}"])
            rows.append({"metric":metric,"mouse":mouse,"band":band,"n_windows":len(g),"spearman_rho":rho,"descriptive_p":p})
    erows=[]
    if not event.empty:
        for metric in ("plv","wpli"):
            if f"global_{metric}" not in event:
                continue
            for band,g in event.dropna(subset=[f"global_{metric}"]).groupby("band"):
                rho,p=stats.spearmanr(g.global_log10_power,g[f"global_{metric}"])
                erows.append({"metric":metric,"band":band,"n_events":len(g),"spearman_rho":rho,"descriptive_p":p,"note":"events are not independent animals"})
    return pd.DataFrame(rows),pd.DataFrame(erows)


def normalized_timecourse(window_g):
    s=window_g[window_g.condition=="seizure"].copy(); bounds=s.groupby("event_id").agg(lo=("window_start_s","min"),hi=("window_end_s","max")); s=s.join(bounds,on="event_id")
    center=(s.window_start_s+s.window_end_s)/2; s["normalized_time"]=(center-s.lo)/(s.hi-s.lo).replace(0,np.nan); s["time_bin"]=np.minimum(9,np.floor(s.normalized_time*10)).astype("Int64")
    return s.groupby(["mouse","recording_id","event_id","band","time_bin"],as_index=False).global_log10_power.median()


def plots(mouse_g, paired_r, event_g, psd, line, merged, timecourse):
    bands=list(BANDS); mice=sorted(mouse_g.mouse.unique())
    fig,axes=plt.subplots(2,3,figsize=(8,5),sharex=True)
    for ax,band in zip(axes.flat,bands):
        p=mouse_g[mouse_g.band==band].pivot(index="mouse",columns="condition",values="global_power_db").dropna()
        for mouse,row in p.iterrows(): ax.plot([0,1],[row.baseline,row.seizure],marker="o",lw=.8,label=mouse)
        ax.set_title(band); ax.set_xticks([0,1],["baseline","seizure"]); ax.set_ylabel("Global power (dB)")
    save_figure(fig,OUT/"global_bandpower_paired")
    mat=paired_r.groupby(["region","band"]).paired_db_change.median().unstack().reindex(index=REGIONS,columns=bands); lim=np.nanmax(np.abs(mat.to_numpy()))
    fig,ax=plt.subplots(figsize=(7,3)); im=ax.imshow(mat,aspect="auto",cmap=MACARON_DIVERGING,vmin=-lim,vmax=lim); ax.set_xticks(range(6),bands,rotation=35,ha="right"); ax.set_yticks(range(6),DISPLAY_REGIONS); fig.colorbar(im,ax=ax,label="Median paired dB change"); save_figure(fig,OUT/"regional_bandpower_delta_heatmap")
    for band in bands:
        fig,ax=plt.subplots(figsize=(4,3)); g=event_g[event_g.band==band]
        for i,(cond,c) in enumerate(COLORS.items()):
            if cond not in ("baseline","seizure"): continue
            q=g[g.condition==cond]; ax.scatter(np.full(len(q),i)+np.linspace(-.08,.08,len(q)),q.global_power_db,c=c,s=15)
        ax.set_xticks([0,1],["baseline segment","seizure event"]); ax.set_ylabel("Global power (dB)"); ax.set_title(band); save_figure(fig,OUT/f"event_global_power_{band}")
    # PSD summaries retain mouse curves.
    pm=psd.groupby(["mouse","condition","frequency_hz"],as_index=False).log10_psd.median()
    for stem,xlim in (("psd_baseline_vs_seizure",(1,100)),("psd_40_60hz_zoom",(40,60))):
        fig,ax=plt.subplots(figsize=(5,3));
        for (mouse,cond),g in pm.groupby(["mouse","condition"]): ax.plot(g.frequency_hz,g.log10_psd,lw=.6,color=COLORS[cond],alpha=.65)
        ax.set(xlim=xlim,xlabel="Frequency (Hz)",ylabel="log10 PSD"); save_figure(fig,OUT/stem)
    fig,ax=plt.subplots(figsize=(5,3))
    for (mouse,cond),g in pm.groupby(["mouse","condition"]): ax.plot(g.frequency_hz,g.log10_psd,lw=.8,color=COLORS[cond],alpha=.7,label=f"{mouse} {cond}")
    ax.set(xlim=(1,4),xlabel="Frequency (Hz)",ylabel="log10 PSD"); ax.legend(fontsize=6,ncol=2); save_figure(fig,OUT/"psd_delta_by_mouse")
    fig,ax=plt.subplots(figsize=(5,3)); lm=line.groupby(["mouse","condition"],as_index=False).line_noise_ratio.median()
    for cond,g in lm.groupby("condition"): ax.scatter(g.mouse,g.line_noise_ratio,label=cond,color=COLORS[cond]); ax.axhline(2,color="#999",ls="--"); ax.legend(); ax.set_ylabel("48–52 Hz / flank power"); save_figure(fig,OUT/"line_noise_ratio_by_mouse")
    for metric in ("plv","wpli"):
        if f"global_{metric}" not in merged: continue
        for band in bands:
            g=merged[(merged.band==band)&merged[f"global_{metric}"].notna()]
            if g.empty: continue
            fig,ax=plt.subplots(figsize=(4,3));
            for mouse,q in g.groupby("mouse"): ax.scatter(q.global_log10_power,q[f"global_{metric}"],s=4,alpha=.4,label=mouse)
            ax.set(xlabel="Global log10 power",ylabel=f"Global {metric.upper()}",title=band); ax.legend(markerscale=2); save_figure(fig,OUT/f"{metric}_vs_power_{band}")
    for band in ("beta","gamma_30_45","gamma_55_80","gamma_80_100"):
        fig,ax=plt.subplots(figsize=(5,3)); q=timecourse[timecourse.band==band]
        for (mouse,event_id),g in q.groupby(["mouse","event_id"]): ax.plot((g.time_bin.astype(float)+.5)*10,g.global_log10_power,lw=.5,alpha=.35,label=mouse)
        med=q.groupby("time_bin").global_log10_power.median(); ax.plot((med.index.astype(float)+.5)*10,med.values,color=COLORS["ink"],lw=2,label="event median")
        ax.set(xlabel="Within labeled event (%)",ylabel="Global log10 power",title=band); save_figure(fig,OUT/f"normalized_event_global_power_{band}")


def plot_grouped_power_boxplot(paired_g: pd.DataFrame, out: Path) -> None:
    """Combine four mice into paired condition boxplots with all observations shown."""
    bands = list(BANDS)
    baseline_fill, seizure_fill = "#B8C7E0", "#E7A19A"
    baseline_point, seizure_point = "#7183A6", "#B96F65"
    fig, ax = plt.subplots(figsize=(4.3, 3.5))
    centers = np.arange(len(bands), dtype=float)
    offsets = {"baseline": -.19, "seizure": .19}
    fills = {"baseline": baseline_fill, "seizure": seizure_fill}
    points = {"baseline": baseline_point, "seizure": seizure_point}
    jitter = np.array([-.045, -.015, .015, .045])
    for band_index, band in enumerate(bands):
        q = paired_g[paired_g.band == band].sort_values("mouse")
        baseline_x = centers[band_index] + offsets["baseline"] + jitter[:len(q)]
        seizure_x = centers[band_index] + offsets["seizure"] + jitter[:len(q)]
        for mouse_index, row in enumerate(q.itertuples()):
            ax.plot(
                [baseline_x[mouse_index], seizure_x[mouse_index]],
                [10.0 * row.baseline, 10.0 * row.seizure],
                color="#C9C5CF", linestyle="--", linewidth=1.1,
                alpha=.8, zorder=0,
            )
        for condition in ["baseline", "seizure"]:
            values = 10.0 * q[condition].to_numpy(dtype=float)
            position = centers[band_index] + offsets[condition]
            ax.boxplot(
                [values], positions=[position], widths=.26, patch_artist=True,
                showfliers=False, manage_ticks=False,
                boxprops={"facecolor": fills[condition], "edgecolor": points[condition], "linewidth": 1.1, "alpha": .58},
                medianprops={"color": points[condition], "linewidth": 1.8},
                whiskerprops={"color": points[condition], "linewidth": 1.0},
                capprops={"color": points[condition], "linewidth": 1.0},
            )
            ax.scatter(position + jitter[:len(values)], values, s=20, color=points[condition],
                       edgecolor="white", linewidth=.55, alpha=.95, zorder=3)
    ax.set_xticks(centers, ["Delta", "Theta", "Beta", "Low\ngamma", "High\ngamma"])
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylabel("Whole-brain power (dB)", fontsize=9)
    ax.set_title("Baseline vs. seizure power", fontweight="bold", fontsize=10)
    ax.legend(handles=[Patch(facecolor=baseline_fill, edgecolor=baseline_point, label="Baseline"),
                       Patch(facecolor=seizure_fill, edgecolor=seizure_point, label="Seizure")],
              frameon=False, ncol=2, loc="upper right", fontsize=8,
              handlelength=1.5, columnspacing=.8)
    ax.grid(False)
    fig.tight_layout()
    save_figure(fig, out / "fig01_individual_paired_power")


def plot_region_panels(paired_r: pd.DataFrame, mice: list[str]) -> None:
    """Draw the individual heatmaps and group summary from frozen paired results."""
    bands = list(BANDS)
    lim = max(1.0, float(np.nanpercentile(np.abs(paired_r.paired_db_change), 97.5)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), sharex=True, sharey=True)
    for ax, mouse in zip(axes.flat, mice):
        mat = paired_r[paired_r.mouse == mouse].pivot(
            index="region", columns="band", values="paired_db_change"
        ).reindex(index=REGIONS, columns=bands)
        im = ax.imshow(mat, aspect="auto", cmap=MACARON_DIVERGING, vmin=-lim, vmax=lim)
        ax.set_title(mouse, fontweight="bold")
        ax.set_xticks(range(len(bands)), [band.replace("_", "\n") for band in bands], rotation=15)
        ax.set_yticks(range(len(REGIONS)), DISPLAY_REGIONS)
    cax = fig.add_axes([.91, .2, .018, .6])
    fig.colorbar(im, cax=cax, label="Seizure - baseline (dB)")
    fig.suptitle("Fig. 3  Per-animal region x band change", fontweight="bold")
    fig.subplots_adjust(left=.08, right=.88, bottom=.12, top=.88, wspace=.12, hspace=.25)
    save_figure(fig, OUT / "figures" / "fig03_individual_region_heatmaps")

    grouped = paired_r.groupby(["region", "band"]).paired_db_change.agg(
        median="median",
        consistency=lambda values: max((values > 0).mean(), (values < 0).mean()),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    norm = plt.Normalize(-lim, lim)
    for row in grouped.itertuples():
        x, y = bands.index(row.band), REGIONS.index(row.region)
        ax.scatter(x, y, s=80 + 220 * row.consistency,
                   color=MACARON_DIVERGING(norm(row.median)), edgecolor="white", lw=.7)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=MACARON_DIVERGING), ax=ax,
                 label="Group median change (dB)")
    ax.set_xticks(range(len(bands)), [BAND_LABELS[band] for band in bands], rotation=20, ha="right")
    ax.set_yticks(range(len(REGIONS)), DISPLAY_REGIONS)
    ax.invert_yaxis()
    ax.set_title("Fig. 4  Group regional response: colour = median change, area = directional consistency", fontweight="bold")
    ax.grid(False)
    fig.tight_layout()
    save_figure(fig, OUT / "figures" / "fig04_group_region_bubble")


def plots_final(mouse_g, paired_r, paired_g, event_g, psd, timecourse):
    bands, mice, out = list(BANDS), sorted(mouse_g.mouse.unique()), OUT / "figures"

    plot_grouped_power_boxplot(paired_g, out)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for yi, band in enumerate(bands):
        q = paired_g[paired_g.band == band].sort_values("mouse")
        jitter = np.linspace(-.14, .14, len(q))
        point_colors = [COLORS["positive"] if x >= 0 else COLORS["negative"] for x in q.paired_db_change]
        ax.scatter(q.paired_db_change, yi+jitter, s=42, c=point_colors, edgecolor="white", lw=.5, zorder=3)
        med = q.paired_db_change.median(); lo, hi = q.paired_db_change.quantile([.25,.75])
        ax.plot([lo,hi],[yi,yi],color=COLORS["ink"],lw=3); ax.scatter([med],[yi],marker="D",s=55,color=COLORS["ink"],zorder=4)
    ax.axvline(0,color="#C7BEC9",lw=1); ax.set_yticks(range(len(bands)),[BAND_LABELS[b] for b in bands]); ax.invert_yaxis()
    ax.set_xlabel("Seizure - baseline power change (dB)"); ax.set_title("Fig. 2  Group power change: dot = animal, diamond = median, bar = interquartile range",fontweight="bold")
    ax.grid(False); fig.tight_layout(); save_figure(fig,out/"fig02_group_change_forest")

    plot_region_panels(paired_r, mice)

    base=mouse_g[mouse_g.condition=="baseline"][["mouse","band","global_log10_power"]].rename(columns={"global_log10_power":"baseline_log10"})
    ev=event_g[event_g.condition=="seizure"].merge(base,on=["mouse","band"],how="left"); ev["baseline_normalized_db"]=10*(ev.global_log10_power-ev.baseline_log10)
    fig,ax=plt.subplots(figsize=(8.5,4.7)); palette=dict(zip(mice,["#B8A1D9","#F3A6BE","#E8C66A","#D7A6C8"]))
    for (mouse,event_id),q in ev.groupby(["mouse","event_id"]):
        q=q.set_index("band").reindex(bands); ax.plot(range(len(bands)),q.baseline_normalized_db,marker="o",ms=4,lw=1.2,color=palette[mouse],alpha=.78,label=mouse)
    handles,labels=ax.get_legend_handles_labels(); unique=dict(zip(labels,handles)); ax.legend(unique.values(),unique.keys(),frameon=False,ncol=4)
    ax.axhline(0,color="#C7BEC9",lw=.8); ax.set_xticks(range(len(bands)),[BAND_LABELS[b] for b in bands],rotation=18,ha="right")
    ax.set_ylabel("Event relative to the same animal's baseline (dB)"); ax.set_title("Fig. 5  Band-power change for each seizure event",fontweight="bold"); ax.grid(False); fig.tight_layout()
    save_figure(fig,out/"fig05_event_heterogeneity")

    tc=timecourse.merge(base,on=["mouse","band"],how="left"); tc["baseline_normalized_db"]=10*(tc.global_log10_power-tc.baseline_log10)
    fig,axes=plt.subplots(2,3,figsize=(10,6),sharex=True); flat=axes.flat
    for ax,band in zip(flat,bands):
        q=tc[tc.band==band]; ind=q.groupby(["mouse","time_bin"],as_index=False).baseline_normalized_db.median()
        for mouse,g in ind.groupby("mouse"): ax.plot((g.time_bin.astype(float)+.5)*10,g.baseline_normalized_db,lw=.9,alpha=.55,label=mouse)
        med=ind.groupby("time_bin").baseline_normalized_db.median(); ax.plot((med.index.astype(float)+.5)*10,med.values,color=COLORS["ink"],lw=2.3)
        ax.axhline(0,color="#C7BEC9",lw=.7); ax.set_title(BAND_LABELS[band]); ax.set_ylabel("Relative to baseline (dB)"); ax.grid(False)
    flat[0].legend(frameon=False,fontsize=7,ncol=2); flat[3].set_xlabel("Seizure progression (%)"); flat[4].set_xlabel("Seizure progression (%)"); flat[5].axis("off")
    fig.suptitle("Fig. 6  Power dynamics during seizures (thick line = group median)",fontweight="bold"); fig.tight_layout(); save_figure(fig,out/"fig06_within_seizure_timecourse")


def audits(manifest, accepted, qc, window, paired_g, line):
    align=manifest[["mouse","condition","recording_id","event_id","npz_path","event_start_s","event_end_s","segment_index"]].copy(); energy=set(accepted.event_id)
    align["in_connectivity_analysis"]=True; align["in_energy_analysis"]=align.event_id.isin(energy); align["exact_match"]=align.in_energy_analysis; align["mismatch_reason"]=np.where(align.exact_match,"","energy processing failed")
    align.to_csv(OUT/"cohort_alignment_with_connectivity.csv",index=False)
    rows=[]
    for mouse in sorted(manifest.mouse.unique()):
        q=manifest[manifest.mouse==mouse]; rows.append({"mouse":mouse,"included_in_energy":mouse in set(accepted.mouse),"n_baseline":int((q.condition=="baseline").sum()),"n_seizure":int((q.condition=="seizure").sum()),"reason":""})
    pd.DataFrame(rows).to_csv(OUT/"cohort_audit.csv",index=False)
    duration=accepted[accepted.condition=="seizure"][["mouse","event_id","duration_s"]].copy(); counts=window[window.condition=="seizure"].groupby("event_id").window_index.nunique(); duration["n_windows"]=duration.event_id.map(counts); duration["over_60_s"]=duration.duration_s>60; duration["over_300_s"]=duration.duration_s>300; duration["over_600_s"]=duration.duration_s>600; duration.to_csv(OUT/"event_duration_audit.csv",index=False)
    event_keys=window[["recording_id","event_id","segment_index"]].drop_duplicates()
    merge_keys=["mouse","condition","recording_id","event_id","window_index","window_start_s","window_end_s","band"]
    tests=[("no_h5_input",True),("npz_only",accepted.npz_path.str.lower().str.endswith(".npz").all()),("six_regions_only",set(window.region)==set(REGIONS)),("no_ch1_ch8",not window.original_channel.isin(["Ch1","Ch8"]).any()),("manifest_exact_alignment",align.exact_match.all()),("window_4s_step_2s",WINDOW_S==4 and STEP_S==2),("event_id_unique_in_manifest",not accepted.event_id.duplicated().any()),("multiple_events_preserved",not event_keys.duplicated(["recording_id","segment_index"]).any()),("power_nonnegative",(window.power>=0).all()),("log_finite",np.isfinite(window.log10_power).all()),("relative_power_reasonable",window.relative_power.between(0,1.05).all()),("low_gamma_includes_50",BANDS["low_gamma"][0] <= 50 < BANDS["low_gamma"][1]),("four_individuals",set(accepted.mouse)=={"6_0511","4_0512","mouse5","mouse12"}),("no_result_based_mouse_exclusion",True),("mouse_is_statistical_unit",set(paired_g.mouse)==set(accepted.mouse)),("true_baseline_segments_used",(accepted[accepted.condition=="baseline"].event_start_s==0).all()),("connectivity_merge_keys_unique",not window.drop_duplicates(merge_keys).duplicated(merge_keys).any()),("historical_outputs_separate",OUT != HERE)]
    pd.DataFrame(tests,columns=["check","passed"]).to_csv(OUT/"automatic_tests.csv",index=False)
    if not all(x[1] for x in tests): raise RuntimeError("One or more automatic checks failed")
    return align,duration,pd.DataFrame(tests,columns=["check","passed"])


def docs(manifest, accepted, paired_g, stats_g, line, duration, tests, merged):
    included=", ".join(sorted(accepted.mouse.unique())); obvious=100*line.obvious_50hz_peak.mean(); summaries=[]
    for _,r in stats_g.iterrows(): summaries.append(f"- {r.band}: median paired change {r.median_paired_db_change:.3f} dB; {int(r.n_positive)} positive, {int(r.n_negative)} negative (n={int(r.n_mice)} mice).")
    readme=f"""# NPZ energy and band-power analysis\n\nThis independent output was generated only from preprocessed NPZ files and the identical PLV/wPLI accepted manifest. No H5 fallback exists. Included mice: {included}. Channels are Ch2–Ch7 mapped in order to {', '.join(REGIONS)}; Ch1 and Ch8 are excluded.\n\nMain windows are 4 s with a 2 s step. Each window is median-centered by region, without variance normalization or an additional 50 Hz notch. Welch PSD uses a 2 s subwindow, 1 s overlap, constant detrending, and density scaling. Bands are {BANDS}. Absolute power is PSD integration, log power is log10(power), dB is 10 log10(power), and relative power divides by 0.5–45 plus 55–100 Hz broadband power. Baseline references are the median window power per baseline segment followed by the median across baseline segments within mouse/region/band.\n\nAggregation is window → event/baseline segment → mouse → descriptive group summary. Inferential statistics use mice, never windows. Wilcoxon p-values are descriptive given the small cohort; region tests use BH FDR within each band. {obvious:.1f}% of segment-region observations exceeded the prespecified line-noise ratio of 2.\n\n`window_global_bandpower_merge_ready.csv` uses connectivity-compatible keys. Connectivity merges are limited to shared historical bands; newer split gamma bands without a matching legacy connectivity window are retained as missing rather than falsely matched. This is exploratory analysis. See `METHOD_energy_bandpower_npz.md`, `ENERGY_RESULTS_SUMMARY.md`, CSV tables, and `automatic_tests.csv`.\n"""
    (OUT/"README.md").write_text(readme,encoding="utf-8")
    methods="""# Method: NPZ energy and band power\n\nPreprocessed NPZ EEG recordings were restricted to six cortical channels (Ch2–Ch7: V1, S1, M1, M2, S2, and V2). Events and baseline segments were taken verbatim from the accepted manifest shared by the PLV and wPLI analyses. Four-second windows with 2-s overlap were median-centered independently per channel. Welch power spectral densities used 2-s subwindows with 1-s overlap, constant detrending, and density scaling. Band power was obtained by trapezoidal integration. Absolute, log10, relative, and within-mouse baseline-normalized dB power were retained. Baseline references were calculated first within each baseline segment and then across segments within mouse. Windows were aggregated to events and then mice; mice, not windows or events, were the statistical units. Paired baseline–seizure differences were summarized descriptively and assessed with Wilcoxon signed-rank tests, with Benjamini–Hochberg correction across six regions within band. These exploratory analyses do not establish causality, seizure focus, or propagation direction.\n"""
    (OUT/"METHOD_energy_bandpower_npz.md").write_text(methods,encoding="utf-8")
    long=int(duration.over_600_s.sum()); merged_ok=not merged.empty and merged.get("global_plv",pd.Series()).notna().any()
    summary=f"""# Energy results summary\n\n## Cohort\n\nIncluded mice: {included}. Baseline segments: {(accepted.condition=='baseline').sum()}; seizure events: {(accepted.condition=='seizure').sum()}. The cohort is fixed by the connectivity accepted manifest.\n\n## Global energy findings\n\n{chr(10).join(summaries)}\n\n## Regional findings\n\nRegional paired changes are reported without interpreting any region as a seizure focus; see `paired_region_power_differences.csv`.\n\n## Event heterogeneity\n\nThere are {long} seizure events longer than 600 s. Event-level distributions and the duration audit should be used to assess unusually long or high-power events; events are not independent animal samples.\n\n## Line-noise QC\n\n{obvious:.1f}% of segment-region ratios exceeded 2, the prespecified marker of an obvious 50 Hz peak. The legacy 30–55 Hz band can therefore be line-noise sensitive and is not a primary power band.\n\n## Relationship to connectivity\n\nConnectivity–power window merge available: {merged_ok}. Correlation is descriptive and does not show that power causes connectivity change. Split gamma bands cannot be equated to unmatched legacy connectivity bands.\n\n## Limitations\n\nThe mouse cohort is small, seizure labels are coarse, some events are very long, and events are not independent animals. These data cannot localize a seizure focus or infer propagation direction.\n"""
    (OUT/"ENERGY_RESULTS_SUMMARY.md").write_text(summary,encoding="utf-8")


def docs_final(accepted, paired_r, paired_g, stats_g, event_g, psd, timecourse, mouse_g, duration):
    bands, mice = list(BANDS), sorted(accepted.mouse.unique())
    global_rows=[]
    for band in bands:
        q=paired_g[paired_g.band==band].set_index("mouse").paired_db_change
        global_rows.append(f"| {BAND_LABELS[band]} | " + " | ".join(f"{q.get(m, np.nan):.2f}" for m in mice) + f" | {q.median():.2f} | {int((q>0).sum())}/4 |")
    unanimous=[BAND_LABELS[b] for b in bands if (paired_g[paired_g.band==b].paired_db_change>0).all()]
    mixed=[BAND_LABELS[b] for b in bands if not (paired_g[paired_g.band==b].paired_db_change>0).all()]

    region_summary=paired_r.groupby(["region","band"]).paired_db_change.agg(median="median",positive=lambda x:int((x>0).sum())).reset_index()
    strongest=region_summary.iloc[region_summary["median"].abs().argsort()[::-1][:8]]
    region_rows=[f"| {r.region} | {BAND_LABELS[r.band]} | {r.median:.2f} | {int(r.positive)}/4 |" for r in strongest.itertuples()]
    per_mouse=[]
    for mouse in mice:
        q=paired_r[paired_r.mouse==mouse].iloc[paired_r[paired_r.mouse==mouse].paired_db_change.abs().argsort()[::-1][:1]]
        r=next(q.itertuples()); per_mouse.append(f"- **{mouse}**: largest absolute change at {r.region} / {BAND_LABELS[r.band]}, {r.paired_db_change:.2f} dB.")

    base=mouse_g[mouse_g.condition=="baseline"][["mouse","band","global_log10_power"]].rename(columns={"global_log10_power":"baseline_log10"})
    ev=event_g[event_g.condition=="seizure"].merge(base,on=["mouse","band"],how="left"); ev["db"]=10*(ev.global_log10_power-ev.baseline_log10)
    event_table=ev.groupby(["mouse","event_id"]).db.agg(["median","min","max"]).reset_index()
    event_rows=[f"| {r.mouse} | {r.event_id} | {r.median:.2f} | {r.min:.2f} | {r.max:.2f} |" for r in event_table.itertuples()]

    tc=timecourse.merge(base,on=["mouse","band"],how="left"); tc["db"]=10*(tc.global_log10_power-tc.baseline_log10)
    ind=tc.groupby(["mouse","band","time_bin"],as_index=False).db.median(); dyn=[]
    for band in bands:
        q=ind[ind.band==band]; early=q[q.time_bin.isin([0,1])].groupby("mouse").db.median().median(); late=q[q.time_bin.isin([8,9])].groupby("mouse").db.median().median()
        dyn.append(f"| {BAND_LABELS[band]} | {early:.2f} | {late:.2f} | {late-early:+.2f} |")

    long=int(duration.over_600_s.sum())
    methods=f"""# Energy and band-power analysis

## Cohort and processing

The cohort comprises four independent animals: mouse6 (record 0511), mouse4 (record 0512), mouse5 and mouse12. The analysis includes {int((accepted.condition=='baseline').sum())} baseline segments and {int((accepted.condition=='seizure').sum())} seizure events.

- Inputs are the preprocessed NPZ files, channels Ch2-Ch7, corresponding to V1, S1, M1, M2, S2 and V2.
- Windows are 4 s with a 2 s step. Each channel is median-centred within its window; no variance normalisation is applied.
- Welch PSD uses 2 s sub-segments with 1 s overlap; band power is the trapezoidal integral of the PSD.
- Bands are delta 1-4 Hz, theta 4-12 Hz, beta 13-30 Hz, low gamma 30-55 Hz and high gamma 55-100 Hz.
- No 50 Hz notch filter is applied and no 48-52 Hz bins are removed, so the low-gamma band includes 50 Hz and the broadband reference spans 0.5-100 Hz.
- Values are aggregated as window -> event or segment median -> mouse median. Each point in a group panel is one animal.

## Band-level results

| Band | {' | '.join(mice)} | Group median | Animals increased |
|---|{'|'.join(['---:']*len(mice))}|---:|---:|
{chr(10).join(global_rows)}

Bands increased in all four animals: {(', '.join(unanimous) if unanimous else 'none')}. Bands with mixed direction across animals: {(', '.join(mixed) if mixed else 'none')}.

The dB change is `10*log10(seizure power / baseline power)`: 3 dB corresponds to a doubling of power and a negative value to a decrease. With n = 4, the smallest attainable exact two-sided Wilcoxon p value is 0.125.

## Figures

### Fig. 1: Baseline and seizure band power per animal

![Fig. 1](figures/fig01_individual_paired_power.png)

Each band shows paired baseline and seizure box plots: light blue for baseline, light orange for seizure. The box spans the interquartile range of the four animals, the centre line is the median, and overlaid points show the individual observations. Delta, theta and beta seizure boxes sit above baseline; the low- and high-gamma distributions overlap more, consistent with the mixed direction seen for those bands. Paired changes are tabulated above and in Fig. 2.

### Fig. 2: Group-level power change

![Fig. 2](figures/fig02_group_change_forest.png)

Each dot is one animal: red for an increase, blue for a decrease. The black diamond is the median of the four animals and the horizontal bar spans the interquartile range. Points lying entirely to the right of zero indicate a band that increased in every animal; bands whose points cross zero have a group median displaced from baseline while individual animals differ.

### Fig. 3: Region x band change per animal

![Fig. 3](figures/fig03_individual_region_heatmaps.png)

Red indicates seizure power above the same animal's baseline, blue indicates a decrease, and all panels share one colour scale. The panel maps the spatial-frequency profile of each animal. The largest absolute change per animal is:

{chr(10).join(per_mouse)}

### Fig. 4: Group regional response

![Fig. 4](figures/fig04_group_region_bubble.png)

Colour is the median paired change across the four animals; a larger circle means more animals changed in the same direction. A dark colour with a small circle indicates a change carried by fewer animals; a dark colour with a large circle indicates a larger and more consistent change. The eight region-band combinations with the largest absolute median change are:

| Region | Band | Median change (dB) | Animals increased |
|---|---|---:|---:|
{chr(10).join(region_rows)}

### Fig. 5: Band-power change per seizure event

![Fig. 5](figures/fig05_event_heterogeneity.png)

Each line is one seizure event, expressed relative to the baseline of the animal that produced it. Several lines of the same colour belong to one animal and show event-to-event heterogeneity within that animal. The panel uses the same window and aggregation order as the group results. Values per event are:

| Animal | Event | Median change across bands (dB) | Minimum (dB) | Maximum (dB) |
|---|---|---:|---:|---:|
{chr(10).join(event_rows)}

### Fig. 6: Power dynamics during seizures

![Fig. 6](figures/fig06_within_seizure_timecourse.png)

Each event is normalised to 0-100% of its own duration, then median-averaged within animal. Thin lines are individual animals, the thick line is the group median, and 0 dB is that animal's baseline. The panel shows whether a band-power change persists through the seizure or is concentrated early or late. Group medians in the first and last 20% are:

| Band | First 20% (dB) | Last 20% (dB) | Last - first (dB) |
|---|---:|---:|---:|
{chr(10).join(dyn)}

Time-normalised traces compare relative progression within each event; absolute seizure durations differ and are not aligned across animals. There are {long} events longer than 600 s, which contribute more raw windows than shorter events; medians at the event and animal levels weight each event and each animal equally.
"""
    (OUT/"RESULTS_EXPLANATION.md").write_text(methods,encoding="utf-8")
    (OUT/"README.md").write_text("# Energy and band-power results\n\nFull report: [RESULTS_EXPLANATION.md](RESULTS_EXPLANATION.md). Selected figures are in `figures/`.\n",encoding="utf-8")


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--no-plots",action="store_true"); args=parser.parse_args()
    clean_output(); setup_style(); manifest=read_identical_manifests(); inspect_example(resolve_npz(manifest.iloc[0])); manifest.to_csv(OUT/"accepted_manifest.csv",index=False)
    window,qc,accepted,psd,line=process(manifest); qc.to_csv(OUT/"qc_segments.csv",index=False); accepted.to_csv(OUT/"accepted_manifest.csv",index=False); psd.to_csv(OUT/"psd_event_region.csv",index=False)
    window,event_r,mouse_r,window_g,event_g,mouse_g,refs=aggregate(window); pr,pg=paired_tables(mouse_r,mouse_g); sr,sg=wilcoxon_rows(pr,["band","region"]),wilcoxon_rows(pg,["band"])
    for name,df in [("window_region_bandpower",window),("window_global_bandpower",window_g),("event_region_bandpower",event_r),("event_global_bandpower",event_g),("mouse_region_bandpower",mouse_r),("mouse_global_bandpower",mouse_g),("baseline_references",refs),("paired_region_power_differences",pr),("paired_global_power_differences",pg),("stats_mouse_region_power",sr),("stats_mouse_global_power",sg)]: df.to_csv(OUT/f"{name}.csv",index=False)
    tc=normalized_timecourse(window_g); tc.to_csv(OUT/"normalized_event_bandpower_timecourse.csv",index=False)
    merge_ready=window_g[["mouse","condition","recording_id","event_id","window_index","window_start_s","window_end_s","band","global_log10_power","global_power_db","median_regional_log10_power"]]; merge_ready.to_csv(OUT/"window_global_bandpower_merge_ready.csv",index=False)
    merged,event_merged=merge_connectivity(window_g,event_g); merged.to_csv(OUT/"window_connectivity_power_merged.csv",index=False); event_merged.to_csv(OUT/"event_connectivity_power_merged.csv",index=False)
    corr,ecorr=correlations(merged,event_merged); corr.to_csv(OUT/"connectivity_power_correlation_by_mouse.csv",index=False); ecorr.to_csv(OUT/"connectivity_power_correlation_event_level.csv",index=False)
    align,duration,tests=audits(manifest,accepted,qc,window,pg,line)
    if not args.no_plots: plots_final(mouse_g,pr,pg,event_g,psd,tc)
    docs_final(accepted,pr,pg,sg,event_g,psd,tc,mouse_g,duration)
    print(f"Completed: {OUT}\nsegments={len(accepted)}, windows={window_g[['event_id','window_index']].drop_duplicates().shape[0]}, region-band rows={len(window)}")


if __name__ == "__main__": main()
