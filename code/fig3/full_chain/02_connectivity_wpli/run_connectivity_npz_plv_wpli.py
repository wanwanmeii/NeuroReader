"""Auditable NPZ-based PLV and wPLI connectivity analysis.

This script intentionally does not read H5 files. It uses preprocessed NPZ
recordings under data/fig2/inputs/eeg/ (plus the three Fig. 3 mouse12 overrides), restricted to the six cortical channels
corresponding to original Ch2-Ch7: V1, S1, M1, M2, S2, V2.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import find_reproduction_root, resolve_fig3_npz

PACKAGE_ROOT = find_reproduction_root(__file__)
ROOT = PACKAGE_ROOT
MANIFEST = PACKAGE_ROOT / "data/fig3" / "labels" / "seizure_labels_fig3.csv"
NPZ_OUT = PACKAGE_ROOT / "result/fig3" / "from_npz" / "connectivity_npz"

TARGET_MICE = ["mouse6", "mouse4", "mouse5", "mouse12"]
REGIONS = ["V1", "S1", "M1", "M2", "S2", "V2"]
ORIGINAL_CHANNELS = ["Ch2", "Ch3", "Ch4", "Ch5", "Ch6", "Ch7"]
CHANNEL_MAP = dict(zip(ORIGINAL_CHANNELS, REGIONS))

WINDOW_S = 4.0
STEP_S = 2.0
APPLY_NOTCH = False
NOTCH_HZ = 50.0
RANDOM_SEED = 20260711
TOP_EDGES = 10

BANDS = {
    "theta": (4.0, 12.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 55.0),
    "high_gamma": (65.0, 100.0),
}

COLORS = {
    "baseline": "#7F7CCB",
    "seizure": "#EE8E88",
    "line": "#AEB4C7",
    "ink": "#37405A",
    "muted": "#8A91A6",
    "grid": "#E9ECF6",
    "pos": "#EE8E88",
    "neg": "#7BB8B5",
}


@dataclass(frozen=True)
class Segment:
    mouse: str
    condition: str
    label: str
    cohort_group: str
    qc_role: str
    recording_id: str
    npz_file: str
    npz_path: Path
    segment_index: str
    event_id: str
    event_start_s: float
    event_end_s: float
    duration_s: float
    source_row_index: int


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest() -> list[dict]:
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_npz_path(row: dict) -> Path:
    try:
        return resolve_fig3_npz(PACKAGE_ROOT, row["mouse"], row["npz_file"])
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"No NPZ found for {row['mouse']} {row['recording_id']}") from exc


def selected_segments(rows: list[dict]) -> tuple[list[Segment], list[dict]]:
    segments: list[Segment] = []
    qc: list[dict] = []
    for row_idx, row in enumerate(rows, start=1):
        if row["mouse"] not in TARGET_MICE or row["use_training"] != "1":
            continue
        is_seizure = row["label"] == "seizure" and row["cohort_group"] == "core_positive"
        is_before = (
            row["label"] == "nonseizure"
            and "before" in row["recording_id"].lower()
            and row["cohort_group"] in {"core_negative", "hard_negative"}
        )
        if not (is_seizure or is_before):
            continue
        try:
            npz_path = resolve_npz_path(row)
        except FileNotFoundError as exc:
            qc.append(qc_row_from_manifest(row, "skipped", str(exc), row_idx))
            continue

        condition = "seizure" if is_seizure else "baseline"
        if condition == "seizure":
            start = float(row["event_start_s"] or 0)
            end = float(row["event_end_s"] or row["duration_s"])
            segment_index = row["segment_index"] or "1"
        else:
            start = 0.0
            end = float(row["duration_s"])
            segment_index = row["segment_index"] or "baseline"
        event_id = f"{row['mouse']}_{row['recording_id']}_{segment_index}_{start:.3f}"
        segments.append(Segment(
            mouse=row["mouse"],
            condition=condition,
            label=row["label"],
            cohort_group=row["cohort_group"],
            qc_role=row["qc_role"],
            recording_id=row["recording_id"],
            npz_file=row["npz_file"],
            npz_path=npz_path,
            segment_index=segment_index,
            event_id=event_id,
            event_start_s=start,
            event_end_s=end,
            duration_s=max(0.0, end - start),
            source_row_index=row_idx,
        ))
    return segments, qc


def qc_row_from_manifest(row: dict, status: str, reason: str, row_idx: int) -> dict:
    return {
        "mouse": row.get("mouse", ""),
        "condition": "seizure" if row.get("label") == "seizure" else "baseline",
        "recording_id": row.get("recording_id", ""),
        "npz_file": row.get("npz_file", ""),
        "segment_index": row.get("segment_index", ""),
        "event_start_s": row.get("event_start_s", ""),
        "event_end_s": row.get("event_end_s", ""),
        "duration_s": row.get("duration_s", ""),
        "status": status,
        "reason": reason,
        "source_row_index": row_idx,
    }


def inspect_npz_example(path: Path) -> list[str]:
    data = np.load(path, allow_pickle=True)
    lines = [f"Example NPZ: {path}"]
    lines.append(f"keys: {list(data.files)}")
    for key in data.files:
        arr = data[key]
        lines.append(f"  {key}: shape={getattr(arr, 'shape', None)}, dtype={getattr(arr, 'dtype', None)}")
    eeg = data["eeg"]
    fs = float(data["fs"]) if "fs" in data else float("nan")
    direction = "samples x channels" if eeg.ndim == 2 and eeg.shape[0] > eeg.shape[1] else "unknown"
    lines.append(f"inferred_fs={fs:g} Hz")
    lines.append(f"inferred_signal_orientation={direction}")
    return lines


def load_npz_signal(path: Path) -> tuple[np.ndarray, float, list[str], dict]:
    data = np.load(path, allow_pickle=True)
    if "eeg" not in data:
        raise ValueError("NPZ missing eeg key")
    eeg = data["eeg"].astype(np.float64)
    if eeg.ndim != 2:
        raise ValueError(f"eeg must be 2D, got {eeg.shape}")
    if eeg.shape[1] == len(REGIONS):
        x = eeg
        names = [str(v) for v in data["eeg_channel_names"]] if "eeg_channel_names" in data else REGIONS.copy()
    elif eeg.shape[1] >= 8:
        x = eeg[:, 1:7]
        names = REGIONS.copy()
    else:
        raise ValueError(f"expected 6 preprocessed channels or >=8 raw channels, got shape {eeg.shape}")
    if x.shape[1] != 6:
        raise ValueError(f"selected channel count must be 6, got {x.shape[1]}")
    fs = float(data["fs"]) if "fs" in data else 1000.0
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"invalid fs: {fs}")
    meta = {key: data[key].item() if data[key].shape == () else str(data[key].shape) for key in data.files if key != "eeg"}
    return x, fs, names, meta


def bandpass_analytic(segment_x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    centered = segment_x - np.nanmedian(segment_x, axis=0, keepdims=True)
    if APPLY_NOTCH and NOTCH_HZ < fs / 2:
        b, a = signal.iirnotch(NOTCH_HZ, Q=30, fs=fs)
        centered = signal.filtfilt(b, a, centered, axis=0)
    low, high = band
    high = min(high, fs * 0.45)
    sos = signal.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(sos, centered, axis=0)
    return signal.hilbert(filtered, axis=0)


def iter_windows(n_samples: int, fs: float):
    win = int(round(WINDOW_S * fs))
    step = int(round(STEP_S * fs))
    for idx, start in enumerate(range(0, n_samples - win + 1, step), start=1):
        yield idx, start, start + win


def plv_matrix_from_analytic(z: np.ndarray) -> np.ndarray:
    phase = np.angle(z)
    n_ch = phase.shape[1]
    mat = np.eye(n_ch, dtype=float)
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            phase_diff = phase[:, i] - phase[:, j]
            val = abs(np.mean(np.exp(1j * phase_diff)))
            mat[i, j] = val
            mat[j, i] = val
    return mat


def wpli_matrix_from_analytic(z: np.ndarray) -> np.ndarray:
    n_ch = z.shape[1]
    mat = np.eye(n_ch, dtype=float)
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            im_cross = np.imag(z[:, i] * np.conj(z[:, j]))
            denom = np.mean(np.abs(im_cross))
            val = np.nan if denom <= 1e-12 else abs(np.mean(im_cross)) / denom
            mat[i, j] = val
            mat[j, i] = val
    return mat


METRIC_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "plv": plv_matrix_from_analytic,
    "wpli": wpli_matrix_from_analytic,
}


def validate_matrix(mat: np.ndarray, metric: str, context: str) -> None:
    if mat.shape != (6, 6):
        raise ValueError(f"{context}: {metric} matrix shape is {mat.shape}, expected (6, 6)")
    if not np.allclose(mat, mat.T, equal_nan=True):
        raise ValueError(f"{context}: {metric} matrix is not symmetric")
    finite = mat[np.isfinite(mat)]
    if finite.size and (finite.min() < -1e-9 or finite.max() > 1 + 1e-9):
        raise ValueError(f"{context}: {metric} outside [0, 1], range={finite.min()}-{finite.max()}")


def edge_pairs() -> list[tuple[int, int]]:
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    if len(pairs) != 15:
        raise RuntimeError("Expected 15 edges for 6 channels")
    return pairs


def compute_window_rows(segments: list[Segment], metrics: list[str]) -> tuple[dict[str, list[dict]], list[dict], list[dict], dict]:
    pairs = edge_pairs()
    window_rows = {metric: [] for metric in metrics}
    accepted_rows: list[dict] = []
    qc_rows: list[dict] = []
    shared_window_keys: set[tuple] = set()
    npz_cache: dict[Path, tuple[np.ndarray, float, list[str], dict]] = {}

    for seg in segments:
        try:
            if seg.npz_path not in npz_cache:
                npz_cache[seg.npz_path] = load_npz_signal(seg.npz_path)
            eeg, fs, names, meta = npz_cache[seg.npz_path]
            if names != REGIONS:
                names = REGIONS.copy()
            start_i = max(0, int(round(seg.event_start_s * fs)))
            end_i = min(eeg.shape[0], int(round(seg.event_end_s * fs)))
            if end_i - start_i < int(round(WINDOW_S * fs)):
                qc_rows.append(segment_qc(seg, fs, eeg.shape[0], "skipped", "segment shorter than 4 s"))
                continue
            x_seg = eeg[start_i:end_i]
            accepted_rows.append(segment_manifest(seg, fs, eeg.shape[0], start_i, end_i, meta))
            qc_rows.append(segment_qc(seg, fs, eeg.shape[0], "ok", ""))
            for band_name, band in BANDS.items():
                analytic = bandpass_analytic(x_seg, fs, band)
                for win_idx, w0, w1 in iter_windows(analytic.shape[0], fs):
                    z_win = analytic[w0:w1]
                    if not np.all(np.isfinite(z_win)):
                        continue
                    mats = {metric: METRIC_FUNCS[metric](z_win) for metric in metrics}
                    context = f"{seg.event_id} {band_name} window {win_idx}"
                    for metric, mat in mats.items():
                        validate_matrix(mat, metric, context)
                    shared_key = (seg.event_id, band_name, win_idx)
                    shared_window_keys.add(shared_key)
                    for metric, mat in mats.items():
                        for i, j in pairs:
                            window_rows[metric].append({
                                "mouse": seg.mouse,
                                "condition": seg.condition,
                                "label": seg.label,
                                "cohort_group": seg.cohort_group,
                                "qc_role": seg.qc_role,
                                "recording_id": seg.recording_id,
                                "npz_file": seg.npz_file,
                                "event_id": seg.event_id,
                                "segment_index": seg.segment_index,
                                "event_start_s": f"{seg.event_start_s:.3f}",
                                "event_end_s": f"{seg.event_end_s:.3f}",
                                "window_index": win_idx,
                                "window_start_s": f"{seg.event_start_s + w0 / fs:.3f}",
                                "window_end_s": f"{seg.event_start_s + w1 / fs:.3f}",
                                "band": band_name,
                                "channel_i_original": ORIGINAL_CHANNELS[i],
                                "channel_j_original": ORIGINAL_CHANNELS[j],
                                "region_i": REGIONS[i],
                                "region_j": REGIONS[j],
                                "edge": f"{REGIONS[i]}-{REGIONS[j]}",
                                metric: float(mat[i, j]) if np.isfinite(mat[i, j]) else np.nan,
                            })
        except Exception as exc:
            qc_rows.append(segment_qc(seg, float("nan"), 0, "skipped", repr(exc)))
    summary = {
        "npz_files_loaded": len(npz_cache),
        "shared_window_count": len(shared_window_keys),
    }
    return window_rows, accepted_rows, qc_rows, summary


def segment_manifest(seg: Segment, fs: float, n_samples: int, start_i: int, end_i: int, meta: dict) -> dict:
    return {
        "mouse": seg.mouse,
        "condition": seg.condition,
        "label": seg.label,
        "cohort_group": seg.cohort_group,
        "qc_role": seg.qc_role,
        "recording_id": seg.recording_id,
        "npz_file": seg.npz_file,
        "npz_path": str(seg.npz_path.relative_to(ROOT)),
        "event_id": seg.event_id,
        "segment_index": seg.segment_index,
        "event_start_s": f"{seg.event_start_s:.3f}",
        "event_end_s": f"{seg.event_end_s:.3f}",
        "event_duration_s": f"{seg.duration_s:.3f}",
        "sample_start": start_i,
        "sample_end": end_i,
        "n_samples_file": n_samples,
        "n_samples_segment": end_i - start_i,
        "fs": fs,
        "regions": ";".join(REGIONS),
        "apply_notch": APPLY_NOTCH,
        "npz_extra_keys": ";".join(sorted(str(k) for k in meta.keys())),
    }


def segment_qc(seg: Segment, fs: float, n_samples: int, status: str, reason: str) -> dict:
    return {
        "mouse": seg.mouse,
        "condition": seg.condition,
        "recording_id": seg.recording_id,
        "npz_file": seg.npz_file,
        "event_id": seg.event_id,
        "segment_index": seg.segment_index,
        "event_start_s": f"{seg.event_start_s:.3f}",
        "event_end_s": f"{seg.event_end_s:.3f}",
        "event_duration_s": f"{seg.duration_s:.3f}",
        "fs": "" if not np.isfinite(fs) else fs,
        "n_samples_file": n_samples,
        "status": status,
        "reason": reason,
    }


def aggregate(rows: list[dict], group_cols: list[str], value_col: str) -> list[dict]:
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        key = tuple(row[c] for c in group_cols)
        groups.setdefault(key, []).append(float(row[value_col]))
    out = []
    for key, vals in groups.items():
        arr = np.array(vals, dtype=float)
        rec = {col: val for col, val in zip(group_cols, key)}
        rec["n_input_rows"] = int(np.isfinite(arr).sum())
        rec[value_col] = float(np.nanmedian(arr))
        out.append(rec)
    return sorted(out, key=lambda r: tuple(str(r[c]) for c in group_cols))


def node_and_global(mouse_edges: list[dict], metric: str) -> tuple[list[dict], list[dict]]:
    node_rows: list[dict] = []
    global_rows: list[dict] = []
    groups: dict[tuple, list[dict]] = {}
    for row in mouse_edges:
        groups.setdefault((row["mouse"], row["condition"], row["band"]), []).append(row)
    for (mouse, condition, band), rows in groups.items():
        vals_all = np.array([float(r[metric]) for r in rows], dtype=float)
        global_rows.append({
            "mouse": mouse,
            "condition": condition,
            "band": band,
            f"global_mean_{metric}": float(np.nanmean(vals_all)),
            "n_edges": int(np.isfinite(vals_all).sum()),
        })
        for region in REGIONS:
            vals = np.array([float(r[metric]) for r in rows if r["region_i"] == region or r["region_j"] == region], dtype=float)
            node_rows.append({
                "mouse": mouse,
                "condition": condition,
                "band": band,
                "region": region,
                f"node_strength_mean_{metric}": float(np.nanmean(vals)),
                f"node_strength_sum_{metric}": float(np.nansum(vals)),
                "n_edges": int(np.isfinite(vals).sum()),
            })
    return node_rows, global_rows


def paired_edge_differences(mouse_edges: list[dict], metric: str) -> list[dict]:
    lookup = {(r["mouse"], r["condition"], r["band"], r["edge"]): r for r in mouse_edges}
    out: list[dict] = []
    for mouse in TARGET_MICE:
        for band in BANDS:
            for i, j in edge_pairs():
                edge = f"{REGIONS[i]}-{REGIONS[j]}"
                base = lookup.get((mouse, "baseline", band, edge))
                seiz = lookup.get((mouse, "seizure", band, edge))
                if base is None or seiz is None:
                    continue
                out.append({
                    "mouse": mouse,
                    "band": band,
                    "channel_i_original": ORIGINAL_CHANNELS[i],
                    "channel_j_original": ORIGINAL_CHANNELS[j],
                    "region_i": REGIONS[i],
                    "region_j": REGIONS[j],
                    "edge": edge,
                    f"baseline_{metric}": float(base[metric]),
                    f"seizure_{metric}": float(seiz[metric]),
                    f"delta_{metric}": float(seiz[metric]) - float(base[metric]),
                })
    return out


def stats_mouse_level(paired_rows: list[dict], mouse_global: list[dict], metric: str) -> list[dict]:
    rows: list[dict] = []
    for band in BANDS:
        for i, j in edge_pairs():
            edge = f"{REGIONS[i]}-{REGIONS[j]}"
            vals = [r for r in paired_rows if r["band"] == band and r["edge"] == edge]
            rows.append(stats_row(vals, band, edge, metric, f"delta_{metric}", f"baseline_{metric}", f"seizure_{metric}"))
        global_vals = []
        for mouse in TARGET_MICE:
            base = next((r for r in mouse_global if r["mouse"] == mouse and r["condition"] == "baseline" and r["band"] == band), None)
            seiz = next((r for r in mouse_global if r["mouse"] == mouse and r["condition"] == "seizure" and r["band"] == band), None)
            if base and seiz:
                global_vals.append({
                    "mouse": mouse,
                    f"baseline_{metric}": float(base[f"global_mean_{metric}"]),
                    f"seizure_{metric}": float(seiz[f"global_mean_{metric}"]),
                    f"delta_{metric}": float(seiz[f"global_mean_{metric}"]) - float(base[f"global_mean_{metric}"]),
                })
        rows.append(stats_row(global_vals, band, "GLOBAL", metric, f"delta_{metric}", f"baseline_{metric}", f"seizure_{metric}"))
    edge_rows = [r for r in rows if r["edge"] != "GLOBAL"]
    pvals = np.array([float(r["wilcoxon_p"]) if r["wilcoxon_p"] != "" else np.nan for r in edge_rows])
    fdr = benjamini_hochberg(pvals)
    fdr_idx = 0
    for row in rows:
        if row["edge"] == "GLOBAL":
            row["wilcoxon_p_fdr_15_edges"] = ""
        else:
            row["wilcoxon_p_fdr_15_edges"] = "" if np.isnan(fdr[fdr_idx]) else float(fdr[fdr_idx])
            fdr_idx += 1
    return rows


def stats_row(vals: list[dict], band: str, edge: str, metric: str, delta_col: str, base_col: str, seiz_col: str) -> dict:
    delta = np.array([float(v[delta_col]) for v in vals], dtype=float)
    baseline = np.array([float(v[base_col]) for v in vals], dtype=float)
    seizure = np.array([float(v[seiz_col]) for v in vals], dtype=float)
    p = ""
    stat = ""
    if np.isfinite(delta).sum() >= 2 and np.any(np.abs(delta) > 1e-12):
        try:
            res = stats.wilcoxon(seizure, baseline, zero_method="wilcox", alternative="two-sided")
            p = float(res.pvalue)
            stat = float(res.statistic)
        except Exception:
            p = ""
            stat = ""
    return {
        "metric": metric,
        "band": band,
        "edge": edge,
        "n_mice": int(np.isfinite(delta).sum()),
        f"baseline_median_{metric}": "" if baseline.size == 0 else float(np.nanmedian(baseline)),
        f"seizure_median_{metric}": "" if seizure.size == 0 else float(np.nanmedian(seizure)),
        f"median_paired_delta_{metric}": "" if delta.size == 0 else float(np.nanmedian(delta)),
        "n_delta_positive": int(np.sum(delta > 0)),
        "n_delta_negative": int(np.sum(delta < 0)),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p,
        "wilcoxon_p_fdr_15_edges": "",
    }


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    out = np.full_like(pvals, np.nan, dtype=float)
    finite = np.isfinite(pvals)
    p = pvals[finite]
    if p.size == 0:
        return out
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * p.size / np.arange(1, p.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    temp = np.empty_like(adjusted)
    temp[order] = adjusted
    out[finite] = temp
    return out


def matrix_from_edges(rows: list[dict], value_col: str) -> np.ndarray:
    mat = np.eye(6, dtype=float)
    for row in rows:
        i = REGIONS.index(row["region_i"])
        j = REGIONS.index(row["region_j"])
        mat[i, j] = float(row[value_col])
        mat[j, i] = float(row[value_col])
    return mat


def plot_matrices(mouse_edges: list[dict], paired_rows: list[dict], metric: str, out_dir: Path) -> None:
    for band in BANDS:
        baseline_rows = [r for r in mouse_edges if r["condition"] == "baseline" and r["band"] == band]
        seizure_rows = [r for r in mouse_edges if r["condition"] == "seizure" and r["band"] == band]
        delta_rows = [r for r in paired_rows if r["band"] == band]
        base_group = aggregate(baseline_rows, ["band", "region_i", "region_j", "edge"], metric)
        seiz_group = aggregate(seizure_rows, ["band", "region_i", "region_j", "edge"], metric)
        delta_group = aggregate(delta_rows, ["band", "region_i", "region_j", "edge"], f"delta_{metric}")
        mats = [
            matrix_from_edges(base_group, metric),
            matrix_from_edges(seiz_group, metric),
            matrix_from_edges(delta_group, f"delta_{metric}"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.8), constrained_layout=True)
        titles = ["Baseline", "Seizure", "Seizure - baseline"]
        for ax, mat, title in zip(axes, mats, titles):
            if "baseline" in title.lower() and "Seizure -" not in title:
                im = ax.imshow(mat, vmin=0, vmax=1, cmap="BuPu")
            elif title == "Seizure":
                im = ax.imshow(mat, vmin=0, vmax=1, cmap="BuPu")
            else:
                lim = max(0.1, np.nanmax(np.abs(mat[np.triu_indices(6, 1)])))
                im = ax.imshow(mat, vmin=-lim, vmax=lim, cmap="RdBu_r")
            ax.set_title(title)
            ax.set_xticks(range(6), REGIONS, rotation=45, ha="right")
            ax.set_yticks(range(6), REGIONS)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"{metric.upper()} matrices | {band}", x=0.01, ha="left", fontweight="bold")
        savefig(fig, out_dir / f"{metric}_matrices_{band}.png")


def plot_global(mouse_global: list[dict], metric: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(BANDS), figsize=(10.5, 2.6), sharey=True, constrained_layout=True)
    for ax, band in zip(axes, BANDS):
        for mouse in TARGET_MICE:
            base = next((r for r in mouse_global if r["mouse"] == mouse and r["condition"] == "baseline" and r["band"] == band), None)
            seiz = next((r for r in mouse_global if r["mouse"] == mouse and r["condition"] == "seizure" and r["band"] == band), None)
            if not base or not seiz:
                continue
            vals = [float(base[f"global_mean_{metric}"]), float(seiz[f"global_mean_{metric}"])]
            ax.plot([0, 1], vals, color=COLORS["line"], lw=1)
            ax.scatter([0, 1], vals, color=[COLORS["baseline"], COLORS["seizure"]], s=18, zorder=3)
            ax.text(1.03, vals[1], mouse.replace("mouse", "m"), fontsize=6, va="center")
        ax.set_title(band)
        ax.set_xticks([0, 1], ["Before", "Seizure"], rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"Global mean {metric.upper()}")
    fig.suptitle(f"Paired global {metric.upper()}", x=0.01, ha="left", fontweight="bold")
    savefig(fig, out_dir / f"global_mean_{metric}_by_band.png")


def plot_node_strength(node_rows: list[dict], metric: str, out_dir: Path) -> None:
    for band in BANDS:
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        xpos = np.arange(len(REGIONS))
        width = 0.28
        for offset, condition in [(-width / 2, "baseline"), (width / 2, "seizure")]:
            vals = []
            for region in REGIONS:
                per_mouse = [
                    float(r[f"node_strength_mean_{metric}"])
                    for r in node_rows
                    if r["condition"] == condition and r["band"] == band and r["region"] == region
                ]
                vals.append(np.nanmedian(per_mouse) if per_mouse else np.nan)
            ax.bar(xpos + offset, vals, width=width, label=condition, color=COLORS[condition], alpha=0.8)
        ax.set_xticks(xpos, REGIONS)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"Node strength {metric.upper()}")
        ax.set_title(f"{metric.upper()} node strength | {band}")
        ax.legend(frameon=False)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.6)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        savefig(fig, out_dir / f"node_strength_{metric}_{band}.png")


def plot_topology(paired_rows: list[dict], metric: str, out_dir: Path) -> None:
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 2
    pos = {region: np.array([np.cos(a), np.sin(a)]) for region, a in zip(REGIONS, angles)}
    for band in BANDS:
        grouped = aggregate([r for r in paired_rows if r["band"] == band], ["band", "region_i", "region_j", "edge"], f"delta_{metric}")
        top = sorted(grouped, key=lambda r: abs(float(r[f"delta_{metric}"])), reverse=True)[:TOP_EDGES]
        fig, ax = plt.subplots(figsize=(4.5, 4.0))
        ax.set_aspect("equal")
        ax.axis("off")
        for region, xy in pos.items():
            ax.scatter(xy[0], xy[1], s=320, color="#F4F6FB", edgecolor=COLORS["ink"], zorder=3)
            ax.text(xy[0], xy[1], region, ha="center", va="center", fontsize=9, color=COLORS["ink"], zorder=4)
        max_abs = max([abs(float(r[f"delta_{metric}"])) for r in top] or [1])
        for row in top:
            a = pos[row["region_i"]]
            b = pos[row["region_j"]]
            delta = float(row[f"delta_{metric}"])
            color = COLORS["pos"] if delta >= 0 else COLORS["neg"]
            lw = 0.8 + 4.0 * abs(delta) / max_abs
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, alpha=0.78, zorder=1)
        ax.set_title(f"Top observed {metric.upper()} changes | {band}")
        savefig(fig, out_dir / f"top_observed_{metric}_changes_{band}.png")


def plot_comparison(plv_paired: list[dict], wpli_paired: list[dict], plv_global: list[dict], wpli_global: list[dict], out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_rows: list[dict] = []
    lookup_w = {(r["mouse"], r["band"], r["edge"]): r for r in wpli_paired}
    for p in plv_paired:
        w = lookup_w.get((p["mouse"], p["band"], p["edge"]))
        if not w:
            continue
        comp_rows.append({
            "mouse": p["mouse"],
            "band": p["band"],
            "edge": p["edge"],
            "delta_plv": float(p["delta_plv"]),
            "delta_wpli": float(w["delta_wpli"]),
        })
    corr_rows: list[dict] = []
    for band in BANDS:
        rows = [r for r in comp_rows if r["band"] == band]
        x = np.array([r["delta_plv"] for r in rows], dtype=float)
        y = np.array([r["delta_wpli"] for r in rows], dtype=float)
        if x.size >= 3:
            res = stats.spearmanr(x, y, nan_policy="omit")
            rho, p = float(res.statistic), float(res.pvalue)
        else:
            rho, p = math.nan, math.nan
        corr_rows.append({"band": band, "n_edge_mouse_points": int(x.size), "spearman_rho": rho, "spearman_p": p})
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        ax.scatter(x, y, color=COLORS["ink"], alpha=0.75, s=18)
        ax.axhline(0, color=COLORS["grid"], lw=0.8)
        ax.axvline(0, color=COLORS["grid"], lw=0.8)
        ax.set_xlabel("Delta PLV")
        ax.set_ylabel("Delta wPLI")
        ax.set_title(f"PLV vs wPLI delta | {band}\nrho={rho:.2f}, p={p:.3g}")
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        savefig(fig, out_dir / f"delta_plv_vs_wpli_scatter_{band}.png")

        plv_delta = aggregate([r for r in plv_paired if r["band"] == band], ["band", "region_i", "region_j", "edge"], "delta_plv")
        wpli_delta = aggregate([r for r in wpli_paired if r["band"] == band], ["band", "region_i", "region_j", "edge"], "delta_wpli")
        fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8), constrained_layout=True)
        for ax, rows_delta, metric, col in [
            (axes[0], plv_delta, "PLV", "delta_plv"),
            (axes[1], wpli_delta, "wPLI", "delta_wpli"),
        ]:
            mat = matrix_from_edges(rows_delta, col)
            lim = max(0.1, np.nanmax(np.abs(mat[np.triu_indices(6, 1)])))
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(metric)
            ax.set_xticks(range(6), REGIONS, rotation=45, ha="right")
            ax.set_yticks(range(6), REGIONS)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"Paired delta matrices | {band}", x=0.01, ha="left", fontweight="bold")
        savefig(fig, out_dir / f"delta_matrices_plv_wpli_{band}.png")

    global_rows = []
    for mouse in TARGET_MICE:
        for band in BANDS:
            for condition in ["baseline", "seizure"]:
                p = next((r for r in plv_global if r["mouse"] == mouse and r["band"] == band and r["condition"] == condition), None)
                w = next((r for r in wpli_global if r["mouse"] == mouse and r["band"] == band and r["condition"] == condition), None)
                if p and w:
                    global_rows.append({
                        "mouse": mouse,
                        "condition": condition,
                        "band": band,
                        "global_plv": float(p["global_mean_plv"]),
                        "global_wpli": float(w["global_mean_wpli"]),
                    })
    write_csv(out_dir / "delta_plv_wpli_edge_points.csv", comp_rows)
    write_csv(out_dir / "spearman_delta_plv_wpli_by_band.csv", corr_rows)
    write_csv(out_dir / "global_plv_wpli_summary.csv", global_rows)
    return corr_rows


def run_synthetic_tests(out_dir: Path) -> list[dict]:
    fs = 500.0
    t = np.arange(0, 8, 1 / fs)
    rng = np.random.default_rng(RANDOM_SEED)
    cases = {
        "zero_phase": (np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 10 * t)),
        "fixed_nonzero_phase": (np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 10 * t + np.pi / 4)),
        "independent_noise": (rng.normal(size=t.size), rng.normal(size=t.size)),
        "phase_flips": (np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 10 * t + np.where((t % 1.0) < 0.5, np.pi / 4, -np.pi / 4))),
    }
    rows = []
    for name, (a, b) in cases.items():
        x = np.column_stack([a, b, a + 0.01 * rng.normal(size=t.size), b + 0.01 * rng.normal(size=t.size), a, b])
        z = bandpass_analytic(x, fs, (8, 12))
        plv = plv_matrix_from_analytic(z)[0, 1]
        wpli = wpli_matrix_from_analytic(z)[0, 1]
        rows.append({
            "case": name,
            "plv_edge_0_1": float(plv),
            "wpli_edge_0_1": float(wpli) if np.isfinite(wpli) else "",
            "plv_in_range": 0 <= plv <= 1,
            "wpli_in_range": (not np.isfinite(wpli)) or 0 <= wpli <= 1,
            "matrix_symmetric": bool(np.allclose(plv_matrix_from_analytic(z), plv_matrix_from_analytic(z).T)),
        })
    write_csv(out_dir / "synthetic_metric_tests.csv", rows)
    return rows


def make_readme(out_dir: Path, summary: dict, synthetic_rows: list[dict]) -> None:
    readme = f"""# NPZ PLV/wPLI Connectivity Analysis

This folder contains a rebuilt connectivity analysis using preprocessed NPZ files only.
No H5 files are read, no packet-loss checks are performed, and no interpolation is applied.

## Data Selection

- Target mice: {', '.join(TARGET_MICE)}
- Baseline: `before` recordings with `label=nonseizure`, `use_training=1`, and `cohort_group` in `core_negative/hard_negative`.
- Seizure: event rows with `label=seizure`, `cohort_group=core_positive`, and `use_training=1`.
- Mouse12 baseline is a `hard_negative before` row; it is included in the confirmed four-mouse paired design.

## NPZ Structure Observed

The inspected NPZ files contain `eeg` with shape `samples x 6`, `fs=500`, and EEG channel names
`V1, S1, M1, M2, S2, V2`. The six columns are treated as original Ch2-Ch7:

| Original channel | Region |
| --- | --- |
| Ch2 | V1 |
| Ch3 | S1 |
| Ch4 | M1 |
| Ch5 | M2 |
| Ch6 | S2 |
| Ch7 | V2 |

Ch1 and Ch8 are not used.

## Parameters

- Bands: theta 4-12 Hz, beta 13-30 Hz, low_gamma 30-55 Hz, high_gamma 65-100 Hz.
- Window length: {WINDOW_S:g} s.
- Step: {STEP_S:g} s.
- Filtering: per-band Butterworth SOS + zero-phase `sosfiltfilt`, then Hilbert on the full segment before windowing.
- Notch: `APPLY_NOTCH={APPLY_NOTCH}`. NPZ files are treated as already preprocessed; no extra 50 Hz notch is applied here.
- Each window has 6 nodes and exactly 15 undirected edges.

Low gamma includes the 50 Hz neighborhood. The current goal is direct PLV vs wPLI comparison with identical bands, so the band definition is kept fixed.

## Metrics

PLV is mean phase coherence:

`PLV_ij = abs(mean(exp(1j * (phase_i - phase_j))))`

wPLI is:

`wPLI_ij = abs(mean(imag(z_i * conj(z_j)))) / mean(abs(imag(z_i * conj(z_j))))`

The repository search did not identify a separate project-specific mPLI definition, so the second phase-lag metric remains explicitly named wPLI.

## Aggregation

Values are aggregated as:

window -> event/segment median -> file median -> mouse median -> paired mouse-level differences.

Paired deltas are calculated within mouse as `seizure - baseline`, then summarized across mice. Window-level rows are retained for audit but are not treated as independent statistical samples.

## Run Summary

- Selected mice: {summary.get('n_mice')}
- Baseline files: {summary.get('n_baseline_files')}
- Seizure files: {summary.get('n_seizure_files')}
- Seizure events: {summary.get('n_seizure_events')}
- Valid baseline segments: {summary.get('n_valid_baseline_segments')}
- Valid seizure segments: {summary.get('n_valid_seizure_segments')}
- Channels used: {len(REGIONS)}
- Edges per window: 15
- Shared event-band-window groups: {summary.get('shared_window_count')}
- Skipped short segments: {summary.get('n_skipped_segments')}
- NaN connectivity values: {summary.get('n_nan_values')}

## Outputs

Each metric folder (`plv/`, `wpli/`) contains manifest, QC, window/event/file/mouse edge tables, node strength, global connectivity, paired deltas, stats tables, matrices, global paired plots, node-strength plots, and top observed change topology plots.

The `comparison/` folder contains PLV/wPLI paired-delta matrix comparisons, scatter plots, Spearman summaries, and global summaries.

Synthetic tests are saved in `synthetic_metric_tests.csv`; observed values:

{chr(10).join('- ' + str(row) for row in synthetic_rows)}

Statistical outputs are descriptive/exploratory. With n=4 mice, p-values should not be interpreted as strong evidence.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def make_methods(out_dir: Path) -> None:
    text = """# Methods: NPZ-Based PLV and wPLI Connectivity

Connectivity was estimated from preprocessed NPZ recordings rather than raw H5 files. The analysis includes four author-confirmed mice (mouse6, mouse4, mouse5, mouse12), using before/non-seizure recordings as baseline and core-positive seizure epochs as the seizure condition. The six cortical channels corresponding to original Ch2-Ch7 were used and labeled V1, S1, M1, M2, S2, and V2.

For each selected event or baseline segment, signals were centered by channel median and filtered in four frequency bands (theta 4-12 Hz, beta 13-30 Hz, low gamma 30-55 Hz, high gamma 65-100 Hz) using zero-phase Butterworth filtering. The Hilbert transform was applied to each full band-limited segment before windowing, reducing edge effects compared with applying Hilbert independently to each short window. Connectivity was then computed in 4 s windows with 2 s step size.

Phase locking value (PLV; mean phase coherence) was calculated as the magnitude of the mean unit phase-difference vector. Weighted phase lag index (wPLI) was calculated as the absolute mean imaginary cross-product divided by the mean absolute imaginary cross-product. Both metrics were computed from the same filtered analytic signal and identical windows.

Window-level connectivity values were aggregated by median to event/segment level, then file level, then mouse level. Mouse-level paired differences were calculated as seizure minus baseline within each mouse before group summaries were computed. The analyses remain descriptive with a small paired sample of four mice.
"""
    (out_dir / "METHOD_connectivity_npz_plv_wpli.md").write_text(text, encoding="utf-8")


def run(metric_arg: str) -> None:
    np.random.seed(RANDOM_SEED)
    setup_plot_style()
    if NPZ_OUT.exists():
        shutil.rmtree(NPZ_OUT)
    NPZ_OUT.mkdir(parents=True, exist_ok=True)

    metrics = ["plv", "wpli"] if metric_arg == "both" else [metric_arg]
    manifest = read_manifest()
    segments, initial_qc = selected_segments(manifest)
    if not segments:
        raise RuntimeError("No selected NPZ segments")

    print("\n".join(inspect_npz_example(segments[0].npz_path)))
    print(f"Selected target mice: {TARGET_MICE}")
    print(f"Selected segments: {len(segments)}")
    window_rows_by_metric, accepted_rows, qc_rows, compute_summary = compute_window_rows(segments, metrics)
    qc_rows = initial_qc + qc_rows

    synthetic_rows = run_synthetic_tests(NPZ_OUT)
    metric_outputs = {}
    total_nan = 0

    for metric in metrics:
        metric_dir = NPZ_OUT / metric
        rows = window_rows_by_metric[metric]
        total_nan += sum(1 for row in rows if not np.isfinite(float(row[metric])))
        group_event = ["mouse", "condition", "label", "cohort_group", "qc_role", "recording_id", "npz_file", "event_id", "segment_index", "band", "channel_i_original", "channel_j_original", "region_i", "region_j", "edge"]
        group_file = ["mouse", "condition", "label", "cohort_group", "qc_role", "recording_id", "npz_file", "band", "channel_i_original", "channel_j_original", "region_i", "region_j", "edge"]
        group_mouse = ["mouse", "condition", "band", "channel_i_original", "channel_j_original", "region_i", "region_j", "edge"]
        event_edges = aggregate(rows, group_event, metric)
        file_edges = aggregate(event_edges, group_file, metric)
        mouse_edges = aggregate(file_edges, group_mouse, metric)
        node_rows, global_rows = node_and_global(mouse_edges, metric)
        paired_rows = paired_edge_differences(mouse_edges, metric)
        stats_rows = stats_mouse_level(paired_rows, global_rows, metric)

        write_csv(metric_dir / "accepted_manifest.csv", accepted_rows)
        write_csv(metric_dir / "qc_segments_summary.csv", qc_rows)
        write_csv(metric_dir / f"window_edges_{metric}.csv", rows)
        write_csv(metric_dir / f"event_edges_{metric}.csv", event_edges)
        write_csv(metric_dir / f"file_edges_{metric}.csv", file_edges)
        write_csv(metric_dir / f"mouse_edges_{metric}.csv", mouse_edges)
        write_csv(metric_dir / f"mouse_node_strength_{metric}.csv", node_rows)
        write_csv(metric_dir / f"mouse_global_{metric}.csv", global_rows)
        write_csv(metric_dir / f"paired_edge_differences_{metric}.csv", paired_rows)
        write_csv(metric_dir / f"stats_mouse_level_{metric}.csv", stats_rows)
        metric_outputs[metric] = {
            "window": rows,
            "mouse_edges": mouse_edges,
            "paired": paired_rows,
            "global": global_rows,
        }

    n_skipped = sum(1 for row in qc_rows if row["status"] != "ok")
    summary = {
        "n_mice": len({seg.mouse for seg in segments}),
        "n_baseline_files": len({seg.npz_file for seg in segments if seg.condition == "baseline"}),
        "n_seizure_files": len({seg.npz_file for seg in segments if seg.condition == "seizure"}),
        "n_seizure_events": len([seg for seg in segments if seg.condition == "seizure"]),
        "n_valid_baseline_segments": len([row for row in qc_rows if row["condition"] == "baseline" and row["status"] == "ok"]),
        "n_valid_seizure_segments": len([row for row in qc_rows if row["condition"] == "seizure" and row["status"] == "ok"]),
        "shared_window_count": compute_summary["shared_window_count"],
        "n_skipped_segments": n_skipped,
        "n_nan_values": total_nan,
    }
    make_readme(NPZ_OUT, summary, synthetic_rows)
    make_methods(NPZ_OUT)

    print("\nQC summary")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"channels_used: {len(REGIONS)}")
    print("edges_per_window: 15")
    print(f"output: {NPZ_OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=["plv", "wpli", "both"], default="both")
    args = parser.parse_args()
    run(args.metric)


if __name__ == "__main__":
    main()
