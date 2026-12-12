"""Build six raw-NPZ t-SNE/KMeans variants for PSD, wPLI, and PLV."""

from __future__ import annotations

import os
import shutil
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft, signal

os.environ.setdefault("OMP_NUM_THREADS", "5")

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, silhouette_score
from sklearn.preprocessing import StandardScaler


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import find_reproduction_root, resolve_fig3_npz

ROOT = find_reproduction_root(__file__)
CACHE = ROOT / "result/fig3" / "from_npz" / "analysis_cache"
OUT = ROOT / "result/fig3" / "from_npz" / "tsne_kmeans_six_variants"
MANIFEST = CACHE / "connectivity" / "plv" / "accepted_manifest.csv"
REGIONS = ["V1", "S1", "M1", "M2", "S2", "V2"]
BANDS = {"theta": (4.0, 12.0), "beta": (13.0, 30.0), "low_gamma": (30.0, 55.0), "high_gamma": (55.0, 100.0)}
WINDOW_S = 10.0
STEP_S = 5.0
EPS = 1e-12
RANDOM_STATE = 2026


def resolve_npz(row) -> Path:
    source_mouse = {"6_0511": "mouse6", "4_0512": "mouse4"}.get(str(row.mouse), str(row.mouse))
    return resolve_fig3_npz(ROOT, source_mouse, str(row.npz_file))


def load_segment(row) -> tuple[np.ndarray, float]:
    with np.load(resolve_npz(row), allow_pickle=True) as z:
        eeg = np.asarray(z["eeg"], dtype=np.float64)
        fs = float(np.asarray(z["fs"]).reshape(-1)[0]) if "fs" in z else float(row.fs)
        if eeg.ndim != 2:
            raise ValueError(f"Expected 2-D EEG for {row.event_id}")
        if eeg.shape[0] == 6 and eeg.shape[1] != 6:
            eeg = eeg.T
        if eeg.shape[1] != 6:
            raise ValueError(f"Expected six channels for {row.event_id}, got {eeg.shape}")
        start = max(0, int(row.sample_start))
        end = min(len(eeg), int(row.sample_end))
        return eeg[start:end], fs


def psd_probability(window: np.ndarray, fs: float) -> np.ndarray:
    nperseg = min(len(window), int(round(2 * fs)))
    frequency, psd = signal.welch(window, fs=fs, axis=0, nperseg=nperseg, noverlap=nperseg // 2)
    mask = (frequency >= 0.5) & (frequency <= 100.0)
    frequency, psd = frequency[mask], psd[mask]
    indices = np.clip(np.floor(frequency).astype(int), 0, 99)
    binned = np.zeros((100, 6), dtype=np.float64)
    for index in np.unique(indices):
        binned[index] = psd[indices == index].mean(axis=0)
    binned = np.maximum(binned, EPS)
    binned /= binned.sum(axis=0, keepdims=True)
    probability = binned.T.reshape(-1) / 6.0
    return probability / probability.sum()


def analytic_by_band(eeg: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    # A single full-record FFT is substantially faster than four long filtfilt calls.
    # Keeping positive-frequency coefficients only directly yields analytic signals.
    n_samples = len(eeg)
    n_fft = fft.next_fast_len(n_samples)
    spectrum = fft.fft(eeg, n=n_fft, axis=0, workers=5)
    frequency = fft.fftfreq(n_fft, d=1.0 / fs)
    analytic = {}
    for band, (low, high) in BANDS.items():
        mask = ((frequency >= low) & (frequency <= high)).astype(np.float64)
        band_spectrum = spectrum * (2.0 * mask[:, None])
        analytic[band] = fft.ifft(band_spectrum, axis=0, workers=5)[:n_samples]
    return analytic


def connectivity_features_all(
    analytic: dict[str, np.ndarray], starts: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute every window from cumulative edge sums, without repeated phase loops."""
    plv_bands, wpli_bands = [], []
    edges = np.asarray(list(combinations(range(6), 2)), dtype=int)
    ends = starts + window
    for band in BANDS:
        z = analytic[band]
        unit = z / np.maximum(np.abs(z), EPS)
        phase_edge = unit[:, edges[:, 0]] * np.conj(unit[:, edges[:, 1]])
        phase_cumsum = np.vstack([np.zeros((1, len(edges)), complex), np.cumsum(phase_edge, axis=0)])
        plv_bands.append(np.abs(phase_cumsum[ends] - phase_cumsum[starts]) / window)

        cross_imag = np.imag(z[:, edges[:, 0]] * np.conj(z[:, edges[:, 1]]))
        signed_cumsum = np.vstack([np.zeros((1, len(edges))), np.cumsum(cross_imag, axis=0)])
        absolute_cumsum = np.vstack([np.zeros((1, len(edges))), np.cumsum(np.abs(cross_imag), axis=0)])
        signed_sum = signed_cumsum[ends] - signed_cumsum[starts]
        absolute_sum = absolute_cumsum[ends] - absolute_cumsum[starts]
        wpli_bands.append(np.abs(signed_sum) / (absolute_sum + EPS))
    return np.hstack(plv_bands), np.hstack(wpli_bands)


def build_features(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    metadata, psd, plv, wpli = [], [], [], []
    for row in manifest.itertuples(index=False):
        eeg, fs = load_segment(row)
        analytic = analytic_by_band(eeg, fs)
        window = int(round(WINDOW_S * fs))
        step = int(round(STEP_S * fs))
        starts = np.asarray(list(range(0, max(1, len(eeg) - window + 1), step)), dtype=int)
        starts = starts[starts + window <= len(eeg)]
        segment_plv, segment_wpli = connectivity_features_all(analytic, starts, window)
        for row_index, start in enumerate(starts):
            end = start + window
            psd.append(psd_probability(eeg[start:end], fs))
            plv.append(segment_plv[row_index])
            wpli.append(segment_wpli[row_index])
            metadata.append({
                "mouse": row.mouse, "condition": row.condition, "recording_id": row.recording_id,
                "event_id": row.event_id, "window_index": row_index + 1,
                "window_start_s": start / fs, "window_end_s": end / fs,
            })
        print(f"features: {row.event_id}")
    return pd.DataFrame(metadata), {"psd": np.vstack(psd), "wpli": np.vstack(wpli), "plv": np.vstack(plv)}


def symmetric_kl(features: np.ndarray) -> np.ndarray:
    probability = np.maximum(features, EPS)
    probability /= probability.sum(axis=1, keepdims=True)
    log_probability = np.log(probability)
    entropy_term = np.sum(probability * log_probability, axis=1)
    directed = entropy_term[:, None] - probability @ log_probability.T
    distance = np.maximum(0.5 * (directed + directed.T), 0.0)
    np.fill_diagonal(distance, 0.0)
    return distance


def mapped_metrics(condition: pd.Series, clusters: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    truth = condition.map({"baseline": 0, "seizure": 1}).to_numpy()
    candidates = [clusters, 1 - clusters]
    prediction = max(candidates, key=lambda values: accuracy_score(truth, values))
    return prediction, {
        "acc": accuracy_score(truth, prediction),
        "f1": f1_score(truth, prediction),
        "f2": fbeta_score(truth, prediction, beta=2),
    }


def fit_variant(metadata: pd.DataFrame, feature_name: str, features: np.ndarray, use_pca: bool) -> tuple[pd.DataFrame, dict]:
    if use_pca:
        scaled = StandardScaler().fit_transform(features)
        pca = PCA(n_components=0.95, svd_solver="full").fit(scaled)
        tsne_input = pca.transform(scaled)
        embedding = TSNE(
            n_components=2, perplexity=30, metric="euclidean", init="pca",
            learning_rate="auto", random_state=RANDOM_STATE,
        ).fit_transform(tsne_input)
        input_dimension = tsne_input.shape[1]
        distance_method = "PCA(95% variance) + Euclidean"
        median_kl = np.nan
    else:
        distances = symmetric_kl(features)
        embedding = TSNE(
            n_components=2, perplexity=30, metric="precomputed", init="random",
            learning_rate="auto", random_state=RANDOM_STATE,
        ).fit_transform(distances)
        input_dimension = features.shape[1]
        distance_method = "symmetric KL on L1-normalized features"
        positive = distances[distances > 0]
        median_kl = float(np.median(positive))

    model = KMeans(n_clusters=2, n_init=50, random_state=RANDOM_STATE).fit(embedding)
    order = np.argsort(model.cluster_centers_[:, 0])
    remap = {int(old): int(new) for new, old in enumerate(order)}
    clusters = np.asarray([remap[int(value)] for value in model.labels_])
    predictions, scores = mapped_metrics(metadata["condition"], clusters)
    result = metadata.copy()
    result["tsne1"], result["tsne2"] = embedding[:, 0], embedding[:, 1]
    result["kmeans_cluster"] = clusters
    result["mapped_condition_prediction"] = np.where(predictions == 1, "seizure", "baseline")
    summary = {
        "variant": f"{feature_name}_{'pca' if use_pca else 'raw'}",
        "feature": feature_name.upper(), "representation": "PCA" if use_pca else "raw",
        "n_windows": len(result), "original_dimension": features.shape[1],
        "tsne_input_dimension": input_dimension, "distance_method": distance_method,
        "median_symmetric_kl": median_kl,
        "silhouette": silhouette_score(embedding, clusters), **scores,
    }
    return result, summary


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    manifest = pd.read_csv(MANIFEST)
    metadata, feature_sets = build_features(manifest)
    summaries = []
    for feature_name in ["psd"]:
        for use_pca in [True]:
            result, summary = fit_variant(metadata, feature_name, feature_sets[feature_name], use_pca)
            variant = summary["variant"]
            variant_out = OUT / variant
            variant_out.mkdir(exist_ok=True)
            result.to_csv(variant_out / "embedding_kmeans.csv", index=False)
            pd.DataFrame([summary]).to_csv(variant_out / "metrics.csv", index=False)
            summaries.append(summary)
            print(variant, {key: round(summary[key], 4) for key in ["acc", "f1", "f2", "silhouette"]})
    pd.DataFrame(summaries).to_csv(OUT / "all_variant_metrics.csv", index=False)
    print(pd.DataFrame(summaries)[["variant", "acc", "f1", "f2", "silhouette"]].to_string(index=False))


if __name__ == "__main__":
    main()
