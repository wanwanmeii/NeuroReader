"""Shared paths and exact analysis helpers for manuscript Fig. 4 panels f-i."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
ROOT = PACKAGE_ROOT
CODE_ROOT = Path(__file__).resolve().parent
RESULT_ROOT = PACKAGE_ROOT / "result/fig4/social"
MANIFEST_PATH = CODE_ROOT / "config" / "sessions.csv"
PARAMS_PATH = CODE_ROOT / "config" / "parameters.json"
ARENA_PATH = CODE_ROOT / "config" / "arena_registry.json"
BEHAVIOR_DIR = RESULT_ROOT / "derived" / "behavior"
WINDOW_DIR = RESULT_ROOT / "derived" / "windows"
FEATURE_DIR = RESULT_ROOT / "derived" / "features"
STAT_DIR = RESULT_ROOT / "derived" / "statistics"
FIGURE_DIR = RESULT_ROOT / "figures"

NODES = ("nose", "head", "body1", "body2", "hip")
CHANNELS = ("V1", "S1", "M1", "M2", "S2", "V2")
DISPLAY_CHANNELS = {
    "V1": "V(L)",
    "S1": "S(L)",
    "M1": "M(L)",
    "M2": "M(R)",
    "S2": "S(R)",
    "V2": "V(R)",
}
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "low_gamma": (30.0, 50.0),
    "high_gamma": (50.0, 80.0),
    "high_frequency": (80.0, 150.0),
}


def read_parameters() -> dict:
    return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))


def read_sessions() -> pd.DataFrame:
    sessions = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
    expected = {"mouse", "session", "eeg_path", "sleap_path", "arena_setup_id"}
    missing = expected - set(sessions.columns)
    if missing:
        raise ValueError(f"sessions.csv is missing columns: {sorted(missing)}")
    if sessions[["mouse", "session"]].duplicated().any():
        raise ValueError("sessions.csv contains duplicate mouse/session rows")
    return sessions


def release_path(relative_path: str) -> Path:
    path = (PACKAGE_ROOT / str(relative_path)).resolve()
    if not path.is_relative_to(PACKAGE_ROOT.resolve()):
        raise ValueError(f"Input path escapes the reproduction package: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def session_key(row: pd.Series | dict) -> str:
    return f"{row['mouse']}__{row['session']}"


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def odd_window(seconds: float, fps: float, minimum: int = 3) -> int:
    size = max(int(round(seconds * fps)), minimum)
    return size + 1 if size % 2 == 0 else size


def interpolate_small_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    return (
        pd.Series(values, dtype="float64")
        .interpolate(limit=max_gap, limit_area="inside", limit_direction="both")
        .to_numpy(float)
    )


def smooth_series(values: np.ndarray, fps: float, params: dict) -> np.ndarray:
    """Rolling median, short-gap interpolation, then Savitzky-Golay smoothing."""
    median_window = odd_window(float(params["rolling_median_seconds"]), fps)
    polyorder = int(params["savgol_polyorder"])
    savgol_window = odd_window(float(params["savgol_seconds"]), fps, minimum=polyorder + 2)
    if savgol_window <= polyorder:
        savgol_window = polyorder + 3
        if savgol_window % 2 == 0:
            savgol_window += 1
    max_gap = max(1, int(round(float(params["interpolation_max_gap_seconds"]) * fps)))

    median = (
        pd.Series(values, dtype="float64")
        .rolling(window=median_window, center=True, min_periods=2)
        .median()
        .to_numpy(float)
    )
    interpolated = interpolate_small_gaps(median, max_gap)
    filled = pd.Series(interpolated).ffill().bfill().to_numpy(float)
    if np.isfinite(filled).sum() < savgol_window:
        smoothed = interpolated.copy()
    else:
        smoothed = signal.savgol_filter(
            filled, window_length=savgol_window, polyorder=polyorder, mode="interp"
        )
        smoothed[~np.isfinite(interpolated)] = np.nan
    return smoothed


def homography_from_corners(setup: dict) -> np.ndarray:
    source = np.asarray(setup["pixel_corners"], dtype=float)
    target = np.asarray(setup["physical_corners_cm"], dtype=float)
    if source.shape != (4, 2) or target.shape != (4, 2):
        raise ValueError("Each arena setup must contain four pixel and physical corners")
    rows = []
    for (x, y), (u, v) in zip(source, target, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    matrix = vt[-1].reshape(3, 3)
    if abs(matrix[2, 2]) > 1e-9:
        matrix /= matrix[2, 2]
    return matrix


def apply_homography(points_xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=float)
    flat = points_xy.reshape(-1, 2)
    homogeneous = np.column_stack([flat, np.ones(len(flat))])
    projected = homogeneous @ matrix.T
    denominator = projected[:, 2:3]
    output = projected[:, :2] / np.where(np.abs(denominator) > 1e-9, denominator, np.nan)
    return output.reshape(points_xy.shape)


def nanmean_no_warning(values: np.ndarray, axis: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


def load_sleap(path: Path) -> dict[str, np.ndarray | list[str]]:
    with h5py.File(path, "r") as source:
        required = {"tracks", "point_scores", "node_names"}
        missing = required - set(source.keys())
        if missing:
            raise ValueError(f"{path.name} is missing SLEAP datasets: {sorted(missing)}")
        tracks = source["tracks"][...].astype(float)
        scores = source["point_scores"][...].astype(float)
        node_names = [value.decode() if isinstance(value, bytes) else str(value) for value in source["node_names"][...]]
    if tracks.ndim != 4 or tracks.shape[1] != 2:
        raise ValueError(f"Unexpected SLEAP track array shape in {path.name}: {tracks.shape}")
    if scores.shape != (tracks.shape[0], tracks.shape[2], tracks.shape[3]):
        raise ValueError(f"SLEAP point-score shape does not match tracks in {path.name}")
    missing_nodes = set(NODES) - set(node_names)
    if missing_nodes:
        raise ValueError(f"{path.name} has no required nodes: {sorted(missing_nodes)}")
    return {"tracks": tracks, "point_scores": scores, "node_names": node_names}


def load_eeg(path: Path) -> tuple[np.ndarray, float, list[str]]:
    with np.load(path, allow_pickle=True) as source:
        if "eeg" not in source:
            raise ValueError(f"{path.name} has no 'eeg' array")
        eeg = np.asarray(source["eeg"], dtype=np.float32)
        fs = float(np.asarray(source["fs"]).reshape(-1)[0]) if "fs" in source else 500.0
        names = (
            [str(value) for value in np.asarray(source["eeg_channel_names"]).reshape(-1)]
            if "eeg_channel_names" in source
            else list(CHANNELS)
        )
    if eeg.ndim != 2:
        raise ValueError(f"EEG array in {path.name} must be two-dimensional")
    if eeg.shape[0] < eeg.shape[1]:
        eeg = eeg.T
    if eeg.shape[1] < 6 or names[:6] != list(CHANNELS):
        raise ValueError(f"Expected EEG channels {CHANNELS} in {path.name}; got {names}")
    return eeg[:, :6], fs, names[:6]


def prepare_session_behavior(row: pd.Series, params: dict, registry: dict) -> tuple[pd.DataFrame, dict]:
    pose_data = load_sleap(release_path(row["sleap_path"]))
    tracks = np.asarray(pose_data["tracks"], dtype=float)
    scores = np.asarray(pose_data["point_scores"], dtype=float)
    node_names = list(pose_data["node_names"])
    source_indices = [int(row["track_a_source"]), int(row["track_b_source"])]
    if max(source_indices) >= tracks.shape[0] or source_indices[0] == source_indices[1]:
        raise ValueError(f"Invalid frozen track indices for {row['session']}: {source_indices}")

    setup_id = str(row["arena_setup_id"])
    setup = registry["camera_setups"].get(setup_id)
    if setup is None or registry["session_to_setup"].get(str(row["session"])) != setup_id:
        raise ValueError(f"No explicit arena setup for {row['session']}: {setup_id}")
    pixel_to_cm = homography_from_corners(setup)
    fps = float(row["video_fps_hz"])
    n_frames = tracks.shape[-1]
    table = pd.DataFrame({"frame_idx": np.arange(n_frames), "time_s": np.arange(n_frames) / fps})
    table["mouse"] = str(row["mouse"])
    table["session"] = str(row["session"])

    for output_track, source_track in enumerate(source_indices):
        per_track: dict[str, np.ndarray] = {}
        track_scores = scores[source_track]
        for node in NODES:
            node_index = node_names.index(node)
            xy = tracks[source_track, :, node_index, :].T.astype(float)
            confidence = track_scores[node_index]
            bad = ~np.isfinite(confidence) | (confidence < float(params["point_score_threshold"]))
            xy[bad] = np.nan
            smoothed = np.column_stack([
                smooth_series(xy[:, axis], fps, params) for axis in (0, 1)
            ])
            per_track[node] = smoothed
            table[f"t{output_track}_{node}_score"] = confidence
            smoothed_cm = apply_homography(smoothed, pixel_to_cm)
            table[f"t{output_track}_{node}_x_cm"] = smoothed_cm[:, 0]
            table[f"t{output_track}_{node}_y_cm"] = smoothed_cm[:, 1]

        # The trajectory panel uses raw SLEAP body-center coordinates; contact
        # labeling uses the score-filtered and smoothed coordinates above.
        body_node_indices = [node_names.index("body1"), node_names.index("body2")]
        raw_body_xy = tracks[source_track][:, body_node_indices, :]
        raw_center_px = nanmean_no_warning(raw_body_xy, axis=1).T
        raw_center_cm = apply_homography(raw_center_px, pixel_to_cm)
        table[f"raw_t{output_track}_center_x_cm"] = raw_center_cm[:, 0]
        table[f"raw_t{output_track}_center_y_cm"] = raw_center_cm[:, 1]

        smooth_center_px = nanmean_no_warning(
            np.stack([per_track["body1"], per_track["body2"]], axis=0), axis=0
        )
        smooth_center_cm = apply_homography(smooth_center_px, pixel_to_cm)
        table[f"t{output_track}_center_x_cm"] = smooth_center_cm[:, 0]
        table[f"t{output_track}_center_y_cm"] = smooth_center_cm[:, 1]
    distances = []
    pair_names = []
    for node_a in NODES:
        for node_b in NODES:
            ax = table[f"t0_{node_a}_x_cm"].to_numpy(float)
            ay = table[f"t0_{node_a}_y_cm"].to_numpy(float)
            bx = table[f"t1_{node_b}_x_cm"].to_numpy(float)
            by = table[f"t1_{node_b}_y_cm"].to_numpy(float)
            distances.append(np.hypot(ax - bx, ay - by))
            pair_names.append(f"{node_a}:{node_b}")
    distance_matrix = np.column_stack(distances)
    finite = np.isfinite(distance_matrix)
    valid = finite.any(axis=1)
    safe = np.where(finite, distance_matrix, np.inf)
    closest_index = np.argmin(safe, axis=1)
    minimum = np.full(n_frames, np.nan)
    minimum[valid] = safe[valid, closest_index[valid]]
    closest_pair = np.full(n_frames, "", dtype=object)
    closest_pair[valid] = np.asarray(pair_names, dtype=object)[closest_index[valid]]
    contact = valid & (minimum <= float(params["contact_threshold_cm"]))
    table["valid_anypoint_frame"] = valid
    table["min_anypoint_distance_cm"] = minimum
    table["min_anypoint_pair"] = closest_pair
    table["contact_anypoint"] = contact
    table["track_a_source"] = source_indices[0]
    table["track_b_source"] = source_indices[1]

    metadata = {
        "mouse": str(row["mouse"]),
        "session": str(row["session"]),
        "arena_setup_id": setup_id,
        "track_a_source": source_indices[0],
        "track_b_source": source_indices[1],
        "source_track_count": int(tracks.shape[0]),
        "n_frames": int(n_frames),
        "valid_frames": int(valid.sum()),
        "contact_frames": int(contact.sum()),
        "contact_fraction_of_valid_frames": float(contact.sum() / valid.sum()) if valid.any() else np.nan,
        "median_min_distance_cm": float(np.nanmedian(minimum)),
        "eeg_path": str(row["eeg_path"]),
        "sleap_path": str(row["sleap_path"]),
        "eeg_sha256": sha256_file(release_path(row["eeg_path"])),
        "sleap_sha256": sha256_file(release_path(row["sleap_path"])),
    }
    return table, metadata


def label_windows(frame_labels: pd.DataFrame, common_seconds: float, params: dict) -> pd.DataFrame:
    window_seconds = float(params["window_seconds"])
    step_seconds = float(params["window_step_seconds"])
    purity = float(params["window_purity"])
    if common_seconds < window_seconds:
        return pd.DataFrame(columns=["window_id", "start_s", "end_s", "center_s", "label", "contact_frac", "nonsocial_frac", "valid_frac", "n_frames"])
    starts = np.arange(0.0, max(0.0, common_seconds - window_seconds + 1e-9), step_seconds)
    time = frame_labels["time_s"].to_numpy(float)
    contact = frame_labels["contact_anypoint"].to_numpy(bool)
    valid = frame_labels["valid_anypoint_frame"].to_numpy(bool)
    nonsocial = valid & ~contact
    rows = []
    for window_id, start in enumerate(starts):
        end = float(start + window_seconds)
        in_window = (time >= start) & (time < end)
        n = int(in_window.sum())
        if n == 0:
            continue
        contact_fraction = float(contact[in_window].sum() / n)
        nonsocial_fraction = float(nonsocial[in_window].sum() / n)
        valid_fraction = float(valid[in_window].sum() / n)
        if contact_fraction >= purity:
            label = "contact"
        elif nonsocial_fraction >= purity:
            label = "nonsocial"
        else:
            label = "ambiguous"
        rows.append({
            "window_id": int(window_id),
            "start_s": float(start),
            "end_s": end,
            "center_s": float((start + end) / 2),
            "label": label,
            "contact_frac": contact_fraction,
            "nonsocial_frac": nonsocial_fraction,
            "valid_frac": valid_fraction,
            "n_frames": n,
        })
    return pd.DataFrame(rows)


def frame_contact_bouts(frame_labels: pd.DataFrame, fps: float) -> list[dict]:
    """Find contiguous frame-level contact runs; these are independent of EEG windows."""
    contact = frame_labels["contact_anypoint"].to_numpy(bool)
    frame_idx = frame_labels["frame_idx"].to_numpy(int)
    time = frame_labels["time_s"].to_numpy(float)
    rows = []
    index = 0
    bout_id = 0
    while index < len(contact):
        if not contact[index]:
            index += 1
            continue
        start = index
        index += 1
        while index < len(contact) and contact[index] and frame_idx[index] - frame_idx[index - 1] == 1:
            index += 1
        stop = index - 1
        start_s = float(time[start])
        end_s = float(time[stop] + 1.0 / fps)
        rows.append({
            "mouse": str(frame_labels.iloc[start]["mouse"]),
            "session": str(frame_labels.iloc[start]["session"]),
            "bout_id": bout_id,
            "start_frame": int(frame_idx[start]),
            "end_frame": int(frame_idx[stop]),
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": end_s - start_s,
            "n_frames": int(stop - start + 1),
        })
        bout_id += 1
    return rows


def coherence_features(window_eeg: np.ndarray, fs: float, params: dict) -> dict[str, float]:
    """Reproduce the manuscript's one-Hann, one-FFT short-window estimate."""
    x = np.asarray(window_eeg, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 8 or x.shape[1] < 6:
        return {}
    x = signal.detrend(x[:, :6], axis=0, type="constant")
    taper = signal.windows.hann(x.shape[0], sym=False).astype(np.float32)
    spectrum = np.fft.rfft(x * taper[:, None], axis=0)
    frequencies = np.fft.rfftfreq(x.shape[0], d=1.0 / fs)
    window_seconds = float(params["window_seconds"])
    output: dict[str, float] = {}
    for band_name, (low, high) in BANDS.items():
        selected = (frequencies >= max(low, 1.0 / window_seconds)) & (frequencies <= high)
        if not selected.any():
            continue
        for i in range(6):
            for j in range(i + 1, 6):
                cross_spectrum = spectrum[:, i] * np.conj(spectrum[:, j])
                cross = np.nansum(cross_spectrum[selected])
                auto_i = np.abs(spectrum[selected, i]) ** 2
                auto_j = np.abs(spectrum[selected, j]) ** 2
                denominator = np.sqrt(float(np.nansum(auto_i) * np.nansum(auto_j))) + 1e-12
                name = f"coh_{band_name}_{CHANNELS[i]}__{CHANNELS[j]}"
                output[name] = float((abs(cross) / denominator) ** 2)
    return output


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    q_values = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    finite = values[valid]
    if finite.size == 0:
        return q_values
    order = np.argsort(finite)
    ranked = finite[order]
    adjusted = ranked * finite.size / np.arange(1, finite.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    q_values[valid] = restored
    return q_values
