"""Stage 2: label EEG windows and calculate all short-window connectivity bands."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    BEHAVIOR_DIR,
    FEATURE_DIR,
    WINDOW_DIR,
    coherence_features,
    label_windows,
    load_eeg,
    read_parameters,
    read_sessions,
    release_path,
    session_key,
    write_csv,
)


def main() -> None:
    params = read_parameters()
    sessions = read_sessions()
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    for _, row in sessions.iterrows():
        key = session_key(row)
        labels_path = BEHAVIOR_DIR / f"{key}_frames.csv"
        frame_labels = pd.read_csv(labels_path)
        eeg, fs, _ = load_eeg(release_path(row["eeg_path"]))
        expected_fs = float(row["eeg_fs_hz"])
        if not np.isclose(fs, expected_fs):
            raise ValueError(f"Sampling-rate mismatch in {row['session']}: manifest={expected_fs}, NPZ={fs}")

        eeg_seconds = eeg.shape[0] / fs
        pose_seconds = float(frame_labels["time_s"].iloc[-1]) + 1.0 / float(row["video_fps_hz"])
        common_seconds = min(eeg_seconds, pose_seconds)
        windows = label_windows(frame_labels, common_seconds, params)
        window_path = WINDOW_DIR / f"{key}_windows.csv"
        write_csv(windows, window_path)

        accepted = windows[windows["label"].isin(["contact", "nonsocial"])]
        feature_rows = []
        for window in accepted.itertuples(index=False):
            start = int(round(float(window.start_s) * fs))
            stop = int(round(float(window.end_s) * fs))
            segment = eeg[start:stop]
            if start < 0 or stop > len(eeg) or len(segment) < 16:
                continue
            row_data = {
                "mouse": str(row["mouse"]),
                "session": str(row["session"]),
                "window_id": int(window.window_id),
                "start_s": float(window.start_s),
                "end_s": float(window.end_s),
                "center_s": float(window.center_s),
                "label": str(window.label),
                "contact_frac": float(window.contact_frac),
                "nonsocial_frac": float(window.nonsocial_frac),
                "valid_frac": float(window.valid_frac),
                "sample_start": start,
                "sample_stop": stop,
            }
            row_data.update(coherence_features(segment, fs, params))
            feature_rows.append(row_data)

        features = pd.DataFrame(feature_rows)
        feature_path = FEATURE_DIR / f"{key}_window_features.csv"
        write_csv(features, feature_path)
        label_counts = windows["label"].value_counts().to_dict() if not windows.empty else {}
        summaries.append(
            {
                "mouse": str(row["mouse"]),
                "session": str(row["session"]),
                "eeg_samples": int(eeg.shape[0]),
                "eeg_seconds": eeg_seconds,
                "pose_seconds": pose_seconds,
                "common_seconds": common_seconds,
                "n_windows_total": int(len(windows)),
                "n_contact_windows": int(label_counts.get("contact", 0)),
                "n_nonsocial_windows": int(label_counts.get("nonsocial", 0)),
                "n_ambiguous_windows": int(label_counts.get("ambiguous", 0)),
                "n_feature_windows": int(len(features)),
                "windows_file": str(window_path.relative_to(WINDOW_DIR.parent.parent)),
                "features_file": str(feature_path.relative_to(FEATURE_DIR.parent.parent)),
            }
        )
        print(
            f"[{row['mouse']}/{row['session']}] windows={len(windows)} "
            f"contact={label_counts.get('contact', 0)} nonsocial={label_counts.get('nonsocial', 0)} "
            f"ambiguous={label_counts.get('ambiguous', 0)} features={len(features)}",
            flush=True,
        )

    write_csv(pd.DataFrame(summaries), WINDOW_DIR / "session_window_summary.csv")
    print(f"Saved EEG windows and features under {WINDOW_DIR.parent}")


if __name__ == "__main__":
    main()
