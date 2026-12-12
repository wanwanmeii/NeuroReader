"""Stage 1: turn frozen SLEAP tracks into frame labels and contact bouts."""

from __future__ import annotations

import json

import pandas as pd

from common import (
    ARENA_PATH,
    BEHAVIOR_DIR,
    ROOT,
    frame_contact_bouts,
    prepare_session_behavior,
    read_parameters,
    read_sessions,
    session_key,
    write_csv,
)


def main() -> None:
    params = read_parameters()
    registry = json.loads(ARENA_PATH.read_text(encoding="utf-8"))
    sessions = read_sessions()
    BEHAVIOR_DIR.mkdir(parents=True, exist_ok=True)
    bout_rows = []
    summary_rows = []
    mismatches = []

    for _, row in sessions.iterrows():
        frame_labels, metadata = prepare_session_behavior(row, params, registry)
        key = session_key(row)
        frame_path = BEHAVIOR_DIR / f"{key}_frames.csv"
        write_csv(frame_labels, frame_path)
        bouts = frame_contact_bouts(frame_labels, float(row["video_fps_hz"]))
        bout_rows.extend(bouts)

        reference_frames = int(row["reference_frame_count"])
        reference_contacts = int(row["reference_contact_frames"])
        metadata["frame_count_matches_reference"] = len(frame_labels) == reference_frames
        metadata["contact_frames_match_reference"] = metadata["contact_frames"] == reference_contacts
        metadata["contact_bouts"] = len(bouts)
        metadata["frame_labels_file"] = str(frame_path.relative_to(ROOT))
        summary_rows.append(metadata)

        status = "MATCH" if metadata["contact_frames_match_reference"] else "REVIEW"
        if not metadata["frame_count_matches_reference"] or not metadata["contact_frames_match_reference"]:
            mismatches.append(f"{row['mouse']}/{row['session']}")
        print(
            f"[{status}] {row['mouse']}/{row['session']}: "
            f"frames={len(frame_labels)}, valid={metadata['valid_frames']}, "
            f"contact={metadata['contact_frames']}, bouts={len(bouts)}",
            flush=True,
        )

    write_csv(pd.DataFrame(summary_rows), BEHAVIOR_DIR / "session_qc_summary.csv")
    write_csv(pd.DataFrame(bout_rows), BEHAVIOR_DIR / "contact_bouts.csv")
    print(f"Saved frame labels and bout table under {BEHAVIOR_DIR}")
    if mismatches:
        raise RuntimeError("Frame/contact labels differ from frozen QC for: " + ", ".join(mismatches))


if __name__ == "__main__":
    main()
