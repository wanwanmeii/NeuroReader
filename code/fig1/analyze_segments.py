"""Recompute the Fig. 1f–h analysis from the registered signal NPZs.

The exported arrays include channel selection and timing cleanup performed by
the acquisition loaders. Recording metadata supplies acquisition quality fields.
"""

from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd

import compare_wireless_vs_edf_all_records as analysis


ROOT = Path(__file__).resolve().parents[2]
SIGNALS_DIR = ROOT / "data/fig1/analysis_segments/signals"
SOURCE_INDEX = ROOT / "data/fig1/analysis_segments/source_index.csv"
REFERENCE_DIR = ROOT / "data/fig1/reference"
OUTPUT_DIR = ROOT / "result/fig1/from_segments"
ACQUISITION_FIELDS = (
    "source_valid_sample_ratio", "timestamp_duplicate_fraction",
    "timestamp_gap_fraction", "sample_coverage_ratio", "max_gap_ms",
)


def canonicalize(table, aliases):
    wireless = table["system"].eq("wireless")
    table.loc[wireless, "recording_id"] = table.loc[wireless, "recording_id"].replace(aliases)
    return table


def load_source_index(path, signals_dir):
    sources = pd.read_csv(path, dtype=str, keep_default_na=False)
    counts = sources["system"].value_counts().to_dict()
    if counts != {"commercial": 8, "wireless": 8}:
        raise ValueError(f"Expected eight wireless and eight commercial inputs in {path}: {counts}")
    if (sources.duplicated(["system", "canonical_recording_id"]).any()
            or not sources["signal_npz"].is_unique):
        raise ValueError(f"Duplicate canonical recording in {path}")

    files = []
    missing = []
    for entry in sources.sort_values("signal_npz").itertuples(index=False):
        filename = f"{entry.system}__{entry.exported_recording_id}.npz"
        if Path(entry.signal_npz).name != filename or not entry.canonical_recording_id:
            raise ValueError(f"Inconsistent source mapping in {path}: {entry.signal_npz}")
        signal = signals_dir / filename
        if not signal.is_file():
            missing.append(str(signal))
        files.append((entry, signal))
    if missing:
        raise FileNotFoundError("Missing registered Fig. 1 signal files:\n" + "\n".join(missing))
    return files


def load_signal(path, source):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != source.sha256:
        raise ValueError(f"SHA-256 mismatch for registered signal: {path}")

    fields = {"fs_hz", "eeg_uv", "emg_uv", "eeg_channel_names", "emg_channel_name", "source_file"}
    with np.load(path, allow_pickle=False) as packet:
        if missing := fields - set(packet.files):
            raise ValueError(f"Missing NPZ fields in {path.name}: {', '.join(sorted(missing))}")
        fs = float(packet["fs_hz"])
        eeg, emg = packet["eeg_uv"], packet["emg_uv"]
        eeg_names = packet["eeg_channel_names"]
        emg_name = str(packet["emg_channel_name"])
        original_source = str(packet["source_file"])

    samples, channels = int(source.samples), int(source.eeg_channels)
    if (eeg.shape != (samples, channels) or emg.shape != (samples,)
            or eeg_names.shape != (channels,) or not np.isfinite(fs) or fs <= 0
            or not np.isclose(fs, float(source.fs_hz), rtol=1e-9, atol=0)):
        raise ValueError(f"Signal shape, channel metadata or sampling rate differs from the index: {path.name}")
    resolved = path.resolve()
    source_path = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)
    summary = dict(
        system=source.system, recording_id=source.canonical_recording_id, npz=path.name,
        samples=samples, eeg_channels=channels, fs_hz=fs, original_source=original_source,
        exported_recording_id=source.exported_recording_id, signal_npz=source_path, sha256=digest,
    )
    return summary, eeg, emg, eeg_names.tolist(), emg_name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals-dir", type=Path, default=SIGNALS_DIR,
                        help="Directory containing the 16 signal NPZs named in the source index.")
    parser.add_argument("--source-index", type=Path, default=SOURCE_INDEX,
                        help="CSV mapping registered filenames to recording IDs and hashes.")
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR,
                        help="Directory containing recording-level acquisition metadata.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--validate-inputs-only", action="store_true")
    args = parser.parse_args(argv)

    files = load_source_index(args.source_index, args.signals_dir)
    aliases = {row.exported_recording_id: row.canonical_recording_id for row, _ in files
               if row.system == "wireless" and row.exported_recording_id != row.canonical_recording_id}
    out = args.output_dir.resolve()
    if out in {args.reference_dir.resolve(), REFERENCE_DIR}:
        parser.error("--output-dir must differ from the frozen reference directory.")
    out.mkdir(parents=True, exist_ok=True)

    ref = None
    if not args.validate_inputs_only:
        ref = canonicalize(pd.read_csv(args.reference_dir / "recording_level_metrics.csv"), aliases)
        ref = ref.loc[ref.signal_type.eq("eeg")].set_index(["system", "recording_id"], verify_integrity=True)

    input_rows, window_rows, psd_rows = [], [], []
    for source, path in files:
        summary, eeg, emg, eeg_names, emg_name = load_signal(path, source)
        input_rows.append(summary)
        if ref is None:
            continue

        system, recording_id = summary["system"], summary["recording_id"]
        fs, source_file = summary["fs_hz"], summary["signal_npz"]
        try:
            qc = ref.loc[(system, recording_id)]
        except KeyError as error:
            raise ValueError(f"No acquisition metadata row for {path.name} ({recording_id})") from error
        meta = analysis.SourceMeta(
            source_file=source_file, recording_id=recording_id, system=system,
            original_fs_hz=float(qc.original_fs_hz_median), duration_s=len(eeg) / fs,
            **{key: float(qc[key + "_median"]) for key in ACQUISITION_FIELDS},
        )
        recording = analysis.LoadedRecording(
            source_file=source_file, recording_id=recording_id, system=system, fs=fs,
            eeg_uv=eeg, eeg_names=eeg_names, emg_uv=emg, emg_name=emg_name, meta=meta,
        )
        windows, psd, _ = analysis.preprocess_recording(recording)
        window_rows.extend(windows)
        psd_rows.extend(psd)

    pd.DataFrame(input_rows).to_csv(out / "validated_signal_inputs.csv", index=False)
    print(f"Verified {len(input_rows)} indexed NPZs (8 wireless and 8 commercial) under {args.signals_dir}.")
    if args.validate_inputs_only:
        return

    windows = analysis.add_artifact_and_quiet_labels(pd.DataFrame(window_rows))
    channels = analysis.summarize_channel_recordings(windows)
    recordings = analysis.collapse_to_recording_level(channels)
    psd = analysis.aggregate_clean_window_psd(pd.DataFrame(psd_rows), windows)
    for name, frame in (
        ("window_metrics", windows), ("channel_recording_metrics", channels),
        ("recording_level_metrics", recordings), ("psd_per_recording", psd),
        ("group_descriptive_summary", analysis.make_group_summary(recordings)),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)

    print(f"Recomputed Fig. 1f–h source tables: {out}")


if __name__ == "__main__":
    main()
