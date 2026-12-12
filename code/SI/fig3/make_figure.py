"""Reproduce Supplementary Figure 3a–c from the registered EEG/EMG recording."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_H5 = ROOT / "data/SI/fig3/data.h5"
CONFIG = ROOT / "data/SI/fig3/waveform_windows.json"
EXPORTER = ROOT / "code/fig1/export_waveform_demo.py"
DEFAULT_OUTPUT = ROOT / "result/SI/fig3"
FIGURES = {
    "data_top5_candidates.png": "Fig3a_top5_candidates.png",
    "data_eeg_demo.png": "Fig3_EEG.png",
    "data_emg_demo.png": "Fig3_EMG.png",
}
TABLES = ("waveform_source.csv", "candidate_windows.csv", "candidate_waveform_source.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    source = args.h5.resolve()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["source_sha256"]:
        raise ValueError(
            f"Unexpected SHA-256 for {source}: expected {config['source_sha256']}, found {digest}"
        )

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as work_dir:
        work = Path(work_dir)
        subprocess.run(
            [sys.executable, str(EXPORTER), "--h5", str(source), "--output-dir", str(work)],
            cwd=ROOT,
            check=True,
        )
        metadata = json.loads((work / "source.json").read_text(encoding="utf-8"))
        if not metadata["original_recording_sha256_verified"]:
            raise ValueError(f"Source changed during export: {source}")
        metadata.update(
            source_sha256=metadata["sha256"],
            display_window_s=[metadata["start_s"], metadata["end_s"]],
            emg_definition=metadata["emg"],
            plot_csv="plot_data/waveform_source.csv",
            candidate_csvs=[f"plot_data/{name}" for name in TABLES[1:]],
            outputs=list(FIGURES.values()),
        )
        (work / "source.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        files = {**FIGURES, **{name: f"plot_data/{name}" for name in TABLES}}
        files["source.json"] = "source.json"
        for name in files:
            if not (work / name).is_file():
                raise FileNotFoundError(f"Missing waveform export: {name}")
        (output / "plot_data").mkdir(exist_ok=True)
        for name, destination in files.items():
            (work / name).replace(output / destination)

    print(f"Exported Supplementary Figure 3a–c to {output}")


if __name__ == "__main__":
    main()
