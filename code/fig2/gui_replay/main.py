#!/usr/bin/env python3
# Usage:
#   python code/fig2/gui_replay/main.py --replay-type h5 --input data/fig2/inputs/eeg/mouse4/0512_4_before_1.h5 --replay-mode rapid
#   python code/fig2/gui_replay/main.py --replay-type npz --input data/fig2/inputs/eeg/mouse4/0512_4_before_1.npz --replay-mode real

import argparse
import asyncio
import os
import sys
from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
from qasync import QEventLoop

os.environ.setdefault("GUI_REPLAY_MODE", "1")

from mainwindow import MainWindow
from replay_controller import ReplayController


def parse_args():
    parser = argparse.ArgumentParser(description="Replay-enabled neuroReader.", allow_abbrev=False)
    parser.add_argument("--replay-type", choices=["h5", "npz"], default=None)
    parser.add_argument("--input", default=None, help="H5 or NPZ file to replay.")
    parser.add_argument(
        "--replay-mode",
        "--mode",
        dest="replay_mode",
        choices=["rapid", "real"],
        default="rapid",
        help="Replay pacing: rapid processes the next chunk immediately; real follows recorded timestamps.",
    )
    parser.add_argument("--model-profile", default=None, help="Optional profile id from seizure_model/runtime_profiles.yml.")
    return parser.parse_args()


def infer_replay_type(path: Path, explicit_type: str | None = None) -> str | None:
    if explicit_type:
        return explicit_type
    suffix = path.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        return "h5"
    if suffix == ".npz":
        return "npz"
    return None


def choose_replay_file(window: MainWindow) -> tuple[Path, str] | None:
    selected, _ = QFileDialog.getOpenFileName(
        window,
        "Select H5 or NPZ replay file",
        "",
        "Replay files (*.h5 *.hdf5 *.npz);;H5 files (*.h5 *.hdf5);;NPZ files (*.npz);;All files (*.*)",
    )
    if not selected:
        return None
    path = Path(selected).expanduser().resolve()
    replay_type = infer_replay_type(path)
    if replay_type is None:
        QMessageBox.warning(window, "Unsupported replay file", f"Cannot infer replay type from:\n{path}")
        return None
    return path, replay_type


def start_replay(replay: ReplayController, replay_path: Path, replay_type: str, mode: str) -> None:
    if replay_type == "h5":
        replay.start_h5(str(replay_path), mode=mode)
    else:
        replay.start_npz(str(replay_path), mode=mode)


def main():
    args = parse_args()
    replay_path = Path(args.input).expanduser().resolve() if args.input else None
    replay_type = infer_replay_type(replay_path, args.replay_type) if replay_path else None
    if replay_path is not None and not replay_path.exists():
        raise FileNotFoundError(replay_path)
    if replay_path is not None and replay_type is None:
        raise ValueError(f"Cannot infer replay type from: {replay_path}")

    app = QApplication(sys.argv)
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    window = MainWindow()
    window.setWindowTitle("neuroReader Replay")
    replay = ReplayController(window)
    if args.model_profile:
        window.current_seizure_model_profile = args.model_profile
        if hasattr(window, "_populate_seizure_model_combo"):
            window._populate_seizure_model_combo(args.model_profile)
        if hasattr(window, "lbl_seizure_config"):
            window.lbl_seizure_config.setText(window._seizure_config_text())
    window.show()
    window.raise_()
    window.activateWindow()

    def start_or_prompt_replay():
        nonlocal replay_path, replay_type
        if replay_path is None:
            chosen = choose_replay_file(window)
            if chosen is None:
                if hasattr(window, "lbl_seizure_status"):
                    window.lbl_seizure_status.setText("Replay GUI ready. Select a file by restarting with --input or rerun and choose a file.")
                return
            replay_path, replay_type = chosen
        if replay_type is None:
            QMessageBox.warning(window, "Unsupported replay file", f"Cannot infer replay type from:\n{replay_path}")
            return
        start_replay(replay, replay_path, replay_type, args.replay_mode)

    QTimer.singleShot(500, start_or_prompt_replay)
    app.aboutToQuit.connect(replay.stop)
    with loop:
        loop.run_forever()


if __name__ == "__main__":
    main()
