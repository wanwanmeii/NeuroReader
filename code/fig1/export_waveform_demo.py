"""Publish EEG/EMG demos and scored candidates from the original H5."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

import waveform_demo as demo


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "data/SI/fig3/waveform_windows.json"
OUTPUT = ROOT / "result/fig1/waveform_demo"
TIME = "time_within_window_s"
EMG = "EMG_Ch1_minus_Ch8_uv"


def repo_path(path):
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def write_table(frame, path):
    frame.to_csv(path, index=False)
    return pd.read_csv(path, float_precision="round_trip")


def display_table(eeg, emg, fs, eeg_names):
    time, eeg, emg = demo.prepare_display(eeg, emg, fs)
    frame = pd.DataFrame(eeg, columns=[f"{name}_uv" for name in eeg_names])
    frame.insert(0, TIME, time)
    frame[EMG] = emg[:, 0]
    return frame


def plot_display_panel(ax, time, values, kind, title="", names=()):
    traces = demo.channel_offsets(values)
    if kind == "eeg":
        # Separate adjacent channel ranges, including their largest excursions.
        spacing = np.maximum(traces[:, 1:].max(axis=0) - traces[:, :-1].min(axis=0), 0) + 0.35
        offsets = np.r_[np.cumsum(spacing[::-1])[::-1], 0]
        traces += offsets
        ax.set_yticks(offsets, names)
        ax.tick_params(axis="y", length=0, labelcolor=demo.PALETTE["eeg_alt"])
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, integer=True))
        ax.set_ylabel("Normalized amplitude", labelpad=6)
    ax.plot(time, traces, color=demo.PALETTE[kind], linewidth=0.8)
    ax.margins(y=0.06)
    demo.style_panel(ax, title, float(time[0]), float(time[-1]))
    ax.tick_params(axis="y", pad=5)
    return float(np.max(np.abs(traces)))


def plot_demos(output, frame, names, window, dpi):
    start, end = window
    time = frame[TIME].to_numpy()
    for kind, cols, title, height in [
        ("eeg", [f"{name}_uv" for name in names], "Six-channel EEG", 4.9),
        ("emg", [EMG], "Differential EMG (Ch1 − Ch8)", 2.8),
    ]:
        fig, ax = plt.subplots(figsize=(10, height), layout="constrained")
        plot_display_panel(ax, time, frame[cols].to_numpy(), kind,
                           title=f"{title} | {start:.1f}–{end:.1f} s", names=names)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.set_xlabel("Display time within window (s)", labelpad=7)
        demo.save_figure(fig, output / f"data_{kind}_demo.png", dpi=dpi)


def plot_candidates(output, samples, windows, names, label, source_kind, seconds, dpi, *, archive_layout=False):
    panels = []
    for row in windows.itertuples(index=False):
        wave = samples[samples["window_id"].eq(row.window_id)]
        panels.append((row.score, row.start_s, wave[TIME].to_numpy(),
                       wave[[f"{name}_uv" for name in names]].to_numpy(), wave[[EMG]].to_numpy()))
    if archive_layout:
        demo.draw_candidate_grid(output, panels, names, label, source_kind, seconds, dpi)
        return

    n_rows = len(panels)
    fig = plt.figure(figsize=(13, 2.4 * n_rows + 0.75), layout="constrained")
    grid = fig.add_gridspec(n_rows + 1, 2, height_ratios=[0.16] + [1] * n_rows)
    for col, heading in enumerate(("Six-channel EEG", "Differential EMG (Ch1 − Ch8)")):
        header = fig.add_subplot(grid[0, col])
        header.set_axis_off()
        header.text(0, 0.35, heading, transform=header.transAxes, fontsize=11, fontweight="bold")
    left_axes, right_axes, emg_bounds = [], [], []
    for rank, (score, start, time, eeg, emg) in enumerate(panels, 1):
        left = fig.add_subplot(grid[rank, 0], sharex=left_axes[0] if left_axes else None)
        right = fig.add_subplot(grid[rank, 1], sharex=left)
        title = f"Rank {rank}  |  {start:.1f}–{start + seconds:.1f} s  |  Score {score:.2f}"
        plot_display_panel(left, time, eeg, "eeg", title=title, names=names)
        emg_bounds.append(plot_display_panel(right, time, emg, "emg"))
        left_axes.append(left)
        right_axes.append(right)
        for ax in (left, right):
            ax.tick_params(axis="x", labelbottom=rank == n_rows)
    bound = max(1.0, max(emg_bounds) * 1.06)
    for ax in right_axes:
        ax.set_ylim(-bound, bound)
    left_axes[0].set_xlim(0, max(seconds, max(panel[2][-1] for panel in panels)))
    left_axes[0].xaxis.set_major_locator(MultipleLocator(2))
    fig.supxlabel("Display time within window (s)", fontsize=10)
    demo.save_figure(fig, output, dpi=dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--start", type=float, help="Override the device-time start of the two demos.")
    parser.add_argument("--end", type=float, help="Override the device-time end of the two demos.")
    parser.add_argument("--include-top1", action="store_true",
                        help="Recreate the historical manually selected Top 1 in a separate directory.")
    args = parser.parse_args()
    if args.include_top1 and args.output_dir.resolve() == OUTPUT:
        parser.error("--include-top1 requires a separate --output-dir.")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    h5 = args.h5 or ROOT / config["source_h5"]
    label = config["original_filename"] if args.h5 is None else h5.name
    with h5.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.h5 is None and source_sha256 != config["source_sha256"]:
        raise ValueError(f"Unexpected SHA-256 for the registered waveform H5: {h5}")
    window = tuple(value if value is not None else default for value, default in
                   zip((args.start, args.end), config["demo_window_s"]))
    time, eeg, emg, fs, names, source_kind = demo.load_recording(h5)
    start, end = window
    if not time[0] <= start < end <= time[-1]:
        raise ValueError(f"Demo window {start:g}–{end:g} s is outside the recording.")
    avg_fs = (len(time) - 1) / (time[-1] - time[0])
    eeg = demo.highpass_demo(eeg, fs)
    emg = demo.highpass_demo(emg, fs)
    seconds, step = config["candidate_window_s"], config["scan_step_s"]
    ranks = demo.rank_windows(time, eeg, emg, seconds, step, None)[:config["candidate_count"]]
    if args.include_top1:
        ranks += demo.rank_windows(time, eeg, emg, seconds, step, config["historical_top1_start_s"])

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    begin, stop = time.searchsorted([start, end], side="left")
    waveform = write_table(display_table(eeg[begin:stop], emg[begin:stop], avg_fs, names),
                           output / "waveform_source.csv")
    tables, entries = [], []
    for index, (score, begin, stop, start_s) in enumerate(ranks):
        window_id = f"w{index + 1}"
        tables.append(display_table(eeg[begin:stop], emg[begin:stop], avg_fs, names).assign(window_id=window_id))
        entries.append(dict(window_id=window_id, selection="ranked" if index < config["candidate_count"] else "manual",
                            start_s=start_s, nominal_end_s=start_s + seconds, first_h5_sample=begin,
                            last_h5_sample=stop - 1, first_device_time_s=time[begin],
                            last_device_time_s=time[stop - 1], score=score))
    candidates = write_table(pd.concat(tables, ignore_index=True), output / "candidate_waveform_source.csv")
    windows = write_table(pd.DataFrame(entries), output / "candidate_windows.csv")

    demo.set_style()
    dpi = config["dpi"]
    plot_demos(output, waveform, names, window, dpi)
    plot_candidates(output / "data_top5_candidates.png", candidates, windows[windows["selection"].eq("ranked")],
                    names, label, source_kind, seconds, dpi)
    if args.include_top1:
        plot_candidates(output / "data_top1_candidates.png", candidates, windows[windows["selection"].eq("manual")],
                        names, label, source_kind, seconds, dpi, archive_layout=True)

    source = dict(
        source_h5=repo_path(h5), sha256=source_sha256,
        original_recording_sha256_verified=source_sha256 == config["source_sha256"],
        configuration=repo_path(CONFIG), start_s=start, end_s=end,
        source_kind=source_kind, nominal_sampling_hz=fs, average_sampling_hz=avg_fs,
        display_sampling_hz=1 / float(waveform[TIME].iloc[1]),
        high_pass_hz=demo.DEMO_HIGHPASS_HZ,
        eeg_display_band_hz=[demo.EEG_DISPLAY_LOW_HZ, demo.EEG_DISPLAY_HIGH_HZ],
        emg_display_band_hz=[demo.EMG_DISPLAY_LOW_HZ, demo.EMG_DISPLAY_HIGH_HZ],
        emg="Ch1 minus Ch8",
        display_normalization="median-centered and divided by channel 95th percentile of absolute deviations",
        candidate_window_s=seconds, scan_step_s=step,
        display_layout="EEG channels are vertically offset. Differential EMG is labeled in normalized units.",
    )
    (output / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported waveform figures, scores and plotting CSVs to {output}")


if __name__ == "__main__":
    main()
