# Reproduction guide

[中文](REPRODUCTION_GUIDE_zh-CN.md) | [Overview](README.md)

Run commands from the directory containing `code/` and `data/`. Use 64-bit Python 3.12. Generated results go to `result/`; inputs remain in `data/`.

Before running the commands below, extract the separate Zenodo data archive into `data/`. The archive contains the Fig. 1-6 inputs and the supplementary materials, including the final SI4 image and plotted locomotor values.

## Setup

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

Set `$py` again in a new PowerShell session. Use a script's `--output-dir` option where available for an independent output directory. A nonzero exit code means the command failed, even if partial output exists.

## Figure 1

```powershell
& $py code/fig1/replot_e.py --png-only
& $py code/fig1/replot_fgh.py --png-only
```

Panel e reads `data/fig1/inputs/shorted_noise/data.h5`, using a 1,000 Hz uniform grid, 5 s RMS windows and 16 Hz PSD smoothing. Outputs are in `result/fig1/replotted/panel_e/`.

Panels f–h recompute metrics from 16 NPZs in `data/fig1/analysis_segments/signals/` (8 wireless and 8 commercial). The parent directory's `source_index.csv` maps the signal arrays to recording IDs. These are analysis inputs exported by the acquisition loaders. Tables go to `result/fig1/from_segments/`; panels go to `result/fig1/replotted/`. Use `replot_fgh.py --tables-dir PATH` to draw from another compatible result-table directory. Panels a–d use author-prepared artwork.

## Figure 2

```powershell
& $py code/fig2/figures/remake_fig2/export_fig2_model_comparison_combined.py --png-only
```

Panel c reads seven-model, ten-seed scores and latency summaries from `data/fig2/fig2_plot_inputs/`. Output: `result/fig2/figures/remake_individual_panels/Fig2_c_model_comparison_vertical.png`. Run without `--png-only` for the supported layout variants. Panels a–b use author-prepared architecture and GUI images.

## Figure 3

```powershell
& $py code/fig3/full_chain/run_from_npz.py --tables-only
& $py code/fig3/figure3/export_word_panels.py --manuscript-only
```

The first command computes PLV/wPLI, band power, sharp-transient rates and embedding summaries for mouse6, mouse4, mouse5 and mouse12 from six-channel 500 Hz NPZs. Shared EEG is in `data/fig2/inputs/eeg/`; designated mouse12 inputs are in `data/fig3/npz_overrides/`.

The second command independently draws the manuscript panels from `data/fig3/figure_ready/` and the figure assets. Outputs are in `result/fig3/from_npz/` and `result/fig3/word_panels/with_text/`. The t-SNE panel uses the saved drawing coordinates.

## Figure 4

```powershell
& $py code/fig4/free_exploration/run_reproduction.py --config config.yaml --manuscript-only
& $py code/fig4/social/run_all.py --manuscript-only
```

Free exploration reads EEG, pose CSVs, session lists and arena settings in `data/fig4/free_exploration/`. It analyzes 14 sessions from four mice; the representative trajectory is separate. Outputs go to `result/fig4/free_exploration/`.

Social analysis reads 11 EEG/pose records using `code/fig4/social/config/sessions.csv`. Analyzed pose coordinates are provided as `.analysis.h5` files under `data/fig4/social/inputs/sleap/`. Outputs go to `result/fig4/social/`; the paired analysis uses five mice.

Free-exploration original video segments are in `data/fig4/free_exploration/inputs/video/`.

The two seed-plot entry points are:

```powershell
& $py code/fig4/free_exploration/plot_beta_seed_profile.py
& $py code/fig4/social/paper_panels.py --formats png --text-only
```

## Figure 5

```powershell
& $py code/fig5/redraw_001_time_stack.py --png-only --mark-extrema --extrema-guides
& $py code/fig5/redraw_001_specparam.py --png-only
```

Both read `data/fig5/inputs/ssvep/001-20260520_182913_5_full_sparkle_1min_5Hz/data.h5`. Nominal stimulation is 5 Hz; waveform analysis uses a 5.25 Hz reference. Spectra use 8 s Hann windows with 50% overlap. Markers identify detected extrema of the mean waveform. Outputs, including the 80 five-cycle windows and harmonic tables, go to `result/fig5/from_recording/`.

## Figure 6

```powershell
& $py code/fig6/replot_ecg.py
```

Input: `data/fig6/inputs/ecg/20260730_173214_TEST/data.h5`. Analysis computes Ch8 minus Ch1, applies 3–40 Hz filtering, detects QRS fiducials and derives accepted RR intervals and heart rate. Panels and drawing tables go to `result/fig6/release_panels/` and its `plot_data/` directory. For tables only, run `python code/fig6/analysis.py`; output is `result/fig6/plot_data/`.

## Supplementary figures

SI1–2 artwork is in `data/SI/fig1/` and `data/SI/fig2/`.

```powershell
& $py code/SI/fig3/make_figure.py
& $py code/SI/fig5/make_figure.py
& $py code/SI/fig6/make_figure.py
```

- SI3 reads the H5 and `waveform_windows.json` in `data/SI/fig3/`. It writes the five-candidate grid and expanded EEG/EMG waveforms to `result/SI/fig3/`.
- SI4 is provided as the final author-prepared image: `data/SI/fig4/headcap_vs_free_v3.png`.
- SI5 reads the 80 five-cycle windows and mean in `data/SI/fig5/`, writing `result/SI/fig5/Fig5_five_cycle_windows.png`.
- SI6 reads `data/SI/fig6/representative_10s.csv`, writing `result/SI/fig6/Fig6_raw_and_filtered_ECG.png`.

SI3/5/6 accept `--output-dir`. SI5 also accepts `--data-dir`; SI6 accepts `--csv`.

## Training and GUI

Install the relevant optional/module dependencies in a separate environment for training or GUI work:

```powershell
& $py code/fig2/preprocessing/preprocessing.py --help
& $py code/fig2/pseudo_online/build_pseudo_online_window_dataset.py --help
& $py code/fig2/benchmark/run_fair_model_comparison.py --help
& $py code/fig2/gui_replay/main.py --help
```

Offline preprocessing produces 500 Hz NPZs. Detector inputs are 4 s windows at 256 Hz within a 30 s context. Dataset definitions are in `data/fig2/derived_datasets/source/`. GUI deployment uses configured shared-context rolling preprocessing; training and deployment preprocessing are documented separately. Runtime profiles and trained, fixed model weights are stored under the live/replay modules.

Recording IDs are consistent, including `20260601_5_before`. For the documented mouse7 seizure recording, NPZ time zero corresponds approximately to 130 s after H5 start; apply that mapping once when aligning sources. Paper documents and demonstration videos are supplied alongside this repository directory.
