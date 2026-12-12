# Wireless ECoG analysis and figure reproduction

Version 1.0.0 · [中文](README_zh-CN.md) | [Reproduction guide](REPRODUCTION_GUIDE.md)

This repository contains the analysis and figure-reproduction code for the wireless electrophysiology study. Code is organized by manuscript figure. Run commands from this directory; generated outputs go to `result/`.

The companion figure data are distributed separately via Zenodo. Extract the data archive into `data/` at the repository root, with `data/fig1/` through `data/fig6/` and `data/SI/` directly beneath it. The archive includes the final SI4 image and its plotted values in `data/SI/fig4/`.

## Setup

Use 64-bit Python 3.12. In PowerShell:

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

Figure analysis and drawing can run on CPU. Training and live/replay GUI workflows have additional requirements in `requirements-optional.txt` and their module requirements files.

## Main figures

| Figure | Code | Inputs | Output |
| --- | --- | --- | --- |
| 1 | `code/fig1/` | Shorted-input H5 and 16 indexed wireless/commercial NPZs in `data/fig1/` | `result/fig1/` |
| 2 | `code/fig2/` | EEG, labels, model-result and latency tables in `data/fig2/` | `result/fig2/` |
| 3 | `code/fig3/` | Shared EEG in `data/fig2/inputs/eeg/`; figure inputs and overrides in `data/fig3/` | `result/fig3/` |
| 4 | `code/fig4/free_exploration/`, `code/fig4/social/` | EEG, pose CSVs, social analysis H5s and configurations in `data/fig4/` | `result/fig4/` |
| 5 | `code/fig5/` | Visual-stimulation H5 in `data/fig5/` | `result/fig5/` |
| 6 | `code/fig6/` | ECG H5 in `data/fig6/` | `result/fig6/` |

The free-exploration beta seed plots and social high-gamma seed plots remain separate workflows. Quantitative panels are exported for subsequent figure composition.

## Supplementary figures

| Figure | Material or entry point |
| --- | --- |
| SI1–2 | Device and electrode artwork in `data/SI/fig1/` and `data/SI/fig2/` |
| SI3 | `python code/SI/fig3/make_figure.py`: EEG/EMG candidates and expanded waveforms |
| SI4 | Final image: `data/SI/fig4/headcap_vs_free_v3.png`; plotted locomotor values: `data/SI/fig4/summary/` |
| SI5 | `python code/SI/fig5/make_figure.py`: five-cycle cortical waveforms |
| SI6 | `python code/SI/fig6/make_figure.py`: raw and filtered ECG excerpt |

## Data conventions

- Cortical display labels are `V(L), S(L), M(L), M(R), S(R), V(R)`; internal identifiers remain `V1, S1, M1, M2, S2, V2`.
- The mouse5 baseline recording is named `20260601_5_before` throughout the inputs, labels and derived datasets.
- Social analysis uses 11 analyzed pose H5s and their EEG records. Video filenames in the pose metadata identify the source recordings. Free-exploration analysis uses compact pose CSVs and EEG; the data archive includes 15 free-exploration video clips in `data/fig4/free_exploration/inputs/video/`.
- See `data/fig2/README.md` for the intentional time-origin difference between the original mouse7 H5 and its processed NPZ.

## License and attribution

The authors' analysis, training and figure-generation code uses the MIT License; see `LICENSE`.

The live and replay GUI applications (`code/fig2/gui_live/` and `code/fig2/gui_replay/`) use GPL-3.0-only. Install PyQt5 separately to run either GUI. Their `seizure_runtime/` subpackages provide model loading, preprocessing and inference under MIT and can run independently of the GUI. See `THIRD_PARTY_NOTICES.md` for the license that applies to each part of the code and its dependencies.

Recording files and videos are distributed with the data archive rather than with this repository.
