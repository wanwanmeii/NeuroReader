# Supplementary Figure 3

Run from the repository root:

```powershell
python code/SI/fig3/make_figure.py
```

The script reads the registered raw recording at `data/SI/fig3/data.h5` and uses the waveform scoring and plotting workflow in `code/fig1/export_waveform_demo.py`. The raw H5 is byte-identical to `data/fig2/inputs/eeg/mouse4/0512_4_before_1.h5`.

| Panel | File under `result/SI/fig3/` |
| --- | --- |
| a | `Fig3a_top5_candidates.png` |
| b | `Fig3_EEG.png` |
| c | `Fig3_EMG.png` |

Panel a shows the five highest-scoring 10-second EEG and differential EMG windows. Panels b and c use the registered 145.4–154.1 s display window. The plotting data and candidate scores are under `plot_data/`. The recording hash and display settings are in `source.json`.
