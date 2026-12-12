# Supplementary Figure 6

This entry draws the raw and filtered 10 s ECG excerpt from `data/SI/fig6/representative_10s.csv`.

Run from the repository root:

```powershell
python code/SI/fig6/make_figure.py
```

Output: `result/SI/fig6/Fig6_raw_and_filtered_ECG.png`. Use `--output-dir PATH` to choose another output directory.

The source recording is `data/fig6/inputs/ecg/20260730_173214_TEST/data.h5`. `python code/fig6/analysis.py` computes the ECG and beat-interval tables from this H5 and writes them to `result/fig6/plot_data/`.
