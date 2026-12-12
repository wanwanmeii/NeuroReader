# Figure 6 Wireless ECG

Run from the repository root:

```powershell
python code/fig6/replot_ecg.py
```

The entry point reads `data/fig6/inputs/ecg/20260730_173214_TEST/data.h5` and exports the four quantitative panels and drawing tables to `result/fig6/release_panels/`.

| Panel | Content | Output stem |
| --- | --- | --- |
| b | QRS-aligned cardiac cycles and mean plus sample SD | `Fig6_b_aligned_cycles` |
| c | Representative ECG morphology and fiducial annotations | `Fig6_c_ecg_morphology` |
| d | Accepted RR-interval distribution | `Fig6_d_rr_distribution` |
| e | Instantaneous heart rate | `Fig6_e_instantaneous_heart_rate` |

Panel a uses author-prepared electrode artwork. `analysis.py` implements the common analysis, and `make_ecg_panels_separate.py` draws the panels. `replot_ecg.py` supplies the packaged input/output paths and enables manuscript annotations.

## Analysis

The derived ECG is Ch8 minus Ch1. Sampling rate is estimated from the median positive timestamp difference. A third-order 3–40 Hz Butterworth zero-phase filter precedes negative-going QRS detection, with a 75 ms minimum separation and prominence of three times the MAD-based noise estimate. Accepted intervals span 75–200 ms within recording seconds 80–560. Heart rate is 60 divided by the accepted interval in seconds.

Intervals use sample-index differences divided by the estimated sampling rate. The aligned panel uses the first 30 eligible beats within seconds 300–310, with a -45 to +70 ms window and sample SD (ddof=1).

Reference descriptive values are 4,289 accepted intervals, median RR 110 ms and median heart rate approximately 545.455 beats/min.

For tables only, run `python code/fig6/analysis.py`; outputs go to `result/fig6/plot_data/`. Supplementary Figure 6 uses `code/SI/fig6/make_figure.py` and the excerpt CSV in `data/SI/fig6/`.
