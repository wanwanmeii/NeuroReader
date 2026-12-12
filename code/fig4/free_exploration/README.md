# Free-exploration EEG comparison: Fig. 4a-d reproduction

This module produces Fig. 4a-d: the free-exploration trajectory, speed and behavioural-state examples, and the comparison of EEG coherence between the still and moving states.

## One-command reproduction

Run from the repository root in PowerShell:

```powershell
Push-Location code/fig4/free_exploration
python run_reproduction.py --config config.yaml
Pop-Location
```

Dependency ranges are in `requirements.txt` in this directory. The configuration file is the only parameter entry point; `run_reproduction.py` requires an explicit `--config` and does not fall back to code defaults for experimental parameters. Analysis parameters, input paths and output paths are all set in `config.yaml`.

## Data scope

The animal-level statistics include 14 recordings from four mice: mouse2 (8), mouse3 (3), mouse4 (1) and mouse6 (2). Panels a-c use a separate long mouse4 recording to show the trajectory and speed. The input manifest, calibration parameters and EEG pairing are given in the configuration tables referenced by `config.yaml`.

## Processing

### 1. From SLEAP pose to smoothed tracks

`prepare_sleap_points.py` builds the compact point tables from the full SLEAP analysis CSVs. When a frame contains several rows, rows are sorted first by the number of valid coordinates and then by SLEAP instance score, and the highest-ranked row is kept; the output contains the frame index, the instance score, and the x and y coordinates and point scores of body1 and body2.

Smoothing is performed by `smooth_tracks.py`; every parameter comes from the YAML file:

1. For each frame the point scores of body1 and body2 are checked separately; points below `0.2` or with invalid coordinates are set to missing.
2. The surviving body-point coordinates are averaged per frame; when only one point is valid that point is used, and when both are invalid the value stays missing.
3. A rolling median centred on the current frame is applied to x and y separately. At 30 fps, `0.5 s` corresponds to 15 frames.
4. Linear interpolation fills internal gaps only; `limit=30` allows at most 30 frames of forward filling per gap in the default direction. Any part of a longer gap that cannot be filled stays missing. To run the SG filter the sequence edges are temporarily padded forward and backward, but positions that were originally missing are restored to missing in the SG output.
5. Savitzky–Golay smoothing is applied to the interpolated x and y separately: nominal `0.8 s` with a second-order polynomial. At 30 fps the code adjusts the window to 25 frames to satisfy the odd-window requirement.
6. Pixel coordinates are converted to cm by a homography built from the four video arena corners and their physical coordinates in `arena_registry.json`. Speed is the Euclidean distance between consecutive valid smoothed positions multiplied by 30 fps; negative values and values above `120 cm/s` are discarded as invalid.

### 2. Panels a-c

- **a: example trajectory.** Uses the long mouse4 recording and draws the smoothed track in the 40 x 40 cm arena together with the arena boundary and centre zone. The animal-level statistics use the 14 recordings listed above.
- **b: speed and behavioural-state example.** Shows the smoothed speed from `300 s` onward for that recording. Frames below `0.5 cm/s` are first labelled still and frames at or above the threshold moving. To suppress brief flicker, the background label of each video frame is determined by a `1 s` window centred on that frame: still or moving is shown only when at least `90%` of the valid labels in the window agree, otherwise grey mixed/unclassified is shown.
- **c: speed distribution.** Uses the valid non-negative speeds after `300 s` in the same example recording, drawing 35 equal-width bins over `0-5 cm/s` with the cumulative probability curve overlaid.

The PDF is normalised over all valid speed samples in that interval, including samples outside the displayed range. Within `0-5 cm/s` the PDF integral and `CDF(5)` are both approximately `0.8385`.

The PDF uses a broken axis: the lower main axis shows `0-0.9` and the upper part shows the first high-density bin, annotated with the density and count of the highest bin. The CDF uses a continuous `0-1` vertical axis. Full plotting parameters and the numerical summary are written to `derived/speed_density_summary.json`.

### 3. Labelling EEG windows as still or moving

`coherence_analysis.py` processes each of the 14 statistical sessions. Valid video frames are first split into still and moving by the `0.5 cm/s` threshold; left-aligned `1 s` behavioural windows are then taken from `t=0` in `0.5 s` steps. A window receives a state label only when at least `90%` of its frames belong to the same state; otherwise it is rejected and excluded from panel d. This window rule differs from the centred colouring of panel b: panel d uses left-aligned windows to align with the EEG.

For every window that passes the behavioural filter, 1 s of EEG data is taken directly from the NPZ at the same start time. The input sampling rate is `500 Hz`, giving 500 points per channel per window; only the first six channels are used, internally ordered `V1, S1, M1, M2, S2, V2`. Panel d displays the labels `V(L), S(L), M(L), M(R), S(R), V(R)`; display names and data channel order are configured separately. An EEG window is also discarded when fewer than `99%` of its EEG samples are finite. Behavioural and EEG times are aligned in seconds and are not resampled in this workflow.

### 4. Bandwise coherence

For each session and state, all qualifying EEG windows are pooled into one estimate. Each 1 s window is demeaned per channel and multiplied by 3 DPSS tapers, configured with time-bandwidth `NW=2` and `K=3`; an rFFT is applied per taper. A 1 s window at 500 Hz has a fundamental spacing of 1 Hz. Cross-spectra and auto-spectra are then averaged over **all windows of that state and all tapers**:

\[
\widehat C_{xy}(f)=\frac{|\operatorname{mean}(X_x(f)X_y^*(f))|^2}
{\operatorname{mean}(|X_x(f)|^2)\operatorname{mean}(|X_y(f)|^2)}.
\]

Averaging coherence arithmetically within each band gives the raw bandwise coherence `C`. Frequency bins in `[49,51]`, `[99,101]` and `[149,151] Hz`, around the mains frequency and its second and third harmonics, are excluded from the average. Bands are delta 1-4, theta 4-8, alpha 8-13, beta 15-30, low gamma 30-50, high gamma 50-80 and high frequency 80-200 Hz, with the upper bound excluded. The full statistics tables retain all seven bands; panel d shows delta, theta, alpha and beta.

For each session/state/channel pair/band the raw value `C` is also transformed as `z=atanh(sqrt(C))` for the group-level inference. The six channels form 15 unique channel pairs.

### 5. Within-mouse pooling and significance testing

Recordings from the same mouse are first pooled with equal weight per state, channel pair and band; the raw `C` and the transformed `z` are each averaged arithmetically. The per-mouse `moving - still` difference in `z` is then computed and tested with a two-sided paired t-test across the four mice, equivalent to a two-sided one-sample t-test on the differences. The independent sample size for the animal-level statistics is 4. The result tables also report the mean difference, the paired effect size `dz`, the uncorrected p value and the direction-consistency fraction.

Benjamini–Hochberg correction is applied within each band across the 15 channel pairs. The background colour of panel d shows the **raw coherence difference** `moving - still`; a black asterisk marks uncorrected `p<0.05` and an orange asterisk marks within-band corrected `q<0.05`. Across the seven bands, 18 tests meet uncorrected `p<0.05`, of which 2 pass within-band BH-FDR; panel d displays the delta, theta, alpha and beta bands.

## Outputs and automatic checks

Results are written to `result/fig4/free_exploration/`:

- `derived/smoothed_tracks/`: per-frame raw, rolling-median, interpolated and SG coordinates in pixels and centimetres, plus speed and smoothing summaries.
- `derived/state_window_manifest.csv`: start and end time, state and purity of every qualifying EEG window.
- `derived/session_state_coherence.csv`, `mouse_state_coherence.csv`: session-level and mouse-level state coherence estimates.
- `derived/coh_group_statistics.csv`: group mean differences, paired tests and p and q values.
- `figures/`: panels a, b and c plus the four band matrices under `d_large_font/`, exported as PNG and PDF. Adding `--manuscript-only` to the runner exports the manuscript PNGs.
- `reports/run_report.txt`: sample counts, main statistical results and reproduction checks.

### Free-exploration beta seed panel

After the full workflow, the beta seed panel can be generated from the repository root:

```powershell
python code/fig4/free_exploration/plot_beta_seed_profile.py --config config.yaml
```

The plot reads `derived/mouse_state_coherence.csv` and `derived/coh_group_statistics.csv` directly and does not recompute coherence or the tests. The six seeds are ordered `M(L), S(L), V(L), M(R), S(R), V(R)`; points are the raw beta coherence of the four mice and horizontal lines show the median and interquartile range. Significance asterisks come from the mouse-level paired t-test: black for uncorrected `p < 0.05`, orange for within-band BH-FDR `q < 0.05` across the 15 channel pairs. Outputs are annotated and no-text PNG (600 dpi) and SVG versions plus `export_metadata.json`, which records input table hashes and output names, under `result/fig4/free_exploration/figures/seed_profile_panels/`. The no-text version keeps numeric ticks and removes legends, axis labels, channel names and significance asterisks.

The runner checks state windows, the example track and the group statistics against saved reference tables. The reference output contains 4,158 state windows and 31,677 frames for the mouse4 example; numerical tolerance for tracks and group statistics is `1e-8`. Check results are written to the run report.

## Main entry points

- `prepare_sleap_points.py`: export compact point tables from the SLEAP analysis CSVs.
- `smooth_tracks.py`: confidence filtering, rolling median, short-gap interpolation, SG smoothing, arena calibration and speed.
- `coherence_analysis.py`: still/moving purity windows, EEG alignment and pooled multitaper coherence.
- `group_statistics.py`: mouse-level pooling, paired t-tests and within-band BH-FDR.
- `plot_fig4.py`: draw panels a-d.
- `run_reproduction.py`: run the whole workflow in order, check the reference tables and write the report.

To redraw panel c from the smoothed tracks that have already been generated, run from the repository root:

```powershell
python code/fig4/free_exploration/plot_fig4.py --config config.yaml --panel c
```

Single panels are 600 dpi PNG and vector PDF; outputs are written to `result/fig4/free_exploration/figures/c_mouse4_speed_distribution.*`. The plotting step also writes the PDF integral over the displayed range, the CDF endpoint, the density and count of the highest bin and the broken-axis range to `derived/speed_density_summary.json`.
