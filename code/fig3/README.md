# Figure 3 seizure analysis

This workflow computes seizure-associated cortical power, sharp-transient rates, connectivity and spectral embeddings. It also exports the manuscript panels from saved drawing tables.

Run commands from the repository root. Use the root reproduction guide for environment setup.

## Compute from EEG

```powershell
python code/fig3/full_chain/run_from_npz.py --tables-only
```

Inputs are six-channel, 500 Hz preprocessed NPZs. Ten files are shared with `data/fig2/inputs/eeg/`; three mouse12 inputs are in `data/fig3/npz_overrides/mouse12/`. Recordings and intervals are listed in `data/fig3/labels/seizure_labels_fig3.csv`.

The workflow computes PLV/wPLI, Welch band power, sharp-transient rates and spectral/connectivity embeddings, then assembles the drawing tables. Results go to `result/fig3/from_npz/`. Running without `--tables-only` also generates the analysis-stage figures.

## Export manuscript panels

```powershell
python code/fig3/figure3/export_word_panels.py --manuscript-only
```

This entry reads the saved drawing inputs in `data/fig3/figure_ready/` and figure assets in `data/fig3/`. Labeled panels go to `result/fig3/word_panels/with_text/`. The displayed embedding uses the saved coordinates.

Additional exporters are `figure3/plot_fig3.py` and `figure3/export_cd_reference_tiff.py`. Their outputs go to `result/fig3/from_tables/` and `result/fig3/special_exports/`.

## Data and aggregation

The four animals are mouse6, mouse4, mouse5 and mouse12. Display IDs `6_0511` and `4_0512` correspond to mouse6 and mouse4. The May 11 recordings use the mouse6 identity throughout the analysis.

The label table gives repository-relative NPZ paths. PLV and wPLI summarize symmetric cortical coupling. Window estimates are aggregated at the event or segment level and then at the animal level. Network panels display descriptive seizure-minus-baseline changes, with edges selected by effect magnitude.

`a_schematic_original.png`, `electrode_layout_clean.png` and `d_v2_C_alpha0.3.png` are drawing assets. The quantitative tables provide both the direct-redraw inputs and the numerical references used by the full analysis.
