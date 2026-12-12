# Figure 2 panel exports

These scripts export model-comparison panels, diagrams and a saved GUI screenshot for figure layout.

## Run

From the repository root:

```powershell
python code/fig2/figures/remake_fig2/export_individual_panels.py
python code/fig2/figures/remake_fig2/export_fig2_model_comparison_combined.py
```

Inputs are in `data/fig2/fig2_plot_inputs/`: `main_model_metrics_per_seed.csv`, `seven_model_latency.csv` and `deployed_latency.csv`. Diagrams and the saved replay screenshot `gui_recap_20261002.png` are in its `assets/` subdirectory.

Outputs go to `result/fig2/figures/remake_individual_panels/`. The combined exporter accepts `--png-only` to generate the labeled PNG. Its default also exports SVG and text-free variants. Text-free variants retain numeric ticks and remove titles, axis labels, category names and legends.

## Plot definitions

The charts use the main-analysis results for seven models and ten training seeds. The bubble plot shows model-forward latency on the horizontal axis and OVLP event F1 on the vertical axis. Bubble size encodes parameter count through the plotting function's square-root scaling. Horizontal error bars show the reported latency variability. Bar charts show window F1, OVLP event F1 and TAES event F1.

Quantitative PNG exports are 600 dpi; SVG retains editable text. Diagrams and screenshots preserve their source pixel dimensions. The GUI image is a saved replay screenshot. Live acquisition and replay are implemented in `code/fig2/gui_live/` and `code/fig2/gui_replay/`.
