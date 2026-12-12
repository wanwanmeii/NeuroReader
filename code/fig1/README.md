# Fig. 1 signal inputs and plotting

Fig. 1f–h uses the 16 registered signal exports under
[`data/fig1/analysis_segments/signals/`](../../data/fig1/analysis_segments/signals/).
The [source index](../../data/fig1/analysis_segments/source_index.csv) records
the filenames, SHA-256 hashes and recording IDs. The export
`wireless__0511_4_before_2.npz` maps to recording `0511_6_before_2`.
These NPZs carry the signal samples after acquisition-loader timing cleanup and
channel selection. Acquisition quality fields are read from the recording metadata
under `data/fig1/reference/`.

Run from the repository root using the release Python environment.

```powershell
python code/fig1/analyze_segments.py --validate-inputs-only
python code/fig1/analyze_segments.py
python code/fig1/replot_fgh.py --png-only
```

The first command checks the registered filenames, hashes, signal shapes and
sample rates. The second computes recording-level metrics and PSD tables in
`result/fig1/from_segments/`. The third recomputes these tables and draws the
panels under `result/fig1/replotted/`.

`compare_wireless_vs_edf_all_records.py` uses the registered NPZ cohort by default.
Its `--raw-only` mode requires the complete original H5/EDF cohort.
