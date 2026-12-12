# Figure 5 visual-stimulation analysis

The workflow generates cortical waveform and spectral panels from `data/fig5/inputs/ssvep/001-20260520_182913_5_full_sparkle_1min_5Hz/data.h5`.

| Panels | Entry point | Analysis |
| --- | --- | --- |
| b | `redraw_001_time_stack.py` | 80 non-overlapping, five-cycle waveform windows |
| c–e | `redraw_001_specparam.py` | Welch spectrum, spectral parameterization and harmonic SNR |

## Run

Use Python 3.12 and the environment setup in the root reproduction guide. Module requirements are in `code/fig5/requirements.txt`.

```powershell
python code/fig5/redraw_001_time_stack.py --png-only --mark-extrema --extrema-guides
python code/fig5/redraw_001_specparam.py --png-only
```

Run from the repository root. Outputs go to `result/fig5/from_recording/`. Both entries accept `--output-dir PATH`. Running without `--png-only` also exports TIFF and SVG. PNG and TIFF are 600 dpi; SVG retains editable text. The export uses Arial, 13 pt axis labels and 12 pt ticks/legends. Final font size depends on the physical size used in figure layout.

## Spectral analysis

`redraw_001_specparam.py` processes the full Ch7 recording:

1. Apply a 50 Hz notch and fourth-order, zero-phase 0.5–40 Hz band-pass filter.
2. Linearly interpolate samples with filtered amplitude magnitude at least 700 recording units.
3. Estimate Welch PSD with 8 s Hann segments at the native 1,000 Hz rate, 50% overlap and constant detrending.
4. Fit the spectrum over 1–40 Hz using specparam.
5. Calculate aperiodic-adjusted log power and periodic excess ratio.
6. Detect harmonic peaks and generate panels c–e.

The spectral quantities are:

```text
periodic_log10 = log10(PSD) - aperiodic_fit_log10
E = max(10**periodic_log10 - 1, 0)
SNR = 10 * log10(E_peak / E_noise)
```

`E_peak` is the maximum excess within ±0.05 Hz of each harmonic. `E_noise` is the median excess within ±0.25 Hz, excluding the peak window. Panel d shows **Aperiodic-adjusted log power**. Panel e combines SNR in dB with the dimensionless **Periodic excess ratio**.

Harmonics 1–6 are displayed. The seventh harmonic has `snr_defined=false`; the CSV stores a zero-dB placeholder for this undefined estimate.

Reference fit values are aperiodic offset 1.9806421766, exponent 1.0987088096, R² 0.9316382155 and mean absolute fitting error 0.1000034618. The corresponding RMSE is approximately 0.1283. The script checks the fit to three decimals and compares harmonic SNR with `data/fig5/reference/001_Ch7_periodic_snr.csv` at absolute tolerance 1e-10.

## Waveform windows and annotations

The nominal stimulation frequency is 5 Hz. Waveform segmentation and harmonic evaluation use a 5.25 Hz analysis reference.

`redraw_001_time_stack.py` selects the longest clean Ch7 interval, trims boundary artifacts and decimates to 500 Hz. It divides the accepted sequence into 80 non-overlapping windows of five reference cycles, each containing 476 samples. The analysis interval is approximately 2.004–78.822 s.

With `--mark-extrema`, orange triangles mark local maxima and red circles mark troughs bracketed by detected maxima. Detection uses `find_peaks`, minimum separation 0.13 s and prominence 2 recording units. `--extrema-guides` adds blue guides at the detected extrema of the mean waveform. The H5 contains no stimulus-trigger timestamps.

Annotated outputs use `_extrema_marked` or `_extrema_guides` suffixes and include a marker-coordinate CSV. The 80 windows, mean waveform, spectrum and harmonic tables are also exported for numerical inspection and supplementary drawing.

## Supporting modules

| File | Purpose |
| --- | --- |
| `data_io.py` | Recording discovery, H5 loading and sampling-rate estimation |
| `plot_filtered_vep.py` | Filtering, artifact handling and waveform-window extraction |
| `plot_specparam_periodic_psd.py` | Spectral fitting and periodic-spectrum helpers |
| `batch_ch7_split_subplots.py` | Shared channel-processing helpers |

The two entry points above specify the Figure 5 waveform and SNR conventions.
