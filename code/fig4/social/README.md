# Social-contact analysis and Fig. 4 panels

This module aligns two-animal SLEAP pose estimates with EEG recordings, computes contact behaviour, bandwise coherence and animal-level statistics, and exports the social-contact panels.

## Running

Run the commands from the repository root. Environment setup is in the root reproduction guide; module dependencies are in `code/fig4/social/requirements.txt`.

```powershell
python code/fig4/social/run_all.py --manuscript-only
```

The workflow first verifies the EEG and pose files listed in `config/sessions.csv`, then computes behaviour labels, window-level EEG features and animal-level statistics, and finally exports annotated manuscript PNG panels. Results go to `result/fig4/social/`, with individual panels in `individual_panels/`.

After a full run, the panels can be redrawn from the generated tables alone:

```powershell
python code/fig4/social/paper_panels.py --formats png --text-only
```

By default `paper_panels.py` exports annotated and no-text versions as PNG, SVG, PDF and RGB TIFF. Quantitative raster panels are 600 dpi; TIFF files are uncompressed. The `_no_text` versions keep numeric ticks and remove titles, axis labels, electrode labels, legend text and asterisks. Example photographs keep their original pixel dimensions.

## Panels and files

| File prefix | Content |
| --- | --- |
| `Fig4_e_social_recording_photo` | Example photograph of a two-mouse recording |
| `Fig4_f_contact_bout_duration_density` | Duration density of continuous contact bouts |
| `Fig4_g_social_tracks_and_contact` | Body-centre tracks and contact locations for the mouse6 example recording |
| `Fig4_g_shared_legend` | Legend for Mouse A, Mouse B and Contact |
| `Fig4_h_high_gamma_social_coherence_matrix` | High-gamma contact-minus-non-contact difference matrix |
| `Fig4_h_shared_colorbar` | Standalone colour bar for the difference matrix |
| `Fig4_i_seed_v1/s1/m1/m2/s2/v2_coherence` | Six individual high-gamma seed panels |
| `Fig4_i_shared_legend` | Legend for states and significance markers |

The free-exploration beta seed panel is produced by `code/fig4/free_exploration/plot_beta_seed_profile.py`.

## Plotting conventions

- Electrodes are displayed in the order `V(L), S(L), M(L), M(R), S(R), V(R)`. Internal channel names are `V1, S1, M1, M2, S2, V2` and are mapped by name.
- Matrices use a light coolwarm colormap with a symmetric colour scale covering every finite difference.
- A black asterisk marks uncorrected `P < 0.05`; an orange asterisk marks Benjamini–Hochberg `q < 0.05`. Matrix asterisks are 17 pt and seed asterisks 10 pt; axis labels are 10 pt and numeric and electrode labels 8 pt.
- Quantitative panels carry their own legend or colour bar.
- Contact-duration density is normalised over all valid contact bouts; bouts outside the displayed range remain in the denominator.
- Tracks use SLEAP body-centre coordinates. Each contact marker is the midpoint between the two animals' body centres at the centre of the contact window.
- Scale bars are derived from the arena dimensions and the displayed coordinate range and indicate 10 cm.

## Analysis and sample

`config/sessions.csv` maps each EEG recording to its SLEAP pose file and gives the track indices, arena calibration and time offset. `config/parameters.json` holds the contact and windowing parameters. The main workflow uses the `contact_anypoint` 2 cm threshold, 0.5 s EEG windows, a 0.25 s step and 90% label purity.

For each window the short-window bandwise coherence index is computed after mean detrending with a single Hann taper and one FFT, summing cross-spectra and auto-spectra within each band. Window features are averaged within same-label events and then across same-state events of the same animal, with equal weight per event. The animal-level contact-minus-non-contact difference is tested with a two-sided one-sample t-test, which is equivalent to a paired t-test. Benjamini–Hochberg correction is applied separately within each band across the 15 unique channel pairs.

All inputs are 11 recordings from six animals. The animal-level paired comparison includes mouse6, 7, 8, 13 and 14: five animals and ten recordings. The mouse5 recording has no qualifying contact state. The paired sample contains 146 contact windows and 6,643 non-contact windows, and 53 contact events and 105 non-contact events.

In the high-gamma band, 3 of the 15 channel pairs meet uncorrected `P < 0.05` and 0 remain significant after Benjamini–Hochberg correction. The matrix displays every connection symmetrically. The seed panels show the available animals per state, six for non-contact and five for contact; the inferential test uses the five animals with both conditions.

## Output checks

The runner checks behaviour-label counts, the number of animal-level tests and the high-gamma reference statistics. `export_audit.json` records the input tables, configuration, photograph path and plotting parameters; `panel_sha256.csv` records hashes of the exported files. Panel verification checks that the seed values and the difference matrix agree for all 15 connections, and inspects TIFF properties and pixel agreement with the PNG versions for each exported format.

```powershell
python code/fig4/social/verify_paper_panels.py
python -m unittest discover -s code/fig4/social -p test_paper_panels.py
```
