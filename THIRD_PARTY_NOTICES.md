# Third-party notices

## Scope

This notice covers the licensing of the authors' source code and its software dependencies. The source-code licenses below do not specify terms for recordings, videos or trained model weights.

## Licensing layout

| Path | License |
| --- | --- |
| Authors' source code outside the live and replay GUI packages | MIT (see `LICENSE`) |
| Live GUI: `code/fig2/gui_live/` (excluding `seizure_runtime/`) | GPL-3.0-only (see `code/fig2/gui_live/LICENSE`) |
| Replay GUI: `code/fig2/gui_replay/` (excluding `seizure_runtime/`) | GPL-3.0-only (see `code/fig2/gui_replay/LICENSE`) |
| Independent inference: `code/fig2/gui_live/seizure_runtime/` and `code/fig2/gui_replay/seizure_runtime/` | MIT (see the `LICENSE` inside each) |

The full GPL-3.0 text is in `LICENSES/GPL-3.0.txt`.

## PyQt5 and the GUI

PyQt5 is installed separately and is required only for the live and replay GUI applications. Riverbank offers PyQt5 under GPLv3 or a commercial license. This project uses the GPLv3 option and releases the GUI source under GPL-3.0-only.

The analysis, training and figure-generation workflows can run without PyQt5. The `seizure_runtime/` subpackages provide model loading, preprocessing and inference and can be used independently under MIT.

## Dependencies

Third-party software is not vendored. The workflows import the packages listed below, which are installed separately and remain under their own licenses. Redistributing an environment that contains these packages requires including the license files that ship with them.

| Package | Version used | License |
| --- | --- | --- |
| NumPy | 2.4.4 | BSD-3-Clause (bundles components under 0BSD, MIT, Zlib, CC0-1.0) |
| SciPy | 1.17.1 | BSD-3-Clause |
| pandas | 2.2.3 | BSD-3-Clause |
| scikit-learn | 1.6.1 | BSD-3-Clause |
| joblib | 1.6.0 | BSD-3-Clause |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| contourpy | 1.4.0 | BSD-3-Clause |
| h5py | 3.16.0 | BSD-3-Clause |
| MNE | 1.13.2 | BSD-3-Clause |
| PyTorch | 2.15.0 | Apache-2.0 (bundles components under additional licenses) |
| specparam (FOOOF) | 2.0.0rc7 | Apache-2.0 |
| matplotlib | 3.10.8 | Matplotlib license (PSF-based) |
| cycler | 0.12.1 | BSD-3-Clause (matplotlib project) |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| fonttools | 4.68.0 | MIT |
| pyparsing | 3.3.3 | MIT |
| Pillow | 13.0.0 | MIT-CMU |
| PyWavelets | 1.8.0 | MIT |
| PyYAML | 6.0.4 | MIT |
| pyqtgraph | 0.14.0 | MIT |
| bleak | 3.1.0 | MIT |
| tqdm | >=4.66 | MPL-2.0 AND MIT |
| imageio | >=2.34 | BSD-2-Clause |
| qasync | 0.28.0 | BSD-2-Clause |
| PyQt5 | 5.15.11 | GPLv3 or Riverbank commercial license |

Machine-readable version and license metadata for the installed environment are recorded in `dependency_license_inventory.json`.
