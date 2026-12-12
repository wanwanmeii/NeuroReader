"""Export only the four final manuscript ECG panels and their drawing CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import make_ecg_panels_separate as panels
ROOT=Path(__file__).resolve().parents[2]
panels.DATA=ROOT/'data/fig6/inputs/ecg/20260730_173214_TEST/data.h5'
panels.OUT=ROOT/'result/fig6/release_panels'
panels.OUT.mkdir(parents=True,exist_ok=True)
panels.main(manuscript_annotations=True)
