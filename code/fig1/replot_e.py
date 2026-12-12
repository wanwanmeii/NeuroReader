"""Reproduce panel e using the archived source, data and sample-grid setting.

The explicit flags below are the ones that produce the submitted 0.176 uV value
(uniform sample grid, 5 s RMS windows, 16 Hz PSD smoothing). Switching to the
strict-timestamp route instead gives about 0.373 uV; `historical/` keeps that
evidence. Paths are passed repository-relative so the archived report records a
portable input name rather than a machine path.
"""
from pathlib import Path
import os
import subprocess
import sys

CODE = Path(__file__).resolve().parent
REPRO = CODE.parents[1]
subprocess.run([
    sys.executable, str(CODE / 'shorted_noise_test.py'),
    '--h5', 'data/fig1/inputs/shorted_noise/data.h5',
    '--fs', '1000', '--input-unit', 'uv', '--ignore-timestamps',
    '--rms-window-seconds', '5', '--psd-smooth-hz', '16',
    '--output-dir', 'result/fig1/replotted/panel_e',
    *sys.argv[1:],
], check=True, cwd=REPRO, env={**os.environ, 'MPLBACKEND': 'Agg'})
