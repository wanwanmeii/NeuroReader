import math
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QRectF
from PyQt5.QtWidgets import QWidget, QGridLayout

import config
from eeg_io import EEG_DISPLAY_NAMES


class SpectrumWidget(QWidget):
    """
    Top six subplots: EEG frequency-time heatmap (spectrogram)
    Bottom: RMS of the differential EMG (Ch1 - Ch8)

    Input must be the mapped data from mainwindow's _remap_to_plot_channels(processed):
        mapped shape = (9, N)
        mapped[0:6] -> V(L)/S(L)/M(L)/M(R)/S(R)/V(R)
        mapped[8]   -> EMG = Ch1 - Ch8
    """

    def __init__(self):
        super().__init__()
        pg.setConfigOptions(imageAxisOrder='row-major')
        self.bottom_right_widget = None

        self.fs = int(config.SAMPLE_RATE)
        self.eeg_channels = 6
        self.emg_index = 8
        self.channel_names = EEG_DISPLAY_NAMES.copy()

        self.display_seconds = float(config.WINDOW_SECONDS)
        self.max_freq = 30.0

        self.fft_window_sec = float(min(config.SPECTRUM_WINDOW_SEC, self.display_seconds))
        self.fft_window_samples = max(64, int(round(self.fft_window_sec * self.fs)))

        self.hop_sec = 0.25
        self.hop_samples = max(1, int(round(self.hop_sec * self.fs)))

        self.n_fft = 1 << int(math.ceil(math.log2(self.fft_window_samples)))
        self.freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.fs)
        self.freq_mask = self.freqs <= self.max_freq
        self.freqs_view = self.freqs[self.freq_mask]
        self.freq_bins = int(self.freq_mask.sum())

        # ---------- More stable macaron palette (RGBA 0-255) ----------
        self.macaron_cmap = pg.ColorMap(
            pos=np.linspace(0.0, 1.0, 6),
            color=np.array([
                [190, 214, 255, 255],  # pastel blue
                [173, 228, 213, 255],  # pastel mint
                [207, 234, 181, 255],  # pastel green
                [255, 238, 173, 255],  # pastel yellow
                [255, 205, 178, 255],  # pastel peach
                [255, 179, 186, 255],  # pastel pink
            ], dtype=np.ubyte)
        )

        # ---------- Sample-level ring buffer ----------
        self.buffer_samples = max(self.fft_window_samples, int(round(self.display_seconds * self.fs)))
        self.signal_buffer = np.zeros((self.eeg_channels + 1, self.buffer_samples), dtype=np.float32)
        self.signal_filled = 0
        self.pending_samples = 0

        # ---------- Spectral column history ----------
        self.max_cols = max(1, int(math.ceil(self.display_seconds / self.hop_sec)))
        self.spec_db = np.full((self.eeg_channels, self.freq_bins, self.max_cols), np.nan, dtype=np.float32)
        self.spec_filled_cols = 0

        # ---------- Differential EMG RMS ----------
        self.emg_rms = np.full(self.max_cols, np.nan, dtype=np.float32)
        self.emg_filled_cols = 0

        self._hann = np.hanning(self.fft_window_samples).astype(np.float32)
        self._hann_power = float(np.sum(self._hann ** 2) + 1e-12)

        # ---------- Color levels ----------
        # Start with a temporary range; auto-calibrate once the first columns arrive, then lock it
        self.default_db_levels = (-60.0, 20.0)
        self.db_levels = self.default_db_levels
        self._levels_locked = False
        self._bootstrap_cols = max(4, int(round(1.0 / self.hop_sec)))  # lock after about 1 second

        self._build_ui()
        self.reset()

    def _build_ui(self):
        self.grid_layout = QGridLayout(self)
        layout = self.grid_layout
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(8)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 0)
        for row in range(4):
            layout.setRowStretch(row, 1)

        self.spec_plots = []
        self.img_items = []

        for idx, name in enumerate(self.channel_names):
            plot = pg.PlotWidget()
            plot.setBackground('w')
            plot.setTitle(f"<span style='font-size:10pt; color:#666666;'>{name}</span>")
            plot.setLabel('left', 'Freq (Hz)', **{'color': '#555555', 'font-size': '9pt'})
            plot.setLabel('bottom', 'Time (s)', **{'color': '#555555', 'font-size': '9pt'})
            plot.setYRange(0, self.max_freq, padding=0)
            plot.setXRange(-self.display_seconds, 0, padding=0)
            plot.showGrid(x=True, y=True, alpha=0.12)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.setMouseEnabled(x=False, y=False)
            plot.getAxis('left').setPen(pg.mkPen('#888888'))
            plot.getAxis('bottom').setPen(pg.mkPen('#888888'))
            plot.getAxis('left').setTextPen(pg.mkPen('#666666'))
            plot.getAxis('bottom').setTextPen(pg.mkPen('#666666'))

            img = pg.ImageItem()
            img.setColorMap(self.macaron_cmap)
            plot.addItem(img)

            row, col = divmod(idx, 2)
            layout.addWidget(plot, row, col)
            self.spec_plots.append(plot)
            self.img_items.append(img)

        self.emg_plot = pg.PlotWidget()
        self.emg_plot.setBackground('w')
        self.emg_plot.setTitle("<span style='font-size:10pt; color:#666666;'>Differential EMG RMS</span>")
        self.emg_plot.setLabel('left', 'RMS', **{'color': '#555555', 'font-size': '9pt'})
        self.emg_plot.setLabel('bottom', 'Time (s)', **{'color': '#555555', 'font-size': '9pt'})
        self.emg_plot.setXRange(-self.display_seconds, 0, padding=0)
        self.emg_plot.showGrid(x=True, y=True, alpha=0.12)
        self.emg_plot.setMenuEnabled(False)
        self.emg_plot.hideButtons()
        self.emg_plot.setMouseEnabled(x=False, y=False)
        self.emg_plot.getAxis('left').setPen(pg.mkPen('#888888'))
        self.emg_plot.getAxis('bottom').setPen(pg.mkPen('#888888'))
        self.emg_plot.getAxis('left').setTextPen(pg.mkPen('#666666'))
        self.emg_plot.getAxis('bottom').setTextPen(pg.mkPen('#666666'))
        self.emg_curve = self.emg_plot.plot(pen=pg.mkPen('#8E7CC3', width=2))
        layout.addWidget(self.emg_plot, 3, 0, 1, 1)

        # ---------- Draw a stable color bar ourselves ----------
        self.cbar_plot = pg.PlotWidget()
        self.cbar_plot.setBackground('w')
        self.cbar_plot.setFixedWidth(78)
        self.cbar_plot.setMenuEnabled(False)
        self.cbar_plot.hideButtons()
        self.cbar_plot.setMouseEnabled(x=False, y=False)
        self.cbar_plot.hideAxis('bottom')
        self.cbar_plot.setLabel('left', 'Power (dB)', **{'color': '#555555', 'font-size': '9pt'})
        self.cbar_plot.getAxis('left').setPen(pg.mkPen('#888888'))
        self.cbar_plot.getAxis('left').setTextPen(pg.mkPen('#666666'))
        self.cbar_plot.showGrid(x=False, y=False)

        self.cbar_img = pg.ImageItem()
        self.cbar_img.setColorMap(self.macaron_cmap)
        self.cbar_plot.addItem(self.cbar_img)

        layout.addWidget(self.cbar_plot, 0, 2, 3, 1)
        self._update_colorbar_image()

    def set_bottom_right_widget(self, widget):
        if self.bottom_right_widget is not None:
            self.grid_layout.removeWidget(self.bottom_right_widget)
            self.bottom_right_widget.setParent(None)
        self.bottom_right_widget = widget
        if widget is not None:
            self.grid_layout.addWidget(widget, 3, 1, 1, 1)

    def _update_colorbar_image(self):
        grad = np.linspace(self.db_levels[0], self.db_levels[1], 256, dtype=np.float32).reshape(256, 1)
        self.cbar_img.setImage(grad, autoLevels=False, levels=self.db_levels)
        self.cbar_img.setRect(QRectF(0.0, self.db_levels[0], 1.0, self.db_levels[1] - self.db_levels[0]))

        self.cbar_plot.setXRange(0.0, 1.0, padding=0)
        self.cbar_plot.setYRange(self.db_levels[0], self.db_levels[1], padding=0)

        ticks = np.linspace(self.db_levels[0], self.db_levels[1], 6)
        self.cbar_plot.getAxis('left').setTicks([
            [(float(v), f"{v:.0f}") for v in ticks]
        ])

    def reset(self):
        self.signal_buffer.fill(0.0)
        self.signal_filled = 0
        self.pending_samples = 0

        self.spec_db.fill(np.nan)
        self.spec_filled_cols = 0

        self.emg_rms.fill(np.nan)
        self.emg_filled_cols = 0

        self.db_levels = self.default_db_levels
        self._levels_locked = False
        self._update_colorbar_image()

        empty_img = np.zeros((self.freq_bins, 1), dtype=np.float32)
        for plot, img in zip(self.spec_plots, self.img_items):
            img.setImage(empty_img, autoLevels=False, levels=self.db_levels)
            img.setRect(QRectF(-1.0, 0.0, 1.0, self.max_freq))
            plot.setXRange(-self.display_seconds, 0.0, padding=0)

        self.emg_curve.setData([], [])
        self.emg_plot.setXRange(-self.display_seconds, 0.0, padding=0)

    def update_data(self, mapped):
        self.push_chunk(mapped)

    def push_chunk(self, mapped):
        if mapped is None:
            return

        x = np.asarray(mapped, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] < 9 or x.shape[1] == 0:
            return

        block = np.vstack([x[:self.eeg_channels], x[self.emg_index:self.emg_index + 1]])
        n = block.shape[1]

        if n >= self.buffer_samples:
            self.signal_buffer[:] = block[:, -self.buffer_samples:]
            self.signal_filled = self.buffer_samples
        else:
            self.signal_buffer[:, :-n] = self.signal_buffer[:, n:]
            self.signal_buffer[:, -n:] = block
            self.signal_filled = min(self.buffer_samples, self.signal_filled + n)

        self.pending_samples += n

        updated = False
        while self.pending_samples >= self.hop_samples and self.signal_filled >= self.fft_window_samples:
            self.pending_samples -= self.hop_samples
            self._append_one_column()
            updated = True

        if updated:
            self._refresh_plots()

    def _append_one_column(self):
        latest = self.signal_buffer[:, -self.fft_window_samples:]

        for ch in range(self.eeg_channels):
            col = self._compute_stft_column(latest[ch])
            if self.spec_filled_cols < self.max_cols:
                self.spec_db[ch, :, self.spec_filled_cols] = col
            else:
                self.spec_db[ch, :, :-1] = self.spec_db[ch, :, 1:]
                self.spec_db[ch, :, -1] = col

        if self.spec_filled_cols < self.max_cols:
            self.spec_filled_cols += 1

        emg_seg = self.signal_buffer[-1, -self.hop_samples:]
        emg_seg = emg_seg - np.mean(emg_seg, dtype=np.float64)
        emg_rms_val = float(np.sqrt(np.mean(np.square(emg_seg), dtype=np.float64) + 1e-12))
        if self.emg_filled_cols < self.max_cols:
            self.emg_rms[self.emg_filled_cols] = emg_rms_val
            self.emg_filled_cols += 1
        else:
            self.emg_rms[:-1] = self.emg_rms[1:]
            self.emg_rms[-1] = emg_rms_val

    def _compute_stft_column(self, x):
        """
        Logic:
        1. Take the most recent fft_window_samples points
        2. Remove the mean
        3. Apply a Hann window
        4. Run rFFT
        5. Take the power
        6. Keep only 0-30 Hz
        7. Convert to dB
        """
        x = np.asarray(x, dtype=np.float32)
        x = x - np.mean(x, dtype=np.float64)
        xw = x * self._hann

        fft_vals = np.fft.rfft(xw, n=self.n_fft)
        power = (np.abs(fft_vals) ** 2) / self._hann_power
        power = power[self.freq_mask]

        db = 10.0 * np.log10(power + 1e-12)
        return db.astype(np.float32)

    def _lock_levels_once(self):
        if self._levels_locked:
            return
        if self.spec_filled_cols < self._bootstrap_cols:
            return

        finite = self.spec_db[:, :, :self.spec_filled_cols]
        finite = finite[np.isfinite(finite)]

        if finite.size < 64:
            return

        lo = float(np.percentile(finite, 10))
        hi = float(np.percentile(finite, 99))

        if hi <= lo:
            hi = lo + 10.0

        # Leave a little headroom so the scale does not saturate
        lo -= 2.0
        hi += 2.0

        self.db_levels = (lo, hi)
        self._levels_locked = True
        self._update_colorbar_image()

    def _refresh_plots(self):
        self._lock_levels_once()

        cols = max(1, self.spec_filled_cols)
        shown_seconds = min(self.display_seconds, cols * self.hop_sec)
        x0 = -shown_seconds

        for ch, (plot, img) in enumerate(zip(self.spec_plots, self.img_items)):
            if self.spec_filled_cols == 0:
                arr = np.zeros((self.freq_bins, 1), dtype=np.float32)
            else:
                arr = self.spec_db[ch, :, :self.spec_filled_cols]

            img.setImage(arr, autoLevels=False, levels=self.db_levels)
            img.setRect(QRectF(x0, 0.0, shown_seconds, self.max_freq))
            plot.setXRange(x0, 0.0, padding=0)

        if self.emg_filled_cols > 0:
            y = self.emg_rms[:self.emg_filled_cols]
            x = np.linspace(
                -self.emg_filled_cols * self.hop_sec,
                0.0,
                self.emg_filled_cols,
                endpoint=False,
                dtype=np.float32
            )
            self.emg_curve.setData(x, y)
            self.emg_plot.setXRange(max(-self.display_seconds, x[0]), 0.0, padding=0)
        else:
            self.emg_curve.setData([], [])
            self.emg_plot.setXRange(-self.display_seconds, 0.0, padding=0)
