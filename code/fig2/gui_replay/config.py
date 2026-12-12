# config.py
import os

# BLE / device
DEVICE_NAME = "ESP32_EEG_8Ch"
SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
IMU_UUID = "6E400004-B5A3-F393-E0A9-E50E24DCCA9E"

# =========================
# Sampling / GUI display
# =========================
SAMPLE_RATE = 1000

# Real-time waveform window length (GUI)
WINDOW_SECONDS = 10
POINTS_TO_SHOW = SAMPLE_RATE * WINDOW_SECONDS   # 10000

# Number of points actually handed to pyqtgraph
DISPLAY_POINTS = 2000

# Length of display_queue; front-end buffer only, does not affect recording
DISPLAY_QUEUE_MAXLEN = 4000

# GUI refresh period
GUI_REFRESH_MS = 33

# Clip values for display so filter transients do not blow up the ViewBox
PLOT_VALUE_CLIP_UV = 20000.0

# Do a robust autoscale every N refreshes
PLOT_AUTORANGE_EVERY = 10
PLOT_MIN_SPAN_EEG_UV = 100.0
PLOT_MIN_SPAN_EMG_UV = 300.0

# Spectrum uses only the last few seconds
SPECTRUM_INPUT_SECONDS = 4

# =========================
# IMU
# =========================
IMU_SAMPLE_RATE = 100
IMU_WINDOW_SECONDS = 5
IMU_POINTS_TO_SHOW = IMU_SAMPLE_RATE * IMU_WINDOW_SECONDS
IMU_DT = 1.0 / IMU_SAMPLE_RATE
GYRO_SCALE_DPS = 2000 / 32768  # 0.06103515625 dps per LSB (2000dps range)
ACC_SCALE_G = 4 / 32768       # 0.0001220703125 g per LSB (4g range)

# =========================
# ADC scale
# =========================
VREF = 4.5
GAIN = 24.0
SCALE_FACTOR = (VREF / (2 ** 23) / GAIN) * 1e6  # microvolts per LSB

# =========================
# Paths & model
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
TRT_MODEL_PATH = os.path.join(BASE_DIR, "models", "ssann_model.pth")

# =========================
# Seizure runtime
# =========================
SEIZURE_RUNTIME_ENABLED = True
SEIZURE_RUNTIME_CONFIG_YAML = os.path.join(BASE_DIR, "seizure_model", "runtime_profiles.yml")
SEIZURE_RUNTIME_MODEL_PROFILE = "seizure_detector_SOTA"
SEIZURE_RUNTIME_MODEL_MODE = SEIZURE_RUNTIME_MODEL_PROFILE
SEIZURE_RUNTIME_OUTPUT_DIR = os.path.join(BASE_DIR, "seizure_predictions")

# =========================
# UI
# =========================
LIGHT_STYLESHEET = """
QMainWindow { background-color: #F8F4FF; color: #4A148C; }
QWidget { background-color: #F8F4FF; color: #4A148C; font-family: "Segoe UI", sans-serif; }
QGroupBox { 
    border: 2px solid #BA68C8; border-radius: 8px; margin-top: 10px; font-weight: bold; color: #6A1B9A; 
    background-color: #F3E5F5;
}
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; color: #6A1B9A; }
QPushButton { background-color: #E1BEE7; border: 1px solid #BA68C8; border-radius: 6px; padding: 6px; color: #4A148C; }
QPushButton:hover { background-color: #CE93D8; border-color: #9C27B0; }
QPushButton:pressed { background-color: #BA68C8; color: #FFFFFF; }
QLabel { color: #6A1B9A; }
QCheckBox { color: #4A148C; spacing: 5px; }
QCheckBox::indicator { width: 15px; height: 15px; border: 2px solid #BA68C8; border-radius: 4px; background: #F8F4FF; }
QCheckBox::indicator:checked { background-color: #8E24AA; border-color: #6A1B9A; }
QCheckBox:hover { color: #9C27B0; }
QComboBox { background-color: #E1BEE7; border: 1px solid #BA68C8; border-radius: 4px; padding: 4px; color: #4A148C; }
QComboBox:hover { background-color: #CE93D8; border-color: #9C27B0; }
QComboBox::drop-down { border: none; }
QComboBox::down-arrow { image: none; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 4px solid #4A148C; margin-right: 5px; }
"""

# ================= Spectrum config =================
SPECTRUM_WINDOW_SEC = 2.0
SPECTRUM_OVERLAP = 0.5
SPECTRUM_MAX_FREQ = 40.0

EEG_CHANNELS = 6
EMG_CHANNEL = 8
TOTAL_CHANNELS = 7

SPECTROGRAM_HISTORY = 200
