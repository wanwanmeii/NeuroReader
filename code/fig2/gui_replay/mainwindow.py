# ui_widgets.py
import threading
import pyqtgraph as pg
# from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QGridLayout, QGroupBox
# from PyQt5.QtCore import Qt
import numpy as np
from config import *
import sys
import os
import asyncio
import time
from datetime import datetime
from collections import deque
from pathlib import Path
import queue
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QLabel, QGroupBox, QCheckBox, QGridLayout, QFrame,
                             QSplitter, QComboBox, QInputDialog, QTextEdit, QProgressBar,
                             QFileDialog, QMessageBox)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from qasync import QEventLoop

from config import (
    LIGHT_STYLESHEET,
    SAMPLE_RATE, WINDOW_SECONDS, POINTS_TO_SHOW, DISPLAY_POINTS,
    DISPLAY_QUEUE_MAXLEN, GUI_REFRESH_MS,
    SPECTRUM_INPUT_SECONDS,
    IMU_SAMPLE_RATE, IMU_POINTS_TO_SHOW, IMU_DT,
    GYRO_SCALE_DPS, ACC_SCALE_G,
    RECORDINGS_DIR, TRT_MODEL_PATH,
    PLOT_VALUE_CLIP_UV, PLOT_AUTORANGE_EVERY,
    PLOT_MIN_SPAN_EEG_UV, PLOT_MIN_SPAN_EMG_UV,
    SEIZURE_RUNTIME_ENABLED, SEIZURE_RUNTIME_OUTPUT_DIR,
    SEIZURE_RUNTIME_CONFIG_YAML, SEIZURE_RUNTIME_MODEL_PROFILE
)
from ble_backend import BLEWorker
from dsp_core import SignalProcessor

from datarecorder import DataRecorder
from imu import tracker, SimpleOrientationView

from spectrum import SpectrumWidget
from eeg_io import PLOT_CHANNEL_NAMES, remap_processed_to_plot_channels

try:
    from seizure_runtime.runtime import SeizureInferenceWorker
    from seizure_runtime.config import available_model_profiles, runtime_config_from_profile, register_user_model_from_checkpoint
except Exception as exc:
    SeizureInferenceWorker = None
    available_model_profiles = None
    runtime_config_from_profile = None
    register_user_model_from_checkpoint = None
    print(f"[SeizureRuntime] import disabled: {exc}")


os.environ['QT_QPA_PLATFORM'] = 'windows'  # Set before importing PyQt5
ADD_SEIZURE_MODEL_SENTINEL = "__add_new_seizure_model__"

# ================= Main window (kept as-is) =================
class MainWindow(QMainWindow):
    seizure_result_signal = pyqtSignal(object)
    


    def __init__(self):
        super().__init__()
        self.setWindowTitle("neuroReader")
        self.resize(1400, 900)
        self.setStyleSheet(LIGHT_STYLESHEET)
        self.data_queue = deque(maxlen=DISPLAY_QUEUE_MAXLEN)
        self.record_queue = queue.Queue(maxsize=1000)
        self.seizure_queue = queue.Queue(maxsize=2000) if SEIZURE_RUNTIME_ENABLED else None
        self.seizure_worker = None
        self.seizure_result_signal.connect(self._update_seizure_widgets)
        self.seizure_prob_history = deque(maxlen=120)
        self.seizure_event_lines = deque(maxlen=20)
        self._last_seizure_decision = "negative"
        self.current_seizure_model_profile = SEIZURE_RUNTIME_MODEL_PROFILE

# 9 traces: 8 channels + 1 EMG
        self.plot_buffers = np.zeros((9, POINTS_TO_SHOW), dtype=np.float32)

# 10-second display time axis
        self.time_axis = np.linspace(-WINDOW_SECONDS, 0, POINTS_TO_SHOW, endpoint=False, dtype=np.float32)

# Only the downsampled points are actually plotted
        self.display_stride = max(1, int(np.ceil(POINTS_TO_SHOW / DISPLAY_POINTS)))
        self.display_time_axis = self.time_axis[::self.display_stride]

        self.plot_update_counter = 0
        self.processor = SignalProcessor(SAMPLE_RATE, channels=8)
        self.channels_visible = [True] * 9
        self.notch_enabled = False
        self.bp_enabled = False
        
        # Recording timestamp display
        self.recording_start_timestamp = None
        # Recording elapsed-time timer
        self.recording_timer = QTimer()
        self.recording_timer.timeout.connect(self.update_recording_timer)
        self.recording_elapsed_ms = 0
        
        self.ch_names = PLOT_CHANNEL_NAMES.copy()
        self.orientation_tracker = tracker
        self.orientation_visualizer = SimpleOrientationView()
        self.imu_display_enabled = True
        self.imu_plot_buffers = np.zeros((3, IMU_POINTS_TO_SHOW))
        self.imu_time_axis = np.linspace(-IMU_WINDOW_SECONDS, 0, IMU_POINTS_TO_SHOW)
        self.last_raw_orientation = None
        self.last_orientation = (0.0, 0.0, 0.0)
        self.imu_plot_widget = None
        self.orientation_container = None
        self.imu_curves = []
        self.remote_imu_enabled = True
        self.chk_imu_remote = None
        
        # Initialize the recorder (uses the new writer-thread path automatically)
        self.recorder = DataRecorder(SAMPLE_RATE, IMU_SAMPLE_RATE, base_dir=RECORDINGS_DIR)
        
        self.btn_record = None
        self.lbl_record_path = None
        self.btn_acq = None
        self.acquisition_running = False
        self.btn_connect = None
        self.no_channel_label = None
        self.spectrum_widget = SpectrumWidget()
        self.sleep_rt_window = None

        self.mode_commands = [b'1', b'2', b'3']   # Normal, Square, Short
        self._cmd_lock = asyncio.Lock()
        self._syncing_remote = False

        self.setup_ui()
        self._record_thread_running = True
        self._record_thread = threading.Thread(target=self._record_loop, daemon=True)
        self._record_thread.start()

        self.ble_worker = BLEWorker(
            display_queue=self.data_queue,
            record_queue=self.record_queue,
            seizure_queue=self.seizure_queue,
            status_cb=self.update_status,
            stats_cb=self.update_stats,
            imu_cb=self.update_imu,
            acq_state_cb=self._handle_acq_state,
            recording_timestamp_cb=self._handle_recording_timestamp,
            ready_cb=self.on_ble_ready
            
        )
        self.ble_task = None
        if hasattr(self, "lbl_seizure_status"):
            self.lbl_seizure_status.setText("Ready. Press Start for 30 s detector warmup.")
        
        # EEG update timer (30 Hz)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(GUI_REFRESH_MS)
        
        # IMU display update timer (30 Hz) - IMU data is downsampled to 30 Hz for display
        self.imu_timer = QTimer()
        self.imu_timer.timeout.connect(self.update_orientation_view)
        self.imu_timer.start(33)  # about 30 Hz
        
        # Live GUI auto-starts BLE. Replay GUI must not scan BLE devices before
        # the user can see the window, otherwise collaborator replay sessions can
        # look like the GUI failed to open while it is actually searching BLE.
        if os.environ.get("GUI_REPLAY_MODE") == "1":
            self.update_status("Replay mode: BLE auto-connect disabled", "yellow")
            self._set_connect_button("Replay Mode", False)
        else:
            self.start_ble_task()

    def _record_loop(self):
        while self._record_thread_running:
            try:
                item = self.record_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                break

            if isinstance(item, tuple) and len(item) == 3:
                chunk, times, packet_id = item
            elif isinstance(item, tuple) and len(item) == 2:
                chunk, times = item
                packet_id = None  # backwards compatible with the old format
            else:
                chunk = item
                times = None
                packet_id = None

            if self.recorder.active:
                self.recorder.record_eeg(chunk, times, packet_id)

 

    


    # --- Logic ---
    def is_ble_connected(self):
        worker = getattr(self, "ble_worker", None)
        return bool(worker and worker.client and worker.client.is_connected)

    def _set_connect_button(self, text=None, enabled=None):
        if not self.btn_connect:
            return
        if text is not None:
            self.btn_connect.setText(text)
        if enabled is not None:
            self.btn_connect.setEnabled(enabled)

    # Toggle the IMU visualization (the firmware always streams; the GUI only controls display)
    def toggle_imu(self, checked):
        self.imu_display_enabled = checked
        if self.orientation_container is not None:
            self.orientation_container.setVisible(checked)
        if checked:
            yaw, roll, pitch = self.last_orientation
            self.lbl_orientation.setText(f"Yaw {yaw:5.1f} deg | Roll {roll:5.1f} deg | Pitch {pitch:5.1f} deg")
        else:
            self.lbl_orientation.setText("IMU Display Off")

    def toggle_acquisition(self, checked):
        if checked:
            if not self.is_ble_connected():
                self.update_status("Please connect device first", "red")
                self.btn_acq.setChecked(False)
                return

            if self.acquisition_running:
                self.btn_acq.setChecked(True)
                return

            asyncio.ensure_future(self.start_acquisition_sequence())
        else:
            if not self.acquisition_running:
                self.btn_acq.setText("Start Acquisition")
                return

            asyncio.ensure_future(self.stop_acquisition_sequence())

    async def start_acquisition_sequence(self):
        self.btn_acq.setEnabled(False)
        try:
            self.update_status("Starting acquisition...", "yellow")

            # 1) Sync the mode first
            await self.send_command_ordered(self.current_mode_cmd(), pause=0.03)

            # 2) Then sync the IMU state
            await self.send_command_ordered(self.current_imu_cmd(), pause=0.03)

            # 3) Start last
            await self.send_command_ordered(b'b', pause=0.02)

            self._handle_acq_state(True)
            self.update_status("Streaming", "green")
        except Exception as e:
            self._handle_acq_state(False)
            self.update_status(f"Start failed: {e}", "red")
        finally:
            self.btn_acq.setEnabled(True)

    async def stop_acquisition_sequence(self):
        self.btn_acq.setEnabled(False)
        try:
            self.update_status("Stopping acquisition...", "orange")
            await self.send_command_ordered(b's', pause=0.02)
            self._handle_acq_state(False)
            self.update_status("Stopped", "orange")
        except Exception as e:
            self.update_status(f"Stop failed: {e}", "red")
        finally:
            self.btn_acq.setEnabled(True)

    def _clear_record_queue(self):
        try:
            while True:
                self.record_queue.get_nowait()
        except queue.Empty:
            pass

    def toggle_recording(self, checked):
        if checked:
            self._clear_record_queue()
            
            # Prompt for a folder name
            default_name = time.strftime("%Y%m%d_%H%M%S")
            folder_name, ok = QInputDialog.getText(
                self, 
                "Recording Folder Name", 
                "Enter folder name for recording:",
                text=default_name
            )
            
            if not ok or not folder_name.strip():
                self.btn_record.setChecked(False)
                return
                
            # Create the recorder with the name the user entered
            try:
                # Set the recording start timestamp to the current system time (ms)
                self.recording_start_timestamp = time.time() * 1000
                
                # Create a custom recorder instance
                custom_recorder = DataRecorder(
                    eeg_rate=SAMPLE_RATE, 
                    imu_rate=IMU_SAMPLE_RATE, 
                    base_dir=RECORDINGS_DIR
                )
                # Make start() use the custom name
                custom_recorder.start_with_name(folder_name.strip())
                self.recorder = custom_recorder  # replace the current recorder
                folder = custom_recorder.folder
            except Exception as exc:
                self.update_status(f"Recording start failed: {exc}", "red")
                self.btn_record.setChecked(False)
                # Stop the recording timer (if it was started)
                self.recording_timer.stop()
                self.lbl_recording_elapsed.setText("")
                return
                
            self.btn_record.setText("Stop Recording")
            self.lbl_record_path.setText(f"Saved to: {folder}")
            self.update_status("Recording data...", "green")
            # Enable the event marker button and the experiment notes controls
            self.btn_event_marker.setEnabled(True)
            self.txt_experiment_notes.setEnabled(True)
            self.btn_save_notes.setEnabled(True)
            # Start the recording timer
            self.recording_timer.start(100)  # refresh every 100 ms
        else:
            saved = self.recorder.stop()
            self.btn_record.setText("Start Recording")
            # Clear the recording timestamp
            self.recording_start_timestamp = None
            # Stop the recording timer
            self.recording_timer.stop()
            self.lbl_recording_elapsed.setText("")
            # Disable the event marker button and the experiment notes controls
            self.btn_event_marker.setEnabled(False)
            self.txt_experiment_notes.setEnabled(False)
            self.btn_save_notes.setEnabled(False)
            # Auto-save the experiment notes
            self.save_experiment_notes()
            if saved:
                self.lbl_record_path.setText(f"Stopped, files at: {saved}")
                self.update_status("Recording stopped", "orange")
            else:
                self.lbl_record_path.setText("Not saved")

    def _handle_acq_state(self, running):
        self.acquisition_running = running
        if not self.btn_acq:
            return
        block = self.btn_acq.blockSignals(True)
        self.btn_acq.setChecked(running)
        self.btn_acq.setText("Stop Acquisition" if running else "Start Acquisition")
        self.btn_acq.blockSignals(block)
        
        # Update the recording state of the BLE worker
        if hasattr(self, 'ble_worker') and self.ble_worker:
            self.ble_worker.is_recording = running
            if not running:
                # Clear the timestamp when recording stops
                self.ble_worker.recording_start_timestamp = None

    def _handle_recording_timestamp(self, timestamp):
        """Handle recording timestamps; current recordings use local system time."""
        # The timestamp is now set directly in toggle_recording; the BLE timestamp is no longer used
        pass

    def add_event_marker(self):
        """Add an event marker to the active recording."""
        if self.recorder.active:
            self.recorder.record_event_marker(marker_type=1.0)
            self.update_status("Event marker added", "blue")
            # Optional: briefly disable the button to prevent double clicks
            self.btn_event_marker.setEnabled(False)
            QTimer.singleShot(500, lambda: self.btn_event_marker.setEnabled(True))
        else:
            self.update_status("Cannot add marker: not recording", "red")

    def save_experiment_notes(self):
        """Save experiment notes to the active recording folder."""
        if not self.recorder.active and not hasattr(self.recorder, 'folder'):
            self.update_status("No active recording folder", "red")
            return

        folder = getattr(self.recorder, 'folder', None)
        if not folder:
            self.update_status("Cannot save notes: no recording folder", "red")
            return

        notes_text = self.txt_experiment_notes.toPlainText().strip()
        if not notes_text:
            self.update_status("No notes to save", "orange")
            return

        # Create the experiment notes file name
        notes_file = os.path.join(folder, "experiment_notes.txt")

        try:
            with open(notes_file, 'w', encoding='utf-8') as f:
                # Add a timestamp
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"Experiment Notes - {timestamp}\n")
                f.write("=" * 50 + "\n\n")
                f.write(notes_text)
                f.write("\n\n")
                f.write(f"Saved at: {timestamp}\n")

            self.update_status(f"Notes saved to {os.path.basename(notes_file)}", "green")
        except Exception as e:
            self.update_status(f"Failed to save notes: {e}", "red")

    def read_register(self):
        """Read ADS1299 registers through BLE."""
        if self.ble_worker:
            asyncio.ensure_future(self.ble_worker.read_register())

    def handle_remote_imu_toggle(self, enabled):
        if enabled == self.remote_imu_enabled:
            return

        self.remote_imu_enabled = enabled

        if self.is_ble_connected() and not self._syncing_remote:
            asyncio.ensure_future(self.send_command_ordered(self.current_imu_cmd(), pause=0.02))
            note = "IMU acquisition enabled" if enabled else "IMU acquisition disabled"
            color = "green" if enabled else "orange"
            self.update_status(note, color)
        else:
            self.update_status("IMU setting updated locally", "yellow")

        if not enabled:
            self.lbl_orientation.setText("IMU remote disabled")
        else:
            yaw, roll, pitch = self.last_orientation
            self.lbl_orientation.setText(f"Yaw {yaw:5.1f} deg | Roll {roll:5.1f} deg | Pitch {pitch:5.1f} deg")

    def handle_ble_connect(self):
        if self.is_ble_connected():
            # If connected, disconnect
            self.stop_ble_task()
            self.update_status("BLE Disconnected", "orange")
            self._set_connect_button("Reconnect", True)
        else:
            # If not connected, reconnect manually
            self.start_ble_task(manual=True)

    def start_ble_task(self, manual=False):
        # Reset the stop flag
        self.ble_worker._stop_requested = False
        if self.ble_task and self.ble_task.done():
            self.ble_task = None

        if self.is_ble_connected():
            if manual:
                self.update_status("BLE Connected", "green")
            self._set_connect_button("Reconnect", True)
            return

        if self.ble_task is not None:
            if manual:
                self.update_status("Trying to connect...", "yellow")
            return

        if manual:
            self._set_connect_button("Connecting...", False)
            self.update_status("Manual connecting...", "yellow")
        self.ble_task = asyncio.ensure_future(self.ble_worker.run())
        self.ble_task.add_done_callback(self._on_ble_task_done)

    def _on_ble_task_done(self, task):
        self.ble_task = None
        # If it was not a manual stop, reconnect automatically
        if not getattr(self.ble_worker, '_stop_requested', False):
            self.update_status("BLE disconnected, auto reconnecting...", "yellow")
            # Delayed reconnect
            asyncio.get_event_loop().call_later(2.0, lambda: self.start_ble_task())
        else:
            self._set_connect_button("Reconnect", True)

    def stop_ble_task(self):
        if self.ble_task and not self.ble_task.done():
            self.ble_task.cancel()
            self.ble_task = None
        # Set the stop flag
        self.ble_worker._stop_requested = True
        if hasattr(self.ble_worker, 'stop'):
            self.ble_worker.stop()

    def on_mode_changed(self, index):
        if not (0 <= index < len(self.mode_commands)):
            return

        mode_names = ["Normal", "Square Wave", "Short Circuit"]

        if self.is_ble_connected() and not self._syncing_remote:
            asyncio.ensure_future(self.send_command_ordered(self.mode_commands[index], pause=0.05))
            self.update_status(f"Sent mode cmd: {mode_names[index]}", "green")

        # After a mode change, reset the filter state and display buffers so the plot visibly changes
            self.processor.reset_states()
            self.plot_buffers[:] = 0
            self.spectrum_widget.reset()
            if self.curves:
                zero_line = np.zeros(self.plot_buffers.shape[1], dtype=np.float32)
                zero_line_display = zero_line[::self.display_stride]
                for curve in self.curves:
                    curve.setData(self.display_time_axis, zero_line_display)
        else:
            self.update_status(f"Mode updated locally: {mode_names[index]}", "yellow")

    def on_imu_mode_changed(self, text=None):
        mode = self.combo_imu.currentText()
        if mode == "Show All":
            self.imu_display_enabled = True
            if self.orientation_container:
                self.orientation_container.setVisible(True)
            if self.imu_plot_widget:
                self.imu_plot_widget.setVisible(True)
        elif mode == "Hide Orientation":
            self.imu_display_enabled = True
            if self.orientation_container:
                self.orientation_container.setVisible(False)
            if self.imu_plot_widget:
                self.imu_plot_widget.setVisible(True)
        elif mode == "Hide Traces":
            self.imu_display_enabled = True
            if self.orientation_container:
                self.orientation_container.setVisible(True)
            if self.imu_plot_widget:
                self.imu_plot_widget.setVisible(False)
        elif mode == "No IMU":
            self.imu_display_enabled = False
            if self.orientation_container:
                self.orientation_container.setVisible(False)
            if self.imu_plot_widget:
                self.imu_plot_widget.setVisible(False)
        if self.imu_display_enabled:
            yaw, roll, pitch = self.last_orientation
            self.lbl_orientation.setText(f"Yaw {yaw:5.1f} deg | Roll {roll:5.1f} deg | Pitch {pitch:5.1f} deg")
        else:
            self.lbl_orientation.setText("IMU Display Off")

    def on_invert_changed(self, text=None):
        invert_text = self.combo_invert.currentText()
        if invert_text == "No Invert":
            self.set_orientation_sign('yaw', False)
            self.set_orientation_sign('roll', False)
            self.set_orientation_sign('pitch', False)
        elif invert_text == "Invert Yaw":
            self.set_orientation_sign('yaw', True)
            self.set_orientation_sign('roll', False)
            self.set_orientation_sign('pitch', False)
        elif invert_text == "Invert Roll":
            self.set_orientation_sign('yaw', False)
            self.set_orientation_sign('roll', True)
            self.set_orientation_sign('pitch', False)
        elif invert_text == "Invert Pitch":
            self.set_orientation_sign('yaw', False)
            self.set_orientation_sign('roll', False)
            self.set_orientation_sign('pitch', True)
        elif invert_text == "Invert All":
            self.set_orientation_sign('yaw', True)
            self.set_orientation_sign('roll', True)
            self.set_orientation_sign('pitch', True)
        self.reset_imu_plots()
        self.refresh_orientation_view()

    def on_filter_changed(self, text=None):
        filter_text = self.combo_filter.currentText()
        if filter_text == "No Filters":
            self.notch_enabled = False
            self.bp_enabled = False
        elif filter_text == "50Hz Notch":
            self.notch_enabled = True
            self.bp_enabled = False
        elif filter_text == "0.5-50Hz Bandpass":
            self.notch_enabled = False
            self.bp_enabled = True
        elif filter_text == "50Hz Notch + 0.5-50Hz Bandpass":
            self.notch_enabled = True
            self.bp_enabled = True
        if hasattr(self, "processor"):
            self.processor.reset_states()
        if hasattr(self, "plot_buffers"):
            self.plot_buffers[:] = 0
        if hasattr(self, "spectrum_widget") and self.spectrum_widget is not None:
            self.spectrum_widget.reset()
        curves = getattr(self, "curves", None)
        if curves:
            zero_line = np.zeros(self.plot_buffers.shape[1], dtype=np.float32)
            zero_line_display = zero_line[::self.display_stride]
            for curve in curves:
                curve.setData(self.display_time_axis, zero_line_display)

    

    def setup_ui(self):
        # Define the deep-tone channel palette
        self.channel_colors = [
            "#47438c",  # deep red
            "#6287c1",  # deep blue
            "#79b4cd",  # orange red
            "#e26b7e",  # deep purple
            "#ff82a9",  # deep green
            "#ffac9a",  # tomato
            "#bbbbde",  # steel blue
            "#bbbbde",  # sea green
            "#b9eeca"   # brown for EMG
        ]

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === Left control panel ===
        sidebar = QFrame()
        sidebar.setFixedWidth(350)
        sidebar.setStyleSheet("background-color: #F8F4FF; border-right: 1px solid #BA68C8;")
        side_layout = QVBoxLayout(sidebar)
        side_layout.setSpacing(15)

        # 1. Title
        title = QLabel("neuroReader")
        title.setWordWrap(True)
        title.setMinimumHeight(56)
        title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #6A1B9A; font-weight: bold;")
        side_layout.addWidget(title)

        self.lbl_status = QLabel("Waiting...")
        self.lbl_status.setStyleSheet("color: #4A148C; font-weight: bold;")
        self.lbl_stats = QLabel("Total Loss: 0% | Total Sample: 0Hz\nLast 5s Loss: 0% | Last 5s Sample: 0Hz")
        self.lbl_stats.setStyleSheet("color: #4A148C;")
        # Recording timestamp display
        self.lbl_recording_timestamp = QLabel("")
        self.lbl_recording_timestamp.setStyleSheet("color: #2E7D32; font-weight: bold; font-size: 12px;")
        # Recording elapsed-time display
        self.lbl_recording_elapsed = QLabel("")
        self.lbl_recording_elapsed.setStyleSheet("color: #2E7D32; font-weight: bold; font-size: 12px;")
        side_layout.addWidget(self.lbl_status)
        side_layout.addWidget(self.lbl_stats)
        side_layout.addWidget(self.lbl_recording_timestamp)
        side_layout.addWidget(self.lbl_recording_elapsed)
        self.btn_connect = QPushButton("Reconnect")
        self.btn_connect.clicked.connect(self.handle_ble_connect)
        side_layout.addWidget(self.btn_connect)

        # 2. Control
        gb_acq = QGroupBox("Acquisition Control")
        l_acq = QVBoxLayout()
        self.btn_acq = QPushButton("Start Acquisition")
        self.btn_acq.setCheckable(True)
        self.btn_acq.clicked.connect(self.toggle_acquisition)
        l_acq.addWidget(self.btn_acq)
        gb_acq.setLayout(l_acq)
        side_layout.addWidget(gb_acq)

        # 2.5 Data Recording
        gb_record = QGroupBox("Data Recording")
        l_record = QVBoxLayout()
        self.btn_record = QPushButton("Start Recording")
        self.btn_record.setCheckable(True)
        self.btn_record.clicked.connect(self.toggle_recording)
        # Event marker button
        self.btn_event_marker = QPushButton("Event Marker")
        self.btn_event_marker.clicked.connect(self.add_event_marker)
        self.btn_event_marker.setEnabled(False)  # disabled initially; enabled only while recording

        # Experiment notes text box
        self.txt_experiment_notes = QTextEdit()
        self.txt_experiment_notes.setPlaceholderText("Enter experiment notes here...")
        self.txt_experiment_notes.setMaximumHeight(100)
        self.txt_experiment_notes.setEnabled(False)  # disabled initially; enabled only while recording

        # Save-notes button
        self.btn_save_notes = QPushButton("Save Notes")
        self.btn_save_notes.clicked.connect(self.save_experiment_notes)
        self.btn_save_notes.setEnabled(False)  # disabled initially; enabled only while recording

        self.lbl_record_path = QLabel("Not Saved")
        self.lbl_record_path.setWordWrap(True)
        self.lbl_record_path.setStyleSheet("color: #4A148C; font-size: 11px;")
        l_record.addWidget(self.btn_record)
        l_record.addWidget(self.btn_event_marker)
        l_record.addWidget(QLabel("Experiment Notes:"))
        l_record.addWidget(self.txt_experiment_notes)
        l_record.addWidget(self.btn_save_notes)
        l_record.addWidget(self.lbl_record_path)
        gb_record.setLayout(l_record)
        side_layout.addWidget(gb_record)

        # 2.6 Seizure runtime status
        gb_seizure = QGroupBox("Seizure Detection Center")
        gb_seizure.setMinimumHeight(330)
        gb_seizure.setStyleSheet("""
            QGroupBox {
                border: 1px solid #D8C9F0;
                border-radius: 8px;
                margin-top: 10px;
                background-color: #FBF8FF;
                color: #6A1B9A;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 5px;
                color: #6A1B9A;
            }
        """)
        l_seizure = QVBoxLayout()
        l_seizure.setContentsMargins(10, 10, 10, 10)
        l_seizure.setSpacing(6)
        self.lbl_seizure_status = QLabel("Disabled" if not SEIZURE_RUNTIME_ENABLED else "Ready")
        self.lbl_seizure_status.setWordWrap(True)
        self.lbl_seizure_status.setStyleSheet("color: #4A148C; font-weight: bold; font-size: 14px;")

        seizure_card_style = """
            QFrame {
                background-color: #F7F2FF;
                border: 1px solid #DDD3F0;
                border-radius: 8px;
            }
            QLabel {
                background: transparent;
                border: none;
            }
        """

        def make_metric_card(title_text, value="--", min_width=74):
            card = QFrame()
            card.setStyleSheet(seizure_card_style)
            card.setMinimumWidth(min_width)
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(6, 5, 6, 5)
            card_layout.setSpacing(2)
            title_label = QLabel(title_text)
            title_label.setAlignment(Qt.AlignCenter)
            title_label.setStyleSheet("color: #7B6B99; font-size: 10px; font-weight: bold;")
            value_label = QLabel(value)
            value_label.setAlignment(Qt.AlignCenter)
            value_label.setWordWrap(True)
            value_label.setStyleSheet("color: #4A148C; font-family: Consolas; font-size: 13px; font-weight: bold;")
            card_layout.addWidget(title_label)
            card_layout.addWidget(value_label, 1)
            return card, value_label

        self.card_seizure_decision = QFrame()
        self.card_seizure_decision.setStyleSheet("""
            QFrame {
                background-color: #F7F2FF;
                border: 1px solid #DDD3F0;
                border-radius: 10px;
            }
            QLabel {
                background: transparent;
                border: none;
            }
        """)
        self.card_seizure_decision.setMinimumHeight(72)
        decision_layout = QVBoxLayout(self.card_seizure_decision)
        decision_layout.setContentsMargins(10, 6, 10, 8)
        decision_layout.setSpacing(1)
        decision_title = QLabel("Decision")
        decision_title.setAlignment(Qt.AlignCenter)
        decision_title.setStyleSheet("color: #7B6B99; font-size: 11px; font-weight: bold;")
        self.lbl_seizure_decision = QLabel("waiting")
        self.lbl_seizure_decision.setAlignment(Qt.AlignCenter)
        self.lbl_seizure_decision.setStyleSheet(
            "color: #4A148C; font-weight: bold; font-family: Consolas; font-size: 28px;"
        )
        decision_layout.addWidget(decision_title)
        decision_layout.addWidget(self.lbl_seizure_decision, 1)

        self.card_seizure_prob, self.lbl_seizure_prob = make_metric_card("Probability", "--")
        self.card_seizure_quality, self.lbl_seizure_quality = make_metric_card("Quality", "--")
        self.card_seizure_recent, self.lbl_seizure_recent_bad = make_metric_card("Recent 1s", "--")
        self.card_seizure_bad_ch, self.lbl_seizure_bad_channels = make_metric_card("Bad ch", "--")
        self.card_seizure_latency, self.lbl_seizure_latency = make_metric_card("Latency", "-- ms")
        self.card_seizure_window, self.lbl_seizure_buffer = make_metric_card("Window", "--")
        seizure_metric_layout = QHBoxLayout()
        seizure_metric_layout.setSpacing(5)
        for card in [
            self.card_seizure_prob,
            self.card_seizure_quality,
            self.card_seizure_recent,
            self.card_seizure_bad_ch,
            self.card_seizure_latency,
            self.card_seizure_window,
        ]:
            seizure_metric_layout.addWidget(card, 1)

        self.seizure_prob_bar = QProgressBar()
        self.seizure_prob_bar.setRange(0, 1000)
        self.seizure_prob_bar.setValue(0)
        self.seizure_prob_bar.setTextVisible(False)
        self.seizure_prob_bar.setFixedHeight(10)
        self.seizure_prob_bar.setStyleSheet("""
            QProgressBar {
                background-color: #F1EBFA;
                border: 1px solid #D8C9F0;
                border-radius: 5px;
            }
            QProgressBar::chunk {
                background-color: #A1A9D0;
                border-radius: 5px;
            }
        """)
        self.combo_seizure_model = QComboBox()
        self.seizure_model_profiles = {}
        self._populate_seizure_model_combo(self.current_seizure_model_profile)
        self.combo_seizure_model.currentIndexChanged.connect(self.on_seizure_model_changed)
        self.lbl_seizure_config = QLabel(self._seizure_config_text())
        self.lbl_seizure_config.setStyleSheet("color: #6D5E87; font-family: Consolas; font-size: 12px;")
        self.lbl_seizure_config.setWordWrap(True)
        self.seizure_prob_plot = pg.PlotWidget()
        self.seizure_prob_plot.setMinimumHeight(170)
        self.seizure_prob_plot.setMaximumHeight(230)
        self.seizure_prob_plot.setBackground("#FBF8FF")
        self.seizure_prob_plot.showGrid(x=True, y=True, alpha=0.25)
        self.seizure_prob_plot.setYRange(0.0, 1.0)
        self.seizure_prob_plot.setXRange(-50.0, 0.0, padding=0)
        self.seizure_prob_plot.setLabel("left", "P")
        self.seizure_prob_plot.setLabel("bottom", "s")
        self.seizure_prob_curve = self.seizure_prob_plot.plot([], [], pen=pg.mkPen("#B71C1C", width=2))
        seizure_light_input_style = """
            QComboBox, QPushButton {
                background-color: #F6EEFF;
                border: 1px solid #D8C9F0;
                border-radius: 6px;
                padding: 5px;
                color: #5B3D7A;
                font-weight: bold;
            }
            QComboBox:hover, QPushButton:hover {
                background-color: #EFE5FF;
                border-color: #C7B5E6;
            }
            QPushButton:pressed {
                background-color: #E6D8FA;
                color: #4A148C;
            }
        """
        self.combo_seizure_model.setStyleSheet(seizure_light_input_style)
        btn_detector_layout = QHBoxLayout()
        self.btn_seizure_start = QPushButton("Start")
        self.btn_seizure_start.clicked.connect(self.start_seizure_detector)
        self.btn_seizure_stop = QPushButton("Stop")
        self.btn_seizure_stop.clicked.connect(self.stop_seizure_detector)
        for btn in [self.btn_seizure_start, self.btn_seizure_stop]:
            btn.setStyleSheet(seizure_light_input_style)
        btn_detector_layout.addWidget(self.btn_seizure_start)
        btn_detector_layout.addWidget(self.btn_seizure_stop)

        l_seizure.addWidget(self.lbl_seizure_status)
        l_seizure.addWidget(self.combo_seizure_model)
        l_seizure.addWidget(self.card_seizure_decision)
        l_seizure.addLayout(seizure_metric_layout)
        l_seizure.addWidget(self.seizure_prob_bar)
        l_seizure.addWidget(self.lbl_seizure_config)
        l_seizure.addWidget(self.seizure_prob_plot)
        l_seizure.addLayout(btn_detector_layout)
        gb_seizure.setLayout(l_seizure)
        self.gb_seizure_runtime = gb_seizure
        if hasattr(self.spectrum_widget, "set_bottom_right_widget"):
            self.spectrum_widget.set_bottom_right_widget(gb_seizure)

        # 3. IMU Visualization Control
        gb_imu = QGroupBox("IMU Visualization")
        l_imu = QVBoxLayout()
        self.chk_imu_remote = QCheckBox("Enable IMU Acquisition")
        self.chk_imu_remote.setChecked(True)
        self.chk_imu_remote.toggled.connect(self.handle_remote_imu_toggle)
        self.combo_imu = QComboBox()
        self.combo_imu.addItem("Show All")
        self.combo_imu.addItem("Hide Orientation")
        self.combo_imu.addItem("Hide Traces")
        self.combo_imu.addItem("No IMU")
        self.combo_imu.setCurrentText("Show All")
        self.combo_imu.currentTextChanged.connect(self.on_imu_mode_changed)

        self.combo_invert = QComboBox()
        self.combo_invert.addItem("No Invert")
        self.combo_invert.addItem("Invert Yaw")
        self.combo_invert.addItem("Invert Roll")
        self.combo_invert.addItem("Invert Pitch")
        self.combo_invert.addItem("Invert All")
        self.combo_invert.setCurrentText("No Invert")
        self.combo_invert.currentTextChanged.connect(self.on_invert_changed)

        btn_zero_layout = QHBoxLayout()
        self.btn_set_zero = QPushButton("Set Zero")
        self.btn_clear_zero = QPushButton("Clear Zero")
        self.btn_set_zero.clicked.connect(self.mark_orientation_zero)
        self.btn_clear_zero.clicked.connect(self.clear_orientation_zero)
        btn_zero_layout.addWidget(self.btn_set_zero)
        btn_zero_layout.addWidget(self.btn_clear_zero)

        self.lbl_orientation = QLabel("Yaw 0 deg, Pitch 0 deg, Roll 0 deg")
        self.lbl_orientation.setStyleSheet("color: #4A148C; font-family: Consolas; font-size: 11px;")

        l_imu.addWidget(self.chk_imu_remote)
        l_imu.addWidget(self.combo_imu)
        l_imu.addWidget(self.combo_invert)
        l_imu.addLayout(btn_zero_layout)
        gb_imu.setLayout(l_imu)
        side_layout.addWidget(gb_imu)

        # 4. Mode
        gb_mode = QGroupBox("ADS1299 Mode")
        l_mode = QVBoxLayout()
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Normal")
        self.combo_mode.addItem("Square Wave")
        self.combo_mode.addItem("Short Circuit")
        self.combo_mode.setCurrentIndex(0)  # Default to Normal
        self.combo_mode.currentIndexChanged.connect(self.on_mode_changed)
        l_mode.addWidget(self.combo_mode)
        gb_mode.setLayout(l_mode)
        side_layout.addWidget(gb_mode)

        # 5. DSP
        gb_dsp = QGroupBox("DSP"); l_dsp = QVBoxLayout()
        self.combo_filter = QComboBox()
        self.combo_filter.addItem("No Filters")
        self.combo_filter.addItem("50Hz Notch")
        self.combo_filter.addItem("0.5-50Hz Bandpass")
        self.combo_filter.addItem("50Hz Notch + 0.5-50Hz Bandpass")
        self.combo_filter.setCurrentText("50Hz Notch + 0.5-50Hz Bandpass")
        self.combo_filter.currentTextChanged.connect(self.on_filter_changed)
        self.on_filter_changed()
        l_dsp.addWidget(self.combo_filter)
        gb_dsp.setLayout(l_dsp)
        side_layout.addWidget(gb_dsp)

        # 7. Channels
        gb_ch = QGroupBox("Channels"); l_ch = QVBoxLayout()
        self.combo_channels = QComboBox()
        self.combo_channels.addItem("Show All")

        self.combo_channels.addItem("EEG Only")
        self.combo_channels.addItem("EEG EMG")
        self.combo_channels.setCurrentText("Show All")
        self.combo_channels.currentTextChanged.connect(self.on_channel_preset_changed)
        l_ch.addWidget(self.combo_channels)
        gb_ch.setLayout(l_ch); side_layout.addWidget(gb_ch)

        # 8. Analysis
        gb_analysis = QGroupBox("Analysis"); l_analysis = QVBoxLayout()
        self.btn_spectrum = QPushButton("Spectrum")
        self.btn_spectrum.clicked.connect(self.open_spectrum_window)
        self.btn_sleep_rt = QPushButton("SleepRT")
        self.btn_sleep_rt.clicked.connect(self.open_sleep_rt_window)
        l_analysis.addWidget(self.btn_spectrum)
        l_analysis.addWidget(self.btn_sleep_rt)
        gb_analysis.setLayout(l_analysis)
        side_layout.addWidget(gb_analysis); side_layout.addStretch()

        # === Right-hand content: responsive layout ===
        content_widget = QWidget()
        content_layout = QHBoxLayout(content_widget)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(8)

        self.content_splitter = QSplitter(Qt.Horizontal)
        self.content_splitter.setStyleSheet("QSplitter::handle { background-color: #F8F4FF; }")
        content_layout.addWidget(self.content_splitter)

        # Left: waveform plot (1/5)
        self.plot_splitter = QSplitter(Qt.Vertical)
        self.plot_splitter.setStyleSheet("QSplitter::handle { background-color: #F8F4FF; }")

        self.orientation_container = QSplitter(Qt.Horizontal)
        self.orientation_container.setHandleWidth(4)
        self.orientation_container.setStyleSheet("QSplitter::handle { background-color: #F8F4FF; }")
        self.orientation_container.setMinimumHeight(220)

        # Left: 3D orientation view
        orientation_column = QWidget()
        orientation_column.setStyleSheet("background-color: #F3EFFF; border: 1px solid #D8C9F0; border-radius: 6px;")
        orientation_layout = QVBoxLayout(orientation_column)
        orientation_layout.setContentsMargins(12, 12, 12, 12)
        orientation_layout.setSpacing(6)

        imu_title = QLabel("3D Orientation")
        imu_title.setStyleSheet("color: #81D4FA; font-size: 14px; font-weight: bold;")
        orientation_layout.addWidget(imu_title)
        orientation_layout.addWidget(self.orientation_visualizer, 1)
        orientation_layout.addWidget(self.lbl_orientation)

        self.orientation_container.addWidget(orientation_column)

        # Right: Yaw/Roll/Pitch traces
        imu_traces_widget = QWidget()
        imu_traces_layout = QVBoxLayout(imu_traces_widget)
        imu_traces_layout.setContentsMargins(12, 12, 12, 12)
        imu_traces_layout.setSpacing(6)
        imu_traces_widget.setStyleSheet("background-color: #F7F4FB; border: 1px solid #D8C9F0; border-radius: 6px;")

        trace_title = QLabel("Orientation Timeline")
        trace_title.setStyleSheet("color: #81D4FA; font-size: 14px; font-weight: bold;")
        imu_traces_layout.addWidget(trace_title)

        self.imu_plot_widget = pg.GraphicsLayoutWidget()
        self.imu_plot_widget.setBackground('#FFFFFF')
        self.imu_curves = []
        axis_meta = [
            ("Yaw", "#8C9EFF"),
            ("Roll", "#FFB74D"),
            ("Pitch", "#4DB6AC")
        ]
        for row, (name, color) in enumerate(axis_meta):
            plot = self.imu_plot_widget.addPlot(row=row, col=0)
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.setLabel('left', name, units='deg')
            # Set the axis color
            plot.getAxis('left').setPen(pg.mkPen('#333333'))
            plot.getAxis('bottom').setPen(pg.mkPen('#333333'))
            if row == len(axis_meta) - 1:
                plot.setLabel('bottom', 'Time (s)')
            else:
                plot.hideAxis('bottom')
            plot.setYRange(-90, 90)
            curve = plot.plot(pen=pg.mkPen(color=color, width=2))
            self.imu_curves.append(curve)
        imu_traces_layout.addWidget(self.imu_plot_widget, 1)

        self.orientation_container.addWidget(imu_traces_widget)
        self.orientation_container.setStretchFactor(0, 1)
        self.orientation_container.setStretchFactor(1, 1)

        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setBackground('#FFFFFF')

        self.plots = []
        self.curves = []

        x_min = float(self.time_axis[0])
        x_max = float(self.time_axis[-1])
        x_span = x_max - x_min

        for i in range(9):
            p = self.plot_widget.addPlot(row=i, col=0)

    # Grid and axes
            p.showGrid(x=False, y=True, alpha=0.15)
            p.hideButtons()
            p.setMenuEnabled(False)

            if i == 8:
                p.showAxis('bottom')
                p.setLabel('bottom', 'Time (s)')
            else:
                p.hideAxis('bottom')

            p.getAxis('left').setPen(pg.mkPen('#333333'))
            p.getAxis('bottom').setPen(pg.mkPen('#333333'))

            label_text = self.ch_names[i]
            label_style = {'color': '#FF0000', 'font-size': '10pt'} if i == 2 else {'color': '#333333'}
            p.setLabel('left', label_text, units='uV', **label_style)

    # ===== Fixed X/Y ranges, auto-scaling off =====
            p.enableAutoRange(x=False, y=False)
            p.setXRange(x_min, x_max, padding=0)

            if i < 8:
                p.setYRange(-300, 300, padding=0)
            else:
                p.setYRange(-300, 300, padding=0)

    # ===== Constrain the ViewBox to prevent odd auto-panning / overflow =====
            vb = p.getViewBox()
            vb.setMouseEnabled(x=False, y=False)
            vb.enableAutoRange(x=False, y=False)
            vb.setLimits(
                xMin=x_min,
                xMax=x_max,
                minXRange=x_span,
                maxXRange=x_span
            )

    # ===== Curve drawing optimization =====
            curve = p.plot(
                pen=pg.mkPen(color=self.channel_colors[i], width=1.2),
                antialias=False
            )
            curve.setClipToView(True)
            curve.setDownsampling(auto=False, ds=1, method='peak')

            self.plots.append(p)
            self.curves.append(curve)

        self.no_channel_label = pg.LabelItem("No channels selected", color="#5E5E5E")

        self.plot_splitter.addWidget(self.orientation_container)
        self.plot_splitter.addWidget(self.plot_widget)
        self.plot_splitter.setStretchFactor(0, 3)
        self.plot_splitter.setStretchFactor(1, 7)

        self.content_splitter.addWidget(self.plot_splitter)
        self.content_splitter.addWidget(self.spectrum_widget)
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 4)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(content_widget, 1)
        self.update_channel_visibility()



    def on_channel_preset_changed(self, text=None):
        preset = self.combo_channels.currentText()
        if preset == "Show All":
            self.channels_visible = [True] * 9
        elif preset == "EEG Only":
            self.channels_visible = [True, True, True, True, True, True, False, False, False]  # CH1-6, no EMG
        elif preset == "EEG EMG":
            self.channels_visible = [True, True, True, True, True, True, False, False, True]  # CH1-6 and CH9, no CH7 and CH8
        self.update_channel_visibility()

    def set_orientation_sign(self, axis, invert_state):
        sign = -1 if invert_state else 1
        self.orientation_tracker.set_sign(axis, sign)
        self.reset_imu_plots()
        self.refresh_orientation_view()

    def mark_orientation_zero(self):
        if not self.last_raw_orientation:
            return
        yaw, roll, pitch = self.last_raw_orientation
        self.orientation_tracker.set_zero_reference(yaw, roll, pitch)
        self.reset_imu_plots()
        self.refresh_orientation_view()

    def clear_orientation_zero(self):
        self.orientation_tracker.clear_zero_reference()
        self.reset_imu_plots()
        self.refresh_orientation_view()

    def reset_imu_plots(self):
        self.imu_plot_buffers[:] = 0
        if self.imu_curves:
            zeros = np.zeros_like(self.imu_time_axis)
            for curve in self.imu_curves:
                curve.setData(self.imu_time_axis, zeros)

    def refresh_orientation_view(self):
        if not self.last_raw_orientation:
            return
        yaw, roll, pitch = self.orientation_tracker.apply_reference(*self.last_raw_orientation)
        self._update_orientation_outputs(yaw, roll, pitch, update_buffers=False)

    def _update_orientation_outputs(self, yaw, roll, pitch, update_buffers=True):
        self.last_orientation = (yaw, roll, pitch)
        if update_buffers:
            self.imu_plot_buffers = np.roll(self.imu_plot_buffers, -1, axis=1)
            self.imu_plot_buffers[:, -1] = [yaw, roll, pitch]
            self._refresh_orientation_plots()

        if self.imu_display_enabled:
            self.lbl_orientation.setText(f"Yaw {yaw:5.1f} deg | Roll {roll:5.1f} deg | Pitch {pitch:5.1f} deg")

        self.orientation_visualizer.update_orientation(yaw, roll, pitch)

    def update_status(self, msg, color="gray"):
        # Change color for connected status to dark teal
        if "Connected" in msg:
            color = "#003366"
        self.lbl_status.setText(msg); self.lbl_status.setStyleSheet(f"color: {color}; font-weight: bold;")
        normalized = msg.strip()
        if "Connected" in normalized:
            self._handle_acq_state(False)
            self._set_connect_button("Reconnect", True)
        elif any(key in normalized for key in ("Disconnected", "Device not found")):
            self._handle_acq_state(False)
            self._set_connect_button("Reconnect", True)
    
    def update_stats(self, total_loss, total_fps, window_loss, window_fps):
        c_total = "#03DAC6" if total_loss < 1.0 else "#CF6679"
        text = (
            f"Total Loss: {total_loss:.2f}% | Total Sample: {total_fps:.1f}Hz\n"
            f"Last 5s Loss: {window_loss:.2f}% | Last 5s Sample: {window_fps:.1f}Hz"
        )
        self.lbl_stats.setText(text)
        self.lbl_stats.setStyleSheet(f"color: {c_total};")
        if self.btn_acq and not self.acquisition_running:
            self.btn_acq.setChecked(False)
            self.btn_acq.setText("Start Acquisition")

    def update_imu(self, ax, ay, az, gx, gy, gz):
        if not self.remote_imu_enabled:
            return

        from imu import process_imu, get_current_orientation, get_raw_orientation

    # Update the global tracker
        process_imu(ax, ay, az, gx, gy, gz)

    # The true raw values, used for Set Zero
        raw_yaw, raw_roll, raw_pitch = get_raw_orientation()
        self.last_raw_orientation = (raw_yaw, raw_roll, raw_pitch)

    # Adjusted values, used for display and recording
        yaw_adj, roll_adj, pitch_adj = get_current_orientation()

        acc_g = np.array([ax, ay, az], dtype=np.float32) * ACC_SCALE_G
        gyro_dps = np.array([gx, gy, gz], dtype=np.float32) * GYRO_SCALE_DPS
        self.recorder.record_imu(acc_g, gyro_dps, (yaw_adj, roll_adj, pitch_adj))

    def update_orientation_view(self):
        """Update the IMU display timer at the GUI display rate."""
        if not self.remote_imu_enabled or not self.imu_display_enabled:
            return
        
        from imu import get_current_orientation
        
        # Fetch the current orientation from the imu module
        yaw, roll, pitch = get_current_orientation()
        
        # Update internal state and the GUI
        self._update_orientation_outputs(yaw, roll, pitch, update_buffers=True)

    def current_mode_cmd(self):
        return self.mode_commands[self.combo_mode.currentIndex()]

    def current_imu_cmd(self):
        return b'o' if self.chk_imu_remote.isChecked() else b'i'

    async def send_command_ordered(self, cmd, pause=0.03):
        if not self.is_ble_connected():
            return
        async with self._cmd_lock:
            await self.ble_worker.send_command(cmd)
            await asyncio.sleep(pause)

    def on_ble_ready(self):
        asyncio.ensure_future(self.sync_remote_after_connect())

    async def sync_remote_after_connect(self):
        self._syncing_remote = True
        try:
            self.update_status("Connected, syncing device state...", "yellow")
            self._handle_acq_state(False)

            # 1) Force-stop acquisition in case the remote side is still streaming
            await self.send_command_ordered(b's', pause=0.05)

            # 2) Sync the current mode
            await self.send_command_ordered(self.current_mode_cmd(), pause=0.03)

            # 3) Sync the IMU switch
            await self.send_command_ordered(self.current_imu_cmd(), pause=0.03)

            self.update_status("Connected (Ready)", "green")
        finally:
            self._syncing_remote = False

    def update_channel_visibility(self):
        layout = self.plot_widget.ci
        layout.clear()
        visible_indices = [i for i, visible in enumerate(self.channels_visible) if visible]

        if not visible_indices:
            if self.no_channel_label is None:
                self.no_channel_label = pg.LabelItem("No channels selected", color="#5E5E5E")
            layout.addItem(self.no_channel_label, 0, 0)
            return

        last_idx = visible_indices[-1]
        for row, ch_idx in enumerate(visible_indices):
            plot = self.plots[ch_idx]
            plot.show()
            plot.showAxis('bottom', show=False)
            layout.addItem(plot, row, 0)
        self.plots[last_idx].showAxis('bottom', show=True)

    def _drain_display_queue(self):
        n = len(self.data_queue)
        if n == 0:
            return None

        batch = [self.data_queue.popleft() for _ in range(n)]
        if not batch:
            return None

    # batch: list of [8] -> (N, 8) -> transposed to (8, N)
        chunk = np.asarray(batch, dtype=np.float32).T
        return chunk

    def _sanitize_display_chunk(self, x):
        x = np.asarray(x, dtype=np.float32)
        np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(x, -PLOT_VALUE_CLIP_UV, PLOT_VALUE_CLIP_UV, out=x)
        return x
    
    def _remap_to_plot_channels(self, processed):
        return remap_processed_to_plot_channels(processed)

    def _preprocess_display_chunk(self, chunk):
        return self.processor.process_chunk(
            chunk,
            use_notch=self.notch_enabled,
            use_bandpass=self.bp_enabled
        )
    
    def _update_plot_ranges(self, view_data):
        # Dynamic Y-axis range adjustment disabled; keep fixed ranges
        pass



    def update_plot(self):
        chunk = self._drain_display_queue()
        if chunk is None:
            return

        processed = self._preprocess_display_chunk(chunk)

        if processed is None or processed.size == 0:
            return

        processed = self._sanitize_display_chunk(processed)

        # Keep the existing per-channel display logic
        mapped = self._remap_to_plot_channels(processed)   # (9, N)
        count = mapped.shape[1]

        # Update the ring display buffer (10 s waveform window)
        if count >= self.plot_buffers.shape[1]:
            self.plot_buffers[:] = mapped[:, -self.plot_buffers.shape[1]:]
        else:
            self.plot_buffers[:, :-count] = self.plot_buffers[:, count:]
            self.plot_buffers[:, -count:] = mapped

        # The spectrum directly consumes the high-resolution chunk from this pass's filter + remap
        # No more slicing back out of plot_buffers, so the time axis cannot exceed the real data window
        self.spectrum_widget.push_chunk(mapped)

        # ===== Only the downsampled points are actually drawn =====
        view = self.plot_buffers[:, ::self.display_stride]

        for i, curve in enumerate(self.curves):
            if self.channels_visible[i]:
                curve.setData(self.display_time_axis, view[i], connect='finite')

        # self._update_plot_ranges(view)  # dynamic Y-axis range adjustment disabled

        # Update the recording timestamp display
        if self.recorder.active and self.recording_start_timestamp is not None:
            # Format the timestamp for display
            dt = datetime.fromtimestamp(self.recording_start_timestamp / 1000.0)
            self.lbl_recording_timestamp.setText(f"Recording started: {dt.strftime('%H:%M:%S.%f')[:-3]}")
        else:
            self.lbl_recording_timestamp.setText("")
    
    def update_recording_timer(self):
        """Update recording elapsed-time display."""
        if self.recorder.active and self.recording_start_timestamp is not None:
            current_time = time.time() * 1000  # current timestamp (ms)
            elapsed_ms = int(current_time - self.recording_start_timestamp)
            
            # Format as HH:MM:SS.mmm
            hours = elapsed_ms // (1000 * 60 * 60)
            minutes = (elapsed_ms // (1000 * 60)) % 60
            seconds = (elapsed_ms // 1000) % 60
            milliseconds = elapsed_ms % 1000
            
            timer_text = f"Recording time: {hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
            self.lbl_recording_elapsed.setText(timer_text)
        else:
            self.lbl_recording_elapsed.setText("")
    
    
    def open_spectrum_window(self):
        # The spectrum is embedded now, so no popup window is opened
        self.update_status("Spectrum view is embedded in the main window.", "blue")

    def open_sleep_rt_window(self):
        # TODO: Implement SleepRT window
        self.update_status("SleepRT view is not enabled in this GUI build.", "orange")

    def _populate_seizure_model_combo(self, selected_profile=None):
        if not hasattr(self, "combo_seizure_model"):
            return
        self.combo_seizure_model.blockSignals(True)
        self.combo_seizure_model.clear()
        self.seizure_model_profiles = available_model_profiles(SEIZURE_RUNTIME_CONFIG_YAML) if callable(available_model_profiles) else {}
        if self.seizure_model_profiles:
            for profile_key, profile in self.seizure_model_profiles.items():
                self.combo_seizure_model.addItem(str(profile.get("label", profile_key)), profile_key)
            self.combo_seizure_model.insertSeparator(self.combo_seizure_model.count())
        self.combo_seizure_model.addItem("Add new model...", ADD_SEIZURE_MODEL_SENTINEL)
        target = selected_profile or self.current_seizure_model_profile
        idx = self.combo_seizure_model.findData(target)
        if idx < 0 and self.seizure_model_profiles:
            idx = 0
            self.current_seizure_model_profile = str(self.combo_seizure_model.itemData(idx))
        self.combo_seizure_model.setCurrentIndex(max(0, idx))
        self.combo_seizure_model.setEnabled(bool(self.seizure_model_profiles) or callable(register_user_model_from_checkpoint))
        self.combo_seizure_model.blockSignals(False)

    def _seizure_config_text(self):
        profiles = getattr(self, "seizure_model_profiles", {}) or {}
        profile = profiles.get(getattr(self, "current_seizure_model_profile", SEIZURE_RUNTIME_MODEL_PROFILE), {})
        filter_mode = profile.get("filter_mode", "--")
        notch_mode = profile.get("notch_mode", "--")
        context_s = profile.get("filter_context_seconds", "--")
        thr_on = profile.get("threshold_on", 0.5)
        thr_off = profile.get("threshold_off", 0.5)
        profile_name = getattr(self, "current_seizure_model_profile", SEIZURE_RUNTIME_MODEL_PROFILE)
        return f"{profile_name} | thr {float(thr_on):.2f}/{float(thr_off):.2f} | {filter_mode}/{notch_mode} {context_s}s"

    def on_seizure_model_changed(self, *_):
        if not hasattr(self, "combo_seizure_model"):
            return
        profile = self.combo_seizure_model.currentData()
        if profile == ADD_SEIZURE_MODEL_SENTINEL:
            self._add_seizure_model_from_file()
            return
        if not profile or profile == self.current_seizure_model_profile:
            return
        self.current_seizure_model_profile = str(profile)
        self._restart_seizure_runtime_for_selected_model()

    def _add_seizure_model_from_file(self):
        previous_profile = self.current_seizure_model_profile
        if not callable(register_user_model_from_checkpoint):
            QMessageBox.warning(self, "Add model", "Model registration is unavailable because seizure runtime failed to import.")
            self._populate_seizure_model_combo(previous_profile)
            return
        path, _ = QFileDialog.getOpenFileName(self, "Select PyTorch checkpoint", "", "PyTorch checkpoints (*.pt *.pth)")
        if not path:
            self._populate_seizure_model_combo(previous_profile)
            return
        default_id = Path(path).stem
        profile_id, ok = QInputDialog.getText(
            self,
            "Model profile id",
            "Use letters, numbers, underscores, dots, or hyphens:",
            text=default_id,
        )
        if not ok or not profile_id.strip():
            self._populate_seizure_model_combo(previous_profile)
            return
        try:
            registered_id = register_user_model_from_checkpoint(
                path,
                profile_id.strip(),
                label=profile_id.strip(),
                runtime_config_path=SEIZURE_RUNTIME_CONFIG_YAML,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Add model failed", str(exc))
            self._populate_seizure_model_combo(previous_profile)
            return
        self.current_seizure_model_profile = registered_id
        self._populate_seizure_model_combo(registered_id)
        QMessageBox.information(
            self,
            "Model registered",
            f"Registered {registered_id}.\n"
            "If the checkpoint uses a different architecture or preprocessing protocol, edit runtime_profiles.yml and run_config.json before running inference.",
        )
        self._restart_seizure_runtime_for_selected_model()

    def _restart_seizure_runtime_for_selected_model(self):
        if hasattr(self, "lbl_seizure_config"):
            self.lbl_seizure_config.setText(self._seizure_config_text())
        detector_was_running = getattr(self, "seizure_worker", None) is not None
        self._clear_seizure_runtime_display()
        if detector_was_running and SEIZURE_RUNTIME_ENABLED and self.seizure_queue is not None:
            self._stop_seizure_runtime()
            self._drain_seizure_queue()
            self._start_seizure_runtime()
        elif hasattr(self, "lbl_seizure_status"):
            self.lbl_seizure_status.setText("Ready. Press Start for 30 s detector warmup.")

    def _refresh_orientation_plots(self):
        if not self.imu_curves:
            return
        for idx, curve in enumerate(self.imu_curves):
            curve.setData(self.imu_time_axis, self.imu_plot_buffers[idx])

    def _drain_seizure_queue(self):
        if self.seizure_queue is None:
            return
        while True:
            try:
                self.seizure_queue.get_nowait()
            except queue.Empty:
                break

    def _clear_seizure_runtime_display(self):
        self.seizure_prob_history.clear()
        self.seizure_event_lines.clear()
        self._last_seizure_decision = "negative"
        if hasattr(self, "lbl_seizure_decision"):
            self.lbl_seizure_decision.setText("waiting")
            self.lbl_seizure_decision.setStyleSheet(
                "color: #4A148C; font-weight: bold; font-family: Consolas; font-size: 28px;"
            )
        if hasattr(self, "lbl_seizure_prob"):
            self.lbl_seizure_prob.setText("--")
        if hasattr(self, "seizure_prob_bar"):
            self.seizure_prob_bar.setValue(0)
        if hasattr(self, "lbl_seizure_quality"):
            self.lbl_seizure_quality.setText("--")
        if hasattr(self, "lbl_seizure_recent_bad"):
            self.lbl_seizure_recent_bad.setText("--")
        if hasattr(self, "lbl_seizure_bad_channels"):
            self.lbl_seizure_bad_channels.setText("--")
        if hasattr(self, "lbl_seizure_latency"):
            self.lbl_seizure_latency.setText("-- ms")
        if hasattr(self, "lbl_seizure_buffer"):
            self.lbl_seizure_buffer.setText("--")
        if hasattr(self, "seizure_prob_curve"):
            self.seizure_prob_curve.setData([], [])
        if hasattr(self, "seizure_prob_plot"):
            self.seizure_prob_plot.setXRange(-50.0, 0.0, padding=0)

    def start_seizure_detector(self):
        if getattr(self, "seizure_worker", None) is not None:
            self.update_status("Seizure detector is already running.", "green")
            return
        self._clear_seizure_runtime_display()
        self._drain_seizure_queue()
        self._start_seizure_runtime()

    def stop_seizure_detector(self):
        self._stop_seizure_runtime()
        self._drain_seizure_queue()
        self._clear_seizure_runtime_display()
        if hasattr(self, "lbl_seizure_status"):
            self.lbl_seizure_status.setText("Stopped. Press Start for 30 s detector warmup.")
        self.update_status("Seizure detector stopped and cleared.", "gray")

    def _start_seizure_runtime(self):
        if not SEIZURE_RUNTIME_ENABLED:
            return
        if SeizureInferenceWorker is None or not callable(runtime_config_from_profile):
            self.update_status("Seizure runtime unavailable", "orange")
            return
        try:
            import os
            os.makedirs(SEIZURE_RUNTIME_OUTPUT_DIR, exist_ok=True)
            output_csv = os.path.join(SEIZURE_RUNTIME_OUTPUT_DIR, time.strftime("seizure_runtime_%Y%m%d_%H%M%S.csv"))
            cfg = runtime_config_from_profile(
                self.current_seizure_model_profile,
                runtime_config_path=SEIZURE_RUNTIME_CONFIG_YAML,
            )
            self.seizure_worker = SeizureInferenceWorker(
                input_queue=self.seizure_queue,
                cfg=cfg,
                output_csv=output_csv,
                result_cb=self._handle_seizure_result,
                debug_dir=SEIZURE_RUNTIME_OUTPUT_DIR,
            )
            self.seizure_worker.start()
            if hasattr(self, "lbl_seizure_status"):
                self.lbl_seizure_status.setText(f"Running {cfg.model_mode}: {os.path.basename(output_csv)}")
            if hasattr(self, "lbl_seizure_config"):
                self.lbl_seizure_config.setText(self._seizure_config_text())
            self.update_status(f"Seizure runtime enabled ({cfg.model_mode}): {output_csv}", "green")
        except Exception as exc:
            self.seizure_worker = None
            if hasattr(self, "lbl_seizure_status"):
                self.lbl_seizure_status.setText(f"Start failed: {exc}")
            self.update_status(f"Seizure runtime start failed: {exc}", "orange")

    def _stop_seizure_runtime(self):
        worker = getattr(self, "seizure_worker", None)
        if worker is None:
            return
        try:
            worker.stop()
            if self.seizure_queue is not None:
                self.seizure_queue.put_nowait(None)
            worker.join(timeout=2.0)
        except Exception as exc:
            print(f"[SeizureRuntime] stop failed: {exc}")
        self.seizure_worker = None

    def _handle_seizure_result(self, result):
        prob_text = "nan" if result.probability is None else f"{result.probability:.3f}"
        recent_bad = result.quality.qc_features.get("recent_1s_bad_channels", [])
        recent_state = result.quality.qc_features.get("recent_1s_quality_state", "--")
        msg = (
            f"decision={result.decision} p={prob_text} "
            f"quality={result.quality.quality_state} bad_ch={result.quality.bad_channels} "
            f"recent_1s={recent_state} recent_bad_ch={recent_bad} "
            f"total={result.timings_ms.get('t_total_ms', 0.0):.1f}ms "
            f"e2e={result.timings_ms.get('t_end_to_end_software_ms', result.timings_ms.get('t_total_ms', 0.0)):.1f}ms "
            f"model={result.timings_ms.get('t_model_inference_latency_ms', result.timings_ms.get('t_model_infer_ms', 0.0)):.1f}ms"
        )
        print(f"[SeizureRuntime] {msg}")
        self.seizure_result_signal.emit(result)

    def _update_seizure_widgets(self, result):
        if not hasattr(self, "lbl_seizure_decision"):
            return
        prob = result.probability
        decision = result.decision
        warmup_features = getattr(result.quality, "qc_features", {}) or {}
        if decision == "warming":
            progress = float(warmup_features.get("warmup_progress", result.timings_ms.get("warmup_progress", 0.0)))
            prob_value = int(max(0.0, min(1.0, progress)) * 1000)
        else:
            prob_value = 0 if prob is None else int(max(0.0, min(1.0, float(prob))) * 1000)
        if decision == "positive":
            color = "#B71C1C"
        elif decision == "unreliable":
            color = "#E65100"
        elif decision == "warming":
            color = "#1565C0"
        else:
            color = "#1B5E20"
        self.lbl_seizure_decision.setText(decision)
        self.lbl_seizure_decision.setStyleSheet(f"color: {color}; font-weight: bold; font-family: Consolas; font-size: 28px;")
        if decision == "warming":
            collected = float(warmup_features.get("warmup_collected_s", result.timings_ms.get("warmup_collected_s", 0.0)))
            required = float(warmup_features.get("warmup_required_s", result.timings_ms.get("warmup_required_s", 30.0)))
            remaining = max(0.0, required - collected)
            self.lbl_seizure_prob.setText(f"{collected:.1f}/{required:.0f}s")
            self.lbl_seizure_buffer.setText(f"warmup {remaining:.1f}s left")
        else:
            self.lbl_seizure_prob.setText("--" if prob is None else f"{float(prob):.3f}")
        self.seizure_prob_bar.setValue(prob_value)
        self.lbl_seizure_quality.setText(result.quality.quality_state)
        if hasattr(self, "lbl_seizure_bad_channels"):
            self.lbl_seizure_bad_channels.setText(str(result.quality.bad_channels))
        recent_bad = result.quality.qc_features.get("recent_1s_bad_channels", [])
        recent_state = result.quality.qc_features.get("recent_1s_quality_state", "--")
        self.lbl_seizure_recent_bad.setText(f"{recent_state} {recent_bad}")
        self.lbl_seizure_latency.setText(
            f"{result.timings_ms.get('t_end_to_end_software_ms', result.timings_ms.get('t_total_ms', 0.0)):.1f} ms"
        )
        if decision == "warming":
            self._last_seizure_decision = decision
            return
        self.lbl_seizure_buffer.setText(
            f"{result.window_start_s:.1f}-{result.window_end_s:.1f}s"
        )
        if prob is not None:
            self.seizure_prob_history.append((float(result.window_end_s), float(prob)))
            x0 = self.seizure_prob_history[-1][0]
            recent = [(t, p) for t, p in self.seizure_prob_history if t >= x0 - 50.0]
            self.seizure_prob_history = deque(recent, maxlen=120)
            xs = [t - x0 for t, _ in recent]
            ys = [p for _, p in recent]
            self.seizure_prob_curve.setData(xs, ys)
            self.seizure_prob_plot.setXRange(-50.0, 0.0, padding=0)
            history_tail = ", ".join(f"{p:.3f}" for _, p in list(self.seizure_prob_history)[-8:])
            print(f"[SeizureRuntimeHistory] last_probs=[{history_tail}]")
        self._last_seizure_decision = decision

    def closeEvent(self, event):
    # Stop real-time seizure inference first
        self._stop_seizure_runtime()

    # Stop the recorder next
        self.recorder.stop()

    # Then stop record_thread
        self._record_thread_running = False
        try:
            self.record_queue.put_nowait(None)   # send an end-of-stream signal
        except queue.Full:
            pass

        if hasattr(self, "_record_thread") and self._record_thread is not None:
            self._record_thread.join(timeout=1.0)

        super().closeEvent(event)

