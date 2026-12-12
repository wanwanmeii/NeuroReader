import os
import time 
import threading
import queue
import csv
import h5py
import numpy as np
from eeg_io import RAW_CHANNEL_NAMES, EEG_INDICES, EEG_DISPLAY_NAMES
# ================= [optimized] Dedicated file-writer thread =================
# This class owns all the heavy I/O so the UI and BLE reception never stall
class FileWriterThread(threading.Thread):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.queue = queue.Queue() # thread-safe queue
        self.running = True
        
        # Create the HDF5 file - split storage
        self.h5file = h5py.File(os.path.join(self.folder, "data.h5"), "w")
        # EEG timestamp dataset
        self.eeg_timestamps = self.h5file.create_dataset("eeg_timestamps", (0,), maxshape=(None,), dtype='f8')
        # EEG channel data dataset (8 channels)
        self.eeg_channels = self.h5file.create_dataset("eeg_channels", (0, 8), maxshape=(None, 8), dtype='f8')
        string_type = h5py.string_dtype(encoding="utf-8")
        self.eeg_channels.attrs["channel_names"] = np.asarray(RAW_CHANNEL_NAMES, dtype=string_type)
        self.eeg_channels.attrs["eeg_column_indices_zero_based"] = np.asarray(EEG_INDICES, dtype=np.uint8)
        self.eeg_channels.attrs["eeg_display_names"] = np.asarray(EEG_DISPLAY_NAMES, dtype=string_type)
        self.eeg_channels.attrs["units"] = "microvolts"
        # EEG packet-id dataset
        self.eeg_packet_ids = self.h5file.create_dataset("eeg_packet_ids", (0,), maxshape=(None,), dtype='i4')
        self.imu_dataset = self.h5file.create_dataset("imu", (0, 11), maxshape=(None, 11), dtype='f8')
        # Event marker dataset - stores timestamp and marker type
        self.event_markers = self.h5file.create_dataset("event_markers", (0, 2), maxshape=(None, 2), dtype='f8')
        
    def run(self):
        while self.running or not self.queue.empty():
            try:
                # Blocking get with a timeout so the running flag is re-checked
                item = self.queue.get(timeout=0.5) 
                dtype, data = item
                
                if dtype == 'eeg':
                    # data is a dict with timestamps, channels, packet_ids
                    timestamps = np.array(data['timestamps'])
                    channels = np.array(data['channels'])
                    packet_ids = np.array(data['packet_ids'])
                    
                    # Extend the timestamp dataset
                    current_ts_size = self.eeg_timestamps.shape[0]
                    new_ts_size = current_ts_size + len(timestamps)
                    self.eeg_timestamps.resize((new_ts_size,))
                    self.eeg_timestamps[current_ts_size:] = timestamps
                    
                    # Extend the channel data dataset
                    current_ch_size = self.eeg_channels.shape[0]
                    new_ch_size = current_ch_size + channels.shape[0]
                    self.eeg_channels.resize((new_ch_size, 8))
                    self.eeg_channels[current_ch_size:] = channels
                    
                    # Extend the packet-id dataset
                    current_pid_size = self.eeg_packet_ids.shape[0]
                    new_pid_size = current_pid_size + len(packet_ids)
                    self.eeg_packet_ids.resize((new_pid_size,))
                    self.eeg_packet_ids[current_pid_size:] = packet_ids
                elif dtype == 'imu':
                    # data is a single row (list)
                    data_array = np.array([data])
                    current_size = self.imu_dataset.shape[0]
                    new_size = current_size + 1
                    self.imu_dataset.resize((new_size, 11))
                    self.imu_dataset[current_size:] = data_array
                elif dtype == 'event_marker':
                    # data is [timestamp, marker_type]
                    data_array = np.array([data])
                    current_size = self.event_markers.shape[0]
                    new_size = current_size + 1
                    self.event_markers.resize((new_size, 2))
                    self.event_markers[current_size:] = data_array
                
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Write error: {e}")

    def add_eeg(self, data_dict):
        """Add EEG data; data_dict holds timestamps, channels, packet_ids"""
        if self.running:
            self.queue.put(('eeg', data_dict))

    def add_imu(self, row):
        if self.running:
            self.queue.put(('imu', row))

    def add_event_marker(self, timestamp, marker_type=1.0):
        """Add an event marker; timestamp is the time, marker_type is the marker type"""
        if self.running:
            self.queue.put(('event_marker', [timestamp, marker_type]))

    def stop(self):
        self.running = False
        self.join() # wait for the thread to finish
        self.h5file.close()
