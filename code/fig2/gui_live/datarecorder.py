import time
import os
import threading
import queue
import csv
import numpy as np
import pyqtgraph as pg
from config import ACC_SCALE_G, GYRO_SCALE_DPS
from file_writer import FileWriterThread


# ================= [optimized] Data recording manager =================
# Now delegates to FileWriterThread
class DataRecorder:
    def __init__(self, eeg_rate, imu_rate, base_dir="recordings"):
        self.eeg_rate = eeg_rate
        self.imu_rate = imu_rate
        self.base_dir = base_dir
        self.writer_thread = None # thread handle
        self.eeg_index = 0
        self.imu_index = 0
        self.active = False
        self.folder = None

    def start(self):
        if self.active:
            return self.folder
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.folder = os.path.join(self.base_dir, timestamp)
        os.makedirs(self.folder, exist_ok=True)
        
        # Start the writer thread
        self.writer_thread = FileWriterThread(self.folder)
        self.writer_thread.start()
        
        self.eeg_index = 0
        self.imu_index = 0
        self.active = True
        return self.folder

    def start_with_name(self, folder_name):
        """Start recording with the given folder name"""
        if self.active:
            return self.folder
        self.folder = os.path.join(self.base_dir, folder_name)
        os.makedirs(self.folder, exist_ok=True)
        
        # Start the writer thread
        self.writer_thread = FileWriterThread(self.folder)
        self.writer_thread.start()
        
        self.eeg_index = 0
        self.imu_index = 0
        self.active = True
        return self.folder

    def stop(self):
        if not self.active:
            return self.folder

        self.active = False
        folder = self.folder

        if self.writer_thread is not None:
            self.writer_thread.stop()
            self.writer_thread = None

        return folder

    def record_eeg(self, chunk, times=None, packet_id=None):
        if not self.active or self.writer_thread is None:
            return
        if chunk.size == 0:
            return
            
        # Split storage: timestamps, channel data, packet ids
        samples = chunk.shape[1]
        timestamps = []
        channels_data = []
        packet_ids = []
        
        for col in range(samples):
            if times is not None:
                t = times[col]  # use the actual timestamp
            else:
                t = self.eeg_index / float(self.eeg_rate)  # fall back to index-derived time
            
            timestamps.append(t)
            # Preserve BLE/raw H5 order: Ch1, V1, S1, M1, M2, S2, V2, Ch8.
            channels_data.append([float(chunk[ch, col]) for ch in range(8)])
            packet_ids.append(packet_id if packet_id is not None else 0)
            
            self.eeg_index += 1
        
        # Send the split arrays to the writer thread
        data_dict = {
            'timestamps': timestamps,
            'channels': channels_data,
            'packet_ids': packet_ids
        }
        self.writer_thread.add_eeg(data_dict)

    def record_imu(self, acc_g, gyro_dps, orientation):
        if not self.active or self.writer_thread is None:
            return
        t = self.imu_index / float(self.imu_rate)
        row = [self.imu_index, t]
        row.extend(float(v) for v in acc_g)
        row.extend(float(v) for v in gyro_dps)
        row.extend(float(v) for v in orientation)
        
        # Send to the writer thread
        self.writer_thread.add_imu(row)
        self.imu_index += 1

    def record_event_marker(self, marker_type=1.0):
        """Record an event marker using the current timestamp"""
        if not self.active or self.writer_thread is None:
            return
        timestamp = time.time()  # use the current system time
        self.writer_thread.add_event_marker(timestamp, marker_type)
