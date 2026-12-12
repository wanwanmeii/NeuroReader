# ble_backend.py
import asyncio
import time
import queue
from collections import deque

import numpy as np
from bleak import BleakScanner, BleakClient

from config import DEVICE_NAME, RX_UUID, TX_UUID, IMU_UUID, SCALE_FACTOR

# EEG packet format constants
EEG_FRAMES_PER_PACKET = 9
EEG_FRAME_BYTES = 24
EEG_HEADER_BYTES = 5   # 0xA0 + packet_id + 3-byte timestamp
EEG_CRC_BYTES = 1
EEG_TAIL_BYTES = 1

EEG_PACKET_LEN = (
    EEG_HEADER_BYTES
    + EEG_FRAMES_PER_PACKET * EEG_FRAME_BYTES
    + EEG_CRC_BYTES
    + EEG_TAIL_BYTES
)

EEG_CRC_INDEX = EEG_PACKET_LEN - 2
EEG_TAIL_INDEX = EEG_PACKET_LEN - 1


class BLEWorker:
    def __init__(
        self,
        display_queue,
        record_queue,
        status_cb,
        stats_cb,
        imu_cb,
        acq_state_cb,
        recording_timestamp_cb=None,
        ready_cb=None,
        seizure_queue=None
    ):
        self.client = None
        self.display_queue = display_queue
        self.record_queue = record_queue
        self.seizure_queue = seizure_queue

        self.status_cb = status_cb
        self.stats_cb = stats_cb
        self.imu_cb = imu_cb
        self.acq_state_cb = acq_state_cb
        self.recording_timestamp_cb = recording_timestamp_cb
        self.ready_cb = ready_cb

        # Connection start time
        self.connection_start = None

        self.is_running = False
        self._disconnect_reported = False
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True
        if self.client and self.client.is_connected:
            # Disconnect
            asyncio.create_task(self.client.disconnect())

        # ===== EEG stats =====
        self.last_packet_id = -1
        self.start_time = None

        # Here total_samples means "number of valid samples actually received"
        self.total_samples = 0
        self.lost_samples = 0

        # 5-second window stats: stores (timestamp, total_samples, lost_samples)
        self.packet_history = deque()

        # ===== Debug / timing =====
        self.last_eeg_notify_ts = None
        self.last_imu_notify_ts = None
        self.bad_eeg_len_count = 0
        self.bad_imu_len_count = 0
        self.record_queue_drop_count = 0
        self.seizure_queue_drop_count = 0
        
        # Recording timestamp tracking
        self.is_recording = False
        self.recording_start_timestamp = None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    async def run(self):
        # Make sure the runtime state is initialized
        self._reset_runtime_state()

        self.status_cb("Searching for device...", "yellow")

        try:
            device = await BleakScanner.find_device_by_filter(
                lambda d, ad: (ad.local_name == DEVICE_NAME if ad.local_name else False),
                timeout=15.0
            )

            if not device:
                self.status_cb("Device not found", "red")
                return

            self._disconnect_reported = False

            async with BleakClient(device) as client:
                self.client = client

                if hasattr(client, "set_disconnected_callback"):
                    client.set_disconnected_callback(self._handle_disconnect)

                print("[BLE] ✓ Connected")

                # Record the connection start time
                self.connection_start = time.perf_counter()

                # No manual set_mtu; Bleak / the OS negotiates it
                print("[BLE] === Connection info ===")
                try:
                    backend = getattr(client, "backend_id", "unknown")
                    print(f"[BLE] backend = {backend}")
                except Exception:
                    pass

                try:
                    mtu = getattr(client, "mtu_size", None)
                    print(f"[BLE] mtu_size = {mtu}")
                except Exception as e:
                    print(f"[BLE] Failed to read mtu_size: {e}")

                print("[BLE] === Starting notify ===")

                await client.start_notify(TX_UUID, self.notification_handler)
                print("[BLE] ✓ TX (EEG) notify started")

                try:
                    await client.start_notify(IMU_UUID, self.imu_notify_handler)
                    print("[BLE] ✓ IMU notify started")
                except Exception as e:
                    print(f"[BLE] ⚠ Failed to start IMU notify: {e}")

                print("[BLE] ✓✓✓ All notifies ready")
                print("[BLE] 💡 Now click 'Start Acquisition' in the GUI to begin acquisition")

                self.is_running = True
                self.status_cb("Connected (Ready)", "green")

                if self.ready_cb:
                    self.ready_cb()

                while self.is_running and client.is_connected and not self._stop_requested:
                    await asyncio.sleep(0.1)

        except Exception as e:
            print(f"[BLE] ❌ Connection error: {repr(e)}")
            self.status_cb(f"Disconnected: {str(e)}", "red")
            self.is_running = False

        finally:
            if self.acq_state_cb:
                self.acq_state_cb(False)

            self._reset_runtime_state()
            self.client = None
            self.is_running = False

    def _handle_disconnect(self, _client):
        if self._disconnect_reported:
            return
        self._disconnect_reported = True

        self.status_cb("BLE disconnected", "red")
        self.is_running = False

        if self.acq_state_cb:
            self.acq_state_cb(False)

    def _reset_runtime_state(self):
        self.last_packet_id = -1
        self.start_time = None
        self.total_samples = 0
        self.lost_samples = 0
        if hasattr(self, 'packet_history'):
            self.packet_history.clear()
        else:
            self.packet_history = deque()

        self.last_eeg_notify_ts = None
        self.last_imu_notify_ts = None
        self.bad_eeg_len_count = 0
        self.bad_imu_len_count = 0
        self.record_queue_drop_count = 0
        self.seizure_queue_drop_count = 0
        self._disconnect_reported = False

    # ------------------------------------------------------------------
    # IMU notify
    # ------------------------------------------------------------------
    def imu_notify_handler(self, sender, data):
        """
        IMU packet format:
            len = 13 bytes
            data[0] = 0xAA
            then 6 x int16:
                ax, ay, az, gx, gy, gz
        
        Register response format:
            len = 3 bytes
            data[0] = 0xFF
            data[1] = register address
            data[2] = register value
        """
        # Initialize attributes if they do not exist
        if not hasattr(self, 'last_imu_notify_ts'):
            self.last_imu_notify_ts = None
        if not hasattr(self, 'bad_imu_len_count'):
            self.bad_imu_len_count = 0

        now = time.perf_counter()
        if self.last_imu_notify_ts is not None:
            dt_ms = (now - self.last_imu_notify_ts) * 1000.0
        else:
            dt_ms = 0.0
        self.last_imu_notify_ts = now

        if not data:
            return

        if len(data) == 3 and data[0] == 0xFF:
            # Register response
            reg_addr = data[1]
            reg_value = data[2]
            print(f"[REG READ] Addr=0x{reg_addr:02X}, Value=0x{reg_value:02X}")
            return

        if len(data) != 13:
            self.bad_imu_len_count += 1
            got_len = len(data)
            print(
                f"[IMU RX] bad len={got_len} dt={dt_ms:.1f}ms "
                f"bad_count={self.bad_imu_len_count}"
            )
            return

        if data[0] != 0xAA:
            print(f"[IMU RX] bad header=0x{data[0]:02X}")
            return

        ax = int.from_bytes(data[1:3], "little", signed=True)
        ay = int.from_bytes(data[3:5], "little", signed=True)
        az = int.from_bytes(data[5:7], "little", signed=True)

        gx = int.from_bytes(data[7:9], "little", signed=True)
        gy = int.from_bytes(data[9:11], "little", signed=True)
        gz = int.from_bytes(data[11:13], "little", signed=True)

        # Uncomment to observe the real IMU arrival period
        # if self.bad_imu_len_count == 0 and dt_ms > 0 and int(now) % 5 == 0:
        #     print(f"[IMU RX] dt ~ {dt_ms:.1f} ms")

        if self.imu_cb:
            self.imu_cb(ax, ay, az, gx, gy, gz)

    # ------------------------------------------------------------------
    # EEG notify
    # ------------------------------------------------------------------
    def notification_handler(self, sender, data):
        """
        EEG packet format (strict 244-byte mode):
            byte 0   : 0xA0
            byte 1   : packet id
            byte 2~241 : 10 frames * 8 channels * 3 bytes = 240 bytes
            byte 242 : checksum = sum(data[:242]) & 0xFF
            byte 243 : 0xC0
        """
        # Initialize attributes if they do not exist
        if not hasattr(self, 'last_eeg_notify_ts'):
            self.last_eeg_notify_ts = None
        if not hasattr(self, 'last_packet_id'):
            self.last_packet_id = -1
        if not hasattr(self, 'start_time'):
            self.start_time = None
        if not hasattr(self, 'total_samples'):
            self.total_samples = 0
        if not hasattr(self, 'lost_samples'):
            self.lost_samples = 0
        if not hasattr(self, 'packet_history'):
            self.packet_history = deque()
        if not hasattr(self, 'bad_eeg_len_count'):
            self.bad_eeg_len_count = 0
        if not hasattr(self, 'record_queue_drop_count'):
            self.record_queue_drop_count = 0

        now = time.perf_counter()
        if self.last_eeg_notify_ts is not None:
            dt_ms = (now - self.last_eeg_notify_ts) * 1000.0
        else:
            dt_ms = 0.0
        self.last_eeg_notify_ts = now

        if not data:
            print("[EEG RX] ❌ Received empty data")
            return

        if len(data) != EEG_PACKET_LEN:
            self.bad_eeg_len_count += 1
            print(
                f"[EEG RX] bad len={len(data)} dt={dt_ms:.1f}ms "
                f"bad_count={self.bad_eeg_len_count}"
            )
            print("[EEG RX] Possible cause: link MTU / fragmentation / firmware payload format mismatch")
            return

        if data[0] != 0xA0:
            print(f"[EEG RX] ❌ Bad header: 0x{data[0]:02X} ≠ 0xA0")
            return

        if data[EEG_TAIL_INDEX] != 0xC0:
            print(f"[EEG RX] ❌ Bad tail: 0x{data[EEG_TAIL_INDEX]:02X} ≠ 0xC0")
            return

        checksum = sum(data[:EEG_CRC_INDEX]) & 0xFF
        if checksum != data[EEG_CRC_INDEX]:
            print(
                f"[EEG RX] ❌ CRC error: expected 0x{data[EEG_CRC_INDEX]:02X} "
                f"got 0x{checksum:02X}"
            )
            return

        pkt_id = data[1]

        if self.last_packet_id == -1:
            self.start_time = time.perf_counter()
            self.total_samples = 0
            self.lost_samples = 0
            self.packet_history.clear()
            print(f"[EEG RX] ✓ First valid packet ID={pkt_id}")
        else:
            diff = (pkt_id - self.last_packet_id) % 256

            if diff == 0:
                print(f"[EEG RX] ⚠ Duplicate packet: ID={pkt_id}")
                return

            if diff > 1:
                missed_packets = diff - 1
                missed_samples = missed_packets * EEG_FRAMES_PER_PACKET
                self.lost_samples += missed_samples
                print(
                    f"[EEG RX] ⚠ Packet loss: {self.last_packet_id} -> {pkt_id} "
                    f"({missed_packets} packets / {missed_samples} samples missing)"
                )

        self.last_packet_id = pkt_id
        self.total_samples += EEG_FRAMES_PER_PACKET

        # Window stats
        self.packet_history.append((now, self.total_samples, self.lost_samples))
        while self.packet_history and (now - self.packet_history[0][0] > 5.0):
            self.packet_history.popleft()

        # Low-rate log of the EEG packet arrival interval
        if self.total_samples % 100 == 0:
            print(f"[EEG RX] notify dt ~ {dt_ms:.1f} ms")

        # Refresh stats every 90 samples (9 frames x 10)
        if self.total_samples % (EEG_FRAMES_PER_PACKET * 10) == 0 and self.start_time is not None:
            elapsed = max(now - self.start_time, 1e-6)

            # Valid sample rate actually received
            fps = self.total_samples / elapsed

            # Overall loss rate from "received + lost"
            total_expected = self.total_samples + self.lost_samples
            if total_expected > 0:
                loss_rate = (self.lost_samples / total_expected) * 100.0
            else:
                loss_rate = 0.0

            # 5 s windowed stats
            window_loss = 0.0
            window_fps = 0.0
            if len(self.packet_history) >= 2:
                oldest_t, oldest_recv, oldest_lost = self.packet_history[0]
                newest_t, newest_recv, newest_lost = self.packet_history[-1]

                dt_window = max(newest_t - oldest_t, 1e-6)
                recv_window = max(newest_recv - oldest_recv, 0)
                lost_window = max(newest_lost - oldest_lost, 0)
                expected_window = recv_window + lost_window

                window_fps = recv_window / dt_window
                if expected_window > 0:
                    window_loss = (lost_window / expected_window) * 100.0

            status_msg = (
                f"[BLE STATS] loss={loss_rate:.1f}% "
                f"recv_rate={fps:.0f}Hz "
                f"window_loss={window_loss:.1f}% "
                f"window_rate={window_fps:.0f}Hz"
            )
            print(status_msg)
            self.stats_cb(loss_rate, fps, window_loss, window_fps)

        # ------------------------------------------------------------------
        # decode 9 EEG frames with timestamp
        # ------------------------------------------------------------------
        # Parse the firmware timestamp (3 bytes, big-endian, milliseconds)
        firmware_ts_ms = (data[2] << 16) | (data[3] << 8) | data[4]
        packet_time = firmware_ts_ms / 1000.0  # convert to seconds as the packet base time
        
        # If recording and this is the first packet, latch the timestamp
        if self.is_recording and self.recording_start_timestamp is None:
            self.recording_start_timestamp = packet_time
            if self.recording_timestamp_cb:
                self.recording_timestamp_cb(packet_time)
        
        dt = 1.0 / 1000.0  # sample interval (1000 Hz)
        
        frames = []
        sample_times = []
        idx = 5  # skip header(1) + packet id(1) + timestamp(3); data starts here

        for i in range(EEG_FRAMES_PER_PACKET):
            frame = []
            for _ in range(8):
                val = (data[idx] << 16) | (data[idx + 1] << 8) | data[idx + 2]
                if val & 0x800000:
                    val -= 0x1000000
                frame.append(val * SCALE_FACTOR)
                idx += 3
            frames.append(frame)
            # Exact sample time from the firmware timestamp + frame offset
            sample_time = packet_time - (EEG_FRAMES_PER_PACKET - 1 - i) * dt
            sample_times.append(sample_time)

        # Display chain: list[(8,)] goes straight into the deque
        self.display_queue.extend(frames)

        # Record / inference chain: chunk shape = (8, n_samples), times shape = (n_samples,)
        chunk = np.asarray(frames, dtype=np.float32).T
        times = np.asarray(sample_times, dtype=np.float64)
        if self.record_queue is not None:
            try:
                self.record_queue.put_nowait((chunk, times, pkt_id))
            except queue.Full:
                self.record_queue_drop_count += 1
                if self.record_queue_drop_count % 10 == 0:
                    print(
                        f"[EEG RX] ⚠ record_queue full, dropped "
                        f"{self.record_queue_drop_count} recording chunks so far"
                    )

        if self.seizure_queue is not None:
            try:
                self.seizure_queue.put_nowait({"chunk": chunk, "times": times, "packet_id": pkt_id, "received_perf_counter": now})
            except queue.Full:
                self.seizure_queue_drop_count += 1
                try:
                    self.seizure_queue.get_nowait()
                    self.seizure_queue.put_nowait({"chunk": chunk, "times": times, "packet_id": pkt_id, "received_perf_counter": now})
                except Exception:
                    pass
                if self.seizure_queue_drop_count % 100 == 0:
                    print(f"[EEG RX] ⚠ seizure_queue full, dropped {self.seizure_queue_drop_count} inference chunks so far")

    # ------------------------------------------------------------------
    # command write
    # ------------------------------------------------------------------
    async def send_command(self, cmd):
        if self.client and self.client.is_connected:
            try:
                await self.client.write_gatt_char(RX_UUID, cmd, response=True)
                print(f"Sent: {cmd}")

                if cmd == b"b" and self.acq_state_cb:
                    self.acq_state_cb(True)
                elif cmd == b"s" and self.acq_state_cb:
                    self.acq_state_cb(False)

            except Exception as e:
                print(f"Send Error: {e}")

    async def read_register(self):
        """Send the read-register command; the reply arrives through IMU notify"""
        await self.send_command(b"r")
