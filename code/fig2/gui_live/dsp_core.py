# dsp_core.py
import numpy as np
from scipy import signal

class SignalProcessor:
    def __init__(self, fs=1000, channels=8):
        self.fs = fs
        self.channels = channels
        # filters
        self.notch_b, self.notch_a = signal.iirnotch(50.0, 30.0, fs)
        self.bp_b, self.bp_a = signal.butter(4, [0.5, 50.0], btype='bandpass', fs=fs)
        self.reset_states()

    def reset_states(self, initial=None):
        notch_zi = signal.lfilter_zi(self.notch_b, self.notch_a)
        bp_zi = signal.lfilter_zi(self.bp_b, self.bp_a)
        self.notch_states = np.tile(notch_zi, (self.channels, 1))
        self.bp_states = np.tile(bp_zi, (self.channels, 1))
        if initial is not None:
            initial = np.asarray(initial, dtype=np.float64).reshape(-1)
            if initial.size < self.channels:
                raise ValueError(f"initial must contain at least {self.channels} values")
            self.notch_states *= initial[:self.channels, None]
            self.bp_states *= initial[:self.channels, None]

    def process_chunk(self, chunk, use_notch=True, use_bandpass=True):
        # chunk shape: (channels, samples)
        if chunk.size == 0:
            return chunk
        filtered = chunk.copy()
        if use_notch:
            for ch in range(self.channels):
                filtered[ch], self.notch_states[ch] = signal.lfilter(self.notch_b, self.notch_a, filtered[ch], zi=self.notch_states[ch])
        if use_bandpass:
            for ch in range(self.channels):
                filtered[ch], self.bp_states[ch] = signal.lfilter(self.bp_b, self.bp_a, filtered[ch], zi=self.bp_states[ch])
        return filtered
    
