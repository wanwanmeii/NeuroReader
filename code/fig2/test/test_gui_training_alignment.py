"""Numerical contract between the training window builder and GUI raw-H5 input."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gui_live"))

from seizure_runtime.config import SeizureRuntimeConfig, runtime_config_from_profile, runtime_config_to_record
from seizure_runtime.preprocessing import build_model_input_per_window
from seizure_runtime.ring_buffer import TimeAwareRingBuffer
from utils.dataset import normalize_windows, resample_windows


class TrainingAlignmentTests(unittest.TestCase):
    def test_accepted_deployment_keeps_fast_shared_context(self):
        cfg = runtime_config_from_profile(device="cpu", warmup_on_start=False)
        self.assertEqual(cfg.regularization_mode, "incremental_ring")
        self.assertEqual(cfg.threshold_on, 0.85)
        self.assertEqual(cfg.threshold_off, 0.85)
        self.assertEqual(runtime_config_to_record(cfg)["raw_buffer_capacity_seconds"], 35.0)

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "reference_training_builder", ROOT / "pseudo_online/build_pseudo_online_window_dataset.py")
        cls.builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.builder)
        rng = np.random.default_rng(109)
        t = np.arange(0.0, 65.0, 0.001)
        x = np.stack([10 * np.sin(2 * np.pi * (3 + ch) * t) +
                      2 * np.sin(2 * np.pi * 0.07 * t) + rng.normal(0, 0.2, len(t))
                      for ch in range(8)], axis=1).astype(np.float32)
        cls.times, cls.values = t + 15.609, x
        cls.cfg = SeizureRuntimeConfig(regularization_mode="training_per_window")

    def reference(self, t, x, end):
        relative = t - self.times[0]
        available = relative <= end
        relative, x = relative[available], x[available]
        relative, first = np.unique(relative, return_index=True)
        x = x[first]
        windows = []
        for window_end in np.arange(end - 26.0, end + 0.1, 1.0):
            windows.append(self.builder.build_one_window(
                relative, x, 1000.0, "rolling_filtfilt", "base50",
                30.0, 4.0, window_end))
        return normalize_windows(resample_windows(np.stack(windows), 500.0, 256.0), "epoch_robust")

    def check_reference(self, end, irregular=False):
        t, x = self.times.copy(), self.values.copy()
        if irregular:
            keep = ~((t > 43.1) & (t < 43.13))
            t, x = t[keep], x[keep]
            t = np.insert(t, 1000, t[999])
            x = np.insert(x, 1000, np.full(8, 999.0), axis=0)
        expected = self.reference(t, x, end)
        actual, _, _, _ = build_model_input_per_window(t, x, self.cfg, self.times[0] + end, self.times[0])
        self.assertEqual(actual.shape, (1, 27, 1024, 7))
        np.testing.assert_allclose(actual[0], expected, rtol=2e-5, atol=2e-6)

    def test_steady_context_matches_independent_training_calls(self):
        self.check_reference(60.0)

    def test_startup_short_filter_contexts_match(self):
        self.check_reference(30.0)

    def test_irregular_times_and_duplicates_match(self):
        self.check_reference(60.0, irregular=True)

    def test_future_arrivals_cannot_change_past_inputs(self):
        t, x = self.times, self.values.copy()
        before, _, _, _ = build_model_input_per_window(t, x, self.cfg, t[0] + 60.0, t[0])
        x[t > t[0] + 60.0] = 1e7
        after, _, _, _ = build_model_input_per_window(t, x, self.cfg, t[0] + 60.0, t[0])
        np.testing.assert_array_equal(before, after)

    def test_first_duplicate_policy_preserves_training_choice(self):
        buffer = TimeAwareRingBuffer(61.0, expected_channels=2, duplicate_policy="first")
        buffer.append(np.array([[1, 2], [3, 4], [5, 6]], np.float32), np.array([0.0, 1.0, 2.0]))
        buffer.append(np.array([[99, 99], [7, 8], [9, 10]], np.float32), np.array([2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(buffer.values, [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])


if __name__ == "__main__":
    unittest.main()
