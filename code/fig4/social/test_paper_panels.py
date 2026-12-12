"""Focused regression tests for social publication rendering."""

from __future__ import annotations

import unittest

import matplotlib.pyplot as plt
import numpy as np

import paper_panels as panels


class PaperPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = panels.load_data()

    def tearDown(self):
        plt.close("all")

    def test_histogram_keeps_full_sample_denominator(self):
        edges, density = panels.density_values(np.array([0.1, 0.2, 9.0]))
        self.assertAlmostEqual(float(np.sum(density * np.diff(edges))), 2 / 3)

    def test_matrix_uses_channel_names_not_row_order(self):
        stats = self.data["social_stats"]
        first, lookup, limit = panels.matrix_arrays(stats)
        second, shuffled_lookup, shuffled_limit = panels.matrix_arrays(stats.sample(frac=1, random_state=14))
        np.testing.assert_equal(first, second)
        self.assertEqual(lookup, shuffled_lookup)
        self.assertEqual(limit, shuffled_limit)
        self.assertEqual(len(lookup), 15)
        self.assertEqual(sum(p < 0.05 for p, q in lookup.values()), 3)
        self.assertEqual(sum(q < 0.05 for p, q in lookup.values()), 0)

    def test_matrix_labels_and_stars(self):
        fig, ax = plt.subplots()
        panels.draw_social_matrix(ax, self.data["social_stats"])
        self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()], list(panels.DISPLAY.values()))
        self.assertEqual(len(ax.texts), 6)
        for star in ax.texts:
            self.assertEqual(star.get_fontsize(), 17.0)
            self.assertEqual(star.get_horizontalalignment(), "center")
            self.assertEqual(star.get_verticalalignment(), "center")

    def test_scale_bar_is_ten_centimeters(self):
        fig, ax = plt.subplots()
        panels.draw_social_tracks(ax, self.data)
        bar = ax.lines[-1]
        length = np.diff(bar.get_xdata())[0] * np.diff(ax.get_xlim())[0]
        self.assertAlmostEqual(float(length), 10.0)

    def test_text_free_variant_retains_numbers_only(self):
        fig, ax = plt.subplots()
        panels.draw_social_matrix(ax, self.data["social_stats"])
        fig.canvas.draw()
        panels.remove_all_but_numeric_ticks(fig)
        self.assertFalse(ax.texts)
        self.assertTrue(all(not label.get_text() for label in ax.get_xticklabels()))

    def test_star_colors(self):
        self.assertEqual(panels.significance_color(0.001, 0.01), panels.FDR_ORANGE)
        self.assertEqual(panels.significance_color(0.01, 0.10), "#222222")
        self.assertIsNone(panels.significance_color(0.10, 0.20))


if __name__ == "__main__":
    unittest.main()
