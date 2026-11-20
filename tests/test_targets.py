"""
Unit Tests for Target Representation Engineering (src/targets.py).
"""

import unittest
import numpy as np
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.targets import (
    COLUMN_NAMES,
    validate_cumulative,
    validate_bins,
    cumulative_to_bins,
    bins_to_cumulative,
    project_to_simplex,
    enforce_cumulative_monotonicity,
    bins_to_alr,
    alr_to_bins,
    bins_to_clr,
    clr_to_bins
)


class TestTargetEngineering(unittest.TestCase):

    def setUp(self):
        # Valid test cumulative curve
        self.cum_single = np.array([
            2.0, 5.0, 12.0, 25.0, 45.0, 65.0, 80.0, 92.0, 98.0, 100.0, 100.0
        ], dtype=np.float64)

        # Expected bins
        self.expected_bins = np.array([
            2.0, 3.0, 7.0, 13.0, 20.0, 20.0, 15.0, 12.0, 6.0, 2.0, 0.0
        ], dtype=np.float64)

    def test_cumulative_validation(self):
        """Test validation of cumulative curves."""
        # Valid should pass
        res = validate_cumulative(self.cum_single)
        self.assertEqual(res.shape, (1, 11))

        # Monotonicity violation
        bad_mono = self.cum_single.copy()
        bad_mono[4] = 20.0  # was 45.0, preceded by 25.0 -> violation!
        with self.assertRaises(ValueError):
            validate_cumulative(bad_mono)

        # Endpoint violation
        bad_end = self.cum_single.copy()
        bad_end[-1] = 98.0
        with self.assertRaises(ValueError):
            validate_cumulative(bad_end)

        # Bound violation
        bad_bound = self.cum_single.copy()
        bad_bound[0] = -1.0
        with self.assertRaises(ValueError):
            validate_cumulative(bad_bound)

    def test_bins_validation(self):
        """Test validation of bin representations."""
        # Valid should pass
        res = validate_bins(self.expected_bins)
        self.assertEqual(res.shape, (1, 11))

        # Negative bin violation
        bad_neg = self.expected_bins.copy()
        bad_neg[2] = -0.5
        with self.assertRaises(ValueError):
            validate_bins(bad_neg)

        # Sum != 100 violation
        bad_sum = self.expected_bins.copy()
        bad_sum[0] += 5.0
        with self.assertRaises(ValueError):
            validate_bins(bad_sum)

    def test_bidirectional_conversion(self):
        """Test cumulative_to_bins and bins_to_cumulative invertibility."""
        # 1. cumulative -> bins
        computed_bins = cumulative_to_bins(self.cum_single)
        np.testing.assert_allclose(computed_bins, self.expected_bins, atol=1e-6)
        validate_bins(computed_bins)

        # 2. bins -> cumulative
        reconstructed_cum = bins_to_cumulative(computed_bins)
        np.testing.assert_allclose(reconstructed_cum, self.cum_single, atol=1e-6)
        validate_cumulative(reconstructed_cum)

    def test_batch_conversion(self):
        """Test batch conversion with 2D arrays."""
        batch_cum = np.array([
            [1.0, 3.0, 8.0, 15.0, 30.0, 50.0, 70.0, 85.0, 95.0, 100.0, 100.0],
            [0.0, 0.0, 2.0, 10.0, 25.0, 45.0, 65.0, 85.0, 95.0, 99.0, 100.0],
            [10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 100.0, 100.0, 100.0]
        ])

        bins = cumulative_to_bins(batch_cum)
        self.assertEqual(bins.shape, (3, 11))
        validate_bins(bins)

        recon = bins_to_cumulative(bins)
        self.assertEqual(recon.shape, (3, 11))
        np.testing.assert_allclose(recon, batch_cum, atol=1e-6)
        validate_cumulative(recon)

    def test_project_to_simplex(self):
        """Test projecting unconstrained predictions to valid bins."""
        raw_logits = np.array([-2.0, 0.5, 3.2, -1.0, 4.0, 2.1, 0.0, -0.5, 1.2, 0.8, -3.0])
        bins_softmax = project_to_simplex(raw_logits, method="softmax_scale")

        validate_bins(bins_softmax)
        self.assertTrue(np.all(bins_softmax >= 0.0))
        self.assertAlmostEqual(np.sum(bins_softmax), 100.0, places=5)

        # ReLu normalizer
        bins_relu = project_to_simplex(raw_logits, method="relu_normalize")
        validate_bins(bins_relu)
        self.assertTrue(np.all(bins_relu >= 0.0))
        self.assertAlmostEqual(np.sum(bins_relu), 100.0, places=5)

    def test_enforce_monotonicity(self):
        """Test repairing non-monotonic predictions."""
        non_monotonic = np.array([5.0, 4.0, 12.0, 10.0, 35.0, 30.0, 70.0, 65.0, 90.0, 88.0, 95.0])
        repaired = enforce_cumulative_monotonicity(non_monotonic)

        validate_cumulative(repaired)
        self.assertEqual(repaired[-1], 100.0)
        self.assertTrue(np.all(np.diff(repaired) >= 0.0))

    def test_coda_transforms(self):
        """Test Compositional ALR and CLR forward and inverse transforms."""
        bins = self.expected_bins.copy()

        # ALR invertibility
        alr = bins_to_alr(bins, eps=1e-3)
        self.assertEqual(len(alr), 10)
        recon_alr = alr_to_bins(alr)
        validate_bins(recon_alr)
        np.testing.assert_allclose(recon_alr, bins, atol=0.5)

        # CLR invertibility
        clr = bins_to_clr(bins, eps=1e-3)
        self.assertEqual(len(clr), 11)
        self.assertAlmostEqual(np.sum(clr), 0.0, places=5)
        recon_clr = clr_to_bins(clr)
        validate_bins(recon_clr)
        np.testing.assert_allclose(recon_clr, bins, atol=0.5)


if __name__ == "__main__":
    unittest.main()
