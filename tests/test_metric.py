"""
Comprehensive Unit Tests for Kaggle Soil Grain Size Distribution Metric.
"""

import unittest
import numpy as np
import pandas as pd
import scipy.stats

import sys
import os

# Add src to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.metric import (
    SUPPORT_POINTS,
    COLUMN_NAMES,
    LOG_SUPPORT_POINTS,
    LOG_INTERVALS,
    TOTAL_LOG_RANGE,
    validate_predictions,
    log_weighted_emd,
    competition_metric,
    verify_against_scipy
)


class TestSoilMetric(unittest.TestCase):

    def setUp(self):
        # Standard realistic cumulative curve
        self.sample_true = np.array([
            2.0, 5.0, 12.0, 25.0, 45.0, 65.0, 80.0, 92.0, 98.0, 100.0, 100.0
        ], dtype=np.float64)

        self.sample_pred = np.array([
            3.0, 6.0, 15.0, 30.0, 50.0, 70.0, 85.0, 95.0, 99.0, 100.0, 100.0
        ], dtype=np.float64)

    def test_support_points_and_dimensions(self):
        """Verify 11 support points and logarithmic spacing."""
        self.assertEqual(len(SUPPORT_POINTS), 11)
        self.assertEqual(len(COLUMN_NAMES), 11)
        self.assertEqual(len(LOG_INTERVALS), 10)
        self.assertAlmostEqual(TOTAL_LOG_RANGE, 5.0, places=5)
        # Verify interval widths are approximately 0.5 decades each
        for diff in LOG_INTERVALS:
            self.assertAlmostEqual(diff, 0.5, delta=0.005)

    def test_perfect_prediction_is_zero(self):
        """Verify that perfect prediction results in exactly 0.0."""
        score_single = competition_metric(self.sample_true, self.sample_true)
        self.assertEqual(score_single, 0.0)

        # Batch perfect prediction
        batch_true = np.vstack([self.sample_true, self.sample_true * 0.9 + 10.0])
        batch_true[:, -1] = 100.0
        score_batch = competition_metric(batch_true, batch_true)
        self.assertEqual(score_batch, 0.0)

    def test_scipy_equivalence(self):
        """Verify mathematical equivalence against scipy.stats.wasserstein_distance."""
        our_val, scipy_val, discrepancy = verify_against_scipy(self.sample_true, self.sample_pred)
        self.assertLess(discrepancy, 1e-12, f"Discrepancy {discrepancy} exceeds float tolerance")

        # Test on 10 random valid distribution curves
        np.random.seed(42)
        for _ in range(10):
            p1 = np.sort(np.random.uniform(0, 100, 10))
            p1 = np.append(p1, 100.0)
            p2 = np.sort(np.random.uniform(0, 100, 10))
            p2 = np.append(p2, 100.0)
            our_v, sc_v, diff = verify_against_scipy(p1, p2)
            self.assertLess(diff, 1e-12)

    def test_batch_evaluation(self):
        """Verify batch evaluation against row-by-row iteration."""
        np.random.seed(123)
        N = 25
        y_true_batch = []
        y_pred_batch = []
        for _ in range(N):
            t = np.sort(np.random.uniform(0, 100, 10))
            t = np.append(t, 100.0)
            p = np.sort(np.random.uniform(0, 100, 10))
            p = np.append(p, 100.0)
            y_true_batch.append(t)
            y_pred_batch.append(p)

        y_true_batch = np.array(y_true_batch)
        y_pred_batch = np.array(y_pred_batch)

        # Batch vectorized calculation
        batch_mean = competition_metric(y_true_batch, y_pred_batch, return_mean=True)
        batch_individual = competition_metric(y_true_batch, y_pred_batch, return_mean=False)

        # Row-by-row manual calculation
        manual_scores = [competition_metric(y_true_batch[i], y_pred_batch[i]) for i in range(N)]

        self.assertEqual(len(batch_individual), N)
        np.testing.assert_allclose(batch_individual, manual_scores, rtol=1e-10)
        self.assertAlmostEqual(batch_mean, np.mean(manual_scores), places=10)

    def test_pandas_dataframe_input(self):
        """Verify metric accepts pandas DataFrames with official column names."""
        df_true = pd.DataFrame([self.sample_true], columns=COLUMN_NAMES)
        df_pred = pd.DataFrame([self.sample_pred], columns=COLUMN_NAMES)

        score_df = competition_metric(df_true, df_pred)
        score_np = competition_metric(self.sample_true, self.sample_pred)

        self.assertAlmostEqual(score_df, score_np, places=10)

        # With extra metadata column like sample_id
        df_true_with_id = df_true.copy()
        df_true_with_id.insert(0, 'sample_id', 'SAMPLE_001')
        df_pred_with_id = df_pred.copy()
        df_pred_with_id.insert(0, 'sample_id', 'SAMPLE_001')

        score_with_id = competition_metric(df_true_with_id, df_pred_with_id)
        self.assertAlmostEqual(score_with_id, score_np, places=10)

    def test_symmetry_and_triangle_inequality(self):
        """Verify metric satisfies metric space properties (symmetry & triangle inequality)."""
        d_ab = competition_metric(self.sample_true, self.sample_pred)
        d_ba = competition_metric(self.sample_pred, self.sample_true)
        self.assertAlmostEqual(d_ab, d_ba, places=10, msg="Metric must be symmetric")

        # Third point for triangle inequality
        sample_c = np.array([1.0, 3.0, 8.0, 18.0, 35.0, 55.0, 75.0, 88.0, 95.0, 99.0, 100.0])
        d_ac = competition_metric(self.sample_true, sample_c)
        d_cb = competition_metric(sample_c, self.sample_pred)

        self.assertLessEqual(d_ab, d_ac + d_cb + 1e-10, "Triangle inequality must hold: d(A,B) <= d(A,C) + d(C,B)")

    def test_input_validation_errors(self):
        """Verify input validation catches malformed inputs."""
        # Wrong column count
        with self.assertRaises(ValueError):
            competition_metric(np.zeros(10), np.zeros(10))

        # NaNs
        bad_nan = self.sample_true.copy()
        bad_nan[3] = np.nan
        with self.assertRaises(ValueError):
            competition_metric(bad_nan, self.sample_pred)

        # Values > 100
        bad_over = self.sample_true.copy()
        bad_over[4] = 105.0
        with self.assertRaises(ValueError):
            competition_metric(bad_over, self.sample_pred)

        # Values < 0
        bad_under = self.sample_true.copy()
        bad_under[1] = -5.0
        with self.assertRaises(ValueError):
            competition_metric(bad_under, self.sample_pred)


if __name__ == "__main__":
    unittest.main()
