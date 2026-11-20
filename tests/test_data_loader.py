"""
Unit Tests for Data Loader and Catalog (src/data_loader.py).
"""

import unittest
import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import (
    build_image_catalog,
    build_sample_catalog,
    load_image,
    CAMERA_PROFILES,
    TARGET_COLUMNS
)


class TestDataLoader(unittest.TestCase):

    def test_image_catalog_counts(self):
        """Verify total image counts and split partitions."""
        df = build_image_catalog()
        self.assertEqual(len(df), 162)
        self.assertEqual(len(df[df['split'] == 'train']), 127)
        self.assertEqual(len(df[df['split'] == 'test']), 35)

    def test_sample_mapping(self):
        """Verify 100% of images map to non-null sample_ids."""
        df = build_image_catalog()
        self.assertFalse(df['sample_id'].isna().any())
        train_samples = df[df['split'] == 'train']['sample_id'].unique()
        test_samples = df[df['split'] == 'test']['sample_id'].unique()
        self.assertEqual(len(train_samples), 24)
        self.assertEqual(len(test_samples), 10)

    def test_folds_assigned(self):
        """Verify all train samples have valid fold indices 0..3."""
        df = build_image_catalog()
        train_folds = df[df['split'] == 'train']['fold'].unique()
        self.assertEqual(sorted(list(train_folds)), [0, 1, 2, 3])

    def test_sample_catalog_aggregation(self):
        """Verify sample catalog aggregates photos accurately."""
        sample_df = build_sample_catalog()
        self.assertEqual(len(sample_df), 34)  # 24 train + 10 test
        self.assertEqual(sample_df['num_images'].sum(), 162)

    def test_effective_ppm_presence(self):
        """Verify effective PPM is assigned and > 0."""
        df = build_image_catalog()
        self.assertTrue((df['effective_ppm'] > 0).all())
        # Check Motorola and Samsung effective ppm ~ 4.56
        moto_ppm = df[df['phone'] == 'Motorola Edge']['effective_ppm'].iloc[0]
        samsung_ppm = df[df['phone'] == 'Samsung A52']['effective_ppm'].iloc[0]
        self.assertAlmostEqual(moto_ppm, 4.597, delta=0.01)
        self.assertAlmostEqual(samsung_ppm, 4.555, delta=0.01)

    def test_lazy_image_loading(self):
        """Verify lazy image loading."""
        df = build_image_catalog()
        first_img_path = df['file_path'].iloc[0]
        img = load_image(first_img_path)
        self.assertEqual(img.mode, 'RGB')
        self.assertTrue(img.width > 0)
        self.assertTrue(img.height > 0)


if __name__ == '__main__':
    unittest.main()
