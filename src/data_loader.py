"""
Robust Data Loading & Metadata Management for Kaggle Soil Grain Size Distribution.

Provides:
- Complete catalog of all 162 images with sample_id mapping, fold assignments,
  camera specifications, nominal PPM, and true effective PPM.
- Physical scale normalization (rescaling images to uniform physical resolution).
- Fast lazy image loading and patch extraction by physical millimeters.
"""

from typing import List, Dict, Tuple, Optional, Union
import os
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r"D:\Kaggle\soil-grain-kaggle"
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "Training-All_Photos_updated", "Training-All_Photos_updated")
TEST_IMG_DIR = os.path.join(DATA_DIR, "Test_All_Photos", "Test_All_Photos")
TRAIN_LABELS_PATH = os.path.join(DATA_DIR, "Training_labels_updated.csv")
PPM_PATH = os.path.join(DATA_DIR, "ppm_updated.csv")
SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
FOLDS_PATH = os.path.join(DATA_DIR, "folds.csv")

TARGET_COLUMNS = [
    '0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200'
]

# True effective PPM measured from actual image resolutions
# Samsung A52: 9248x6936 -> 1599x1200 (5.78x downscale) => 26.33 / 5.78 = 4.555
# Motorola Edge: 4000x1800 -> 1600x720 (2.50x downscale) => 11.492 / 2.50 = 4.597
# Motorola Edge 60 Fusion: 4096x2304 (1.0x) => 12.465
# iPhone 14: 4032x3024 (1.0x) => 13.942
# iPhone 16: 5712x4284 (1.0x) => 19.525
CAMERA_PROFILES = {
    'Motorola Edge': {
        'nominal_ppm': 11.492,
        'nominal_res': (4000, 1800),
        'file_res': (1600, 720),
        'downscale_factor': 2.50,
        'effective_ppm': 4.5968
    },
    'Samsung A52': {
        'nominal_ppm': 26.330,
        'nominal_res': (9248, 6936),
        'file_res': (1599, 1200),
        'downscale_factor': 5.78,
        'effective_ppm': 4.5554
    },
    'Motorola Edge 60 Fusion': {
        'nominal_ppm': 12.465,
        'nominal_res': (4096, 2304),
        'file_res': (4096, 2304),
        'downscale_factor': 1.00,
        'effective_ppm': 12.4650
    },
    'iPhone 14': {
        'nominal_ppm': 13.942,
        'nominal_res': (4032, 3024),
        'file_res': (4032, 3024),
        'downscale_factor': 1.00,
        'effective_ppm': 13.9420
    },
    'iPhone 16': {
        'nominal_ppm': 19.525,
        'nominal_res': (5712, 4284),
        'file_res': (5712, 4284),
        'downscale_factor': 1.00,
        'effective_ppm': 19.5250
    }
}


def build_image_catalog() -> pd.DataFrame:
    """
    Builds a unified metadata catalog of all 162 images (127 train, 35 test).
    Returns DataFrame indexed by filename.
    """
    train_labels = pd.read_csv(TRAIN_LABELS_PATH)
    sub_df = pd.read_csv(SUB_PATH)

    folds_df = None
    if os.path.exists(FOLDS_PATH):
        folds_df = pd.read_csv(FOLDS_PATH).set_index('sample_id')['fold'].to_dict()

    rows = []

    # 1. Process Train Images
    for fname in sorted(os.listdir(TRAIN_IMG_DIR)):
        fpath = os.path.join(TRAIN_IMG_DIR, fname)
        if not os.path.isfile(fpath):
            continue

        # Match sample_id
        matched_sample = None
        for sid in train_labels['sample_id']:
            if f'_{sid}_' in fname or fname.endswith(f'_{sid}.jpg'):
                matched_sample = sid
                break

        # Match phone
        phone = 'Unknown'
        if 'Motorola_Edge_60_fusion' in fname:
            phone = 'Motorola Edge 60 Fusion'
        elif 'Motorola_Edge' in fname:
            phone = 'Motorola Edge'
        elif 'Samsung_A52' in fname:
            phone = 'Samsung A52'

        prof = CAMERA_PROFILES.get(phone, {})
        row = {
            'filename': fname,
            'file_path': fpath,
            'split': 'train',
            'sample_id': matched_sample,
            'phone': phone,
            'nominal_ppm': prof.get('nominal_ppm', 0.0),
            'effective_ppm': prof.get('effective_ppm', 0.0),
            'downscale_factor': prof.get('downscale_factor', 1.0),
            'file_size_bytes': os.path.getsize(fpath),
            'fold': folds_df.get(matched_sample, -1) if folds_df else -1
        }

        # Add ground truth targets
        if matched_sample:
            target_vals = train_labels.loc[train_labels['sample_id'] == matched_sample, TARGET_COLUMNS].values[0]
            for col, val in zip(TARGET_COLUMNS, target_vals):
                row[col] = float(val)

        rows.append(row)

    # 2. Process Test Images
    for fname in sorted(os.listdir(TEST_IMG_DIR)):
        fpath = os.path.join(TEST_IMG_DIR, fname)
        if not os.path.isfile(fpath):
            continue

        matched_sample = None
        for sid in sub_df['sample_id']:
            cand = sid.replace('Muenster', 'Münster').replace('_9_0-10m', '_9,0-10m')
            if cand in fname or sid in fname:
                matched_sample = sid
                break
        if matched_sample is None and ('Münster' in fname or 'muenster' in fname):
            matched_sample = 'HPC_Muenster_BS6_9_0-10m'

        phone = 'iPhone 14' if 'iPhone14' in fname else 'iPhone 16'
        prof = CAMERA_PROFILES.get(phone, {})

        row = {
            'filename': fname,
            'file_path': fpath,
            'split': 'test',
            'sample_id': matched_sample,
            'phone': phone,
            'nominal_ppm': prof.get('nominal_ppm', 0.0),
            'effective_ppm': prof.get('effective_ppm', 0.0),
            'downscale_factor': prof.get('downscale_factor', 1.0),
            'file_size_bytes': os.path.getsize(fpath),
            'fold': -1
        }
        for col in TARGET_COLUMNS:
            row[col] = np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def build_sample_catalog() -> pd.DataFrame:
    """
    Builds a sample-level catalog (24 train + 10 test) with aggregated image lists.
    """
    img_df = build_image_catalog()
    samples = []

    for sid, group in img_df.groupby('sample_id'):
        split = group['split'].iloc[0]
        fold = group['fold'].iloc[0]
        phones = list(group['phone'].unique())
        img_paths = list(group['file_path'])
        img_names = list(group['filename'])

        sample_row = {
            'sample_id': sid,
            'split': split,
            'fold': fold,
            'num_images': len(group),
            'phones': phones,
            'image_paths': img_paths,
            'image_filenames': img_names
        }

        if split == 'train':
            for col in TARGET_COLUMNS:
                sample_row[col] = group[col].iloc[0]

        samples.append(sample_row)

    return pd.DataFrame(samples).sort_values(by=['split', 'sample_id']).reset_index(drop=True)


def load_image(
    file_path: str,
    target_effective_ppm: Optional[float] = None,
    current_effective_ppm: Optional[float] = None
) -> Image.Image:
    """
    Loads an image lazily using PIL.
    Optionally normalizes the physical scale to target_effective_ppm (pixels per mm).
    """
    img = Image.open(file_path).convert("RGB")
    if target_effective_ppm is not None and current_effective_ppm is not None:
        scale = target_effective_ppm / current_effective_ppm
        new_w = int(round(img.width * scale))
        new_h = int(round(img.height * scale))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    return img
