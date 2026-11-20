"""
Physical-Scale Calibrated Feature Extraction for Soil Grain Size Distribution.
Implements:
- Physical resampling to 4.0 px/mm (0.25 mm/px)
- Multi-scale Laplacian pyramid decomposition (octave bands from 0.25mm to 16mm)
- Morphological granulometry (grey-scale openings at physical radii)
- Sobel edge density and fast local variance
- Camera augmentations (blur, sharpen, noise, gamma, scale jitter)
- Per-sample median aggregation across photos and augmentations
"""

from typing import Dict, List, Tuple, Optional
import os
import sys
import pickle
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = r"D:\Kaggle\soil-grain-kaggle"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from skimage.filters import gaussian
from skimage.morphology import disk, opening
from skimage.transform import rescale
from scipy import ndimage

TARGET_PPM = 4.0  # Physical resolution: 4.0 pixels per mm = 0.25 mm/pixel


def load_and_calibrate(
    img_path: str,
    effective_ppm: float,
    target_ppm: float = TARGET_PPM,
    crop_fraction: float = 0.6
) -> np.ndarray:
    """
    Load image, apply center-crop, resample to uniform physical resolution,
    and normalize illumination using flat-field Gaussian subtraction.
    """
    img = Image.open(img_path).convert('L')
    w, h = img.size

    # Center crop to remove boundary artifacts, shadow edges, or labels
    cw, ch = int(w * crop_fraction), int(h * crop_fraction)
    left = (w - cw) // 2
    top = (h - ch) // 2
    img = img.crop((left, top, left + cw, top + ch))

    # Resample to target physical resolution (4 px/mm)
    scale = target_ppm / effective_ppm
    new_w = max(16, int(img.width * scale))
    new_h = max(16, int(img.height * scale))
    resample_filter = Image.LANCZOS if scale < 1.0 else Image.BICUBIC
    img = img.resize((new_w, new_h), resample_filter)

    arr = np.array(img, dtype=np.float32) / 255.0

    # Flat-field correction: subtract low-frequency illumination variation
    local_mean = gaussian(arr, sigma=50)
    arr = arr - local_mean
    arr = arr / (arr.std() + 1e-6)

    return arr


def laplacian_pyramid_features(arr: np.ndarray, n_levels: int = 7) -> Dict[str, float]:
    """
    Multi-scale band-pass texture energy and kurtosis.
    Level l corresponds to physical octave scale: (1.0 / TARGET_PPM) * 2^l mm.
    """
    features = {}
    current = arr.copy()
    energies = []
    log_scales = []

    for level in range(n_levels):
        if current.shape[0] < 8 or current.shape[1] < 8:
            break

        scale_mm = (1.0 / TARGET_PPM) * (2 ** level)
        sigma = max(1.0, (2 ** level) * 0.5)
        blurred = gaussian(current, sigma=sigma)
        band = current - blurred

        band_sq = band ** 2
        mean_sq = float(np.mean(band_sq))
        features[f'log_energy_{level}'] = float(np.log1p(mean_sq))
        features[f'log_kurtosis_{level}'] = float(np.mean(band ** 4) / (mean_sq ** 2 + 1e-8))

        energies.append(features[f'log_energy_{level}'])
        log_scales.append(np.log10(scale_mm))

        current = blurred[::2, ::2]

    # Compute energy log-centroid
    energies_arr = np.array(energies)
    scales_arr = np.array(log_scales)
    energies_pos = np.clip(energies_arr - energies_arr.min(), 0, None)
    if energies_pos.sum() > 0:
        features['energy_log_centroid'] = float(np.average(scales_arr, weights=energies_pos))
    else:
        features['energy_log_centroid'] = float(np.mean(scales_arr))

    return features


def morphological_granulometry(arr: np.ndarray, radii_px: Optional[List[int]] = None) -> Dict[str, float]:
    """
    Grey-scale openings at physical radii to simulate physical sieving.
    Radii in pixels at 4 px/mm: 2, 4, 8, 16, 32 -> 0.5, 1, 2, 4, 8 mm.
    """
    if radii_px is None:
        radii_px = [2, 4, 8, 16, 32]

    features = {}
    prev_energy = float(np.mean(arr ** 2))

    for r in radii_px:
        try:
            se = disk(r)
            opened = opening(arr, se)
            energy = float(np.mean(opened ** 2))
            features[f'open_energy_r{r}'] = energy
            features[f'open_delta_r{r}'] = float(prev_energy - energy)
            prev_energy = energy
        except Exception:
            features[f'open_energy_r{r}'] = 0.0
            features[f'open_delta_r{r}'] = 0.0

    return features


def edge_and_blob_features(arr: np.ndarray) -> Dict[str, float]:
    """
    Edge density, boundary contrast, fast local roughness, and intensity shape.
    """
    features = {}

    # Sobel edge gradient
    gx = ndimage.sobel(arr, axis=1)
    gy = ndimage.sobel(arr, axis=0)
    edge_mag = np.sqrt(gx ** 2 + gy ** 2)
    features['edge_density'] = float(np.mean(edge_mag))
    features['edge_p90'] = float(np.percentile(edge_mag, 90))

    # Fast local variance using uniform filters: Var(X) = E[X^2] - (E[X])^2
    mean_val = ndimage.uniform_filter(arr, size=16)
    mean_sq = ndimage.uniform_filter(arr ** 2, size=16)
    local_std = np.sqrt(np.maximum(mean_sq - mean_val ** 2, 0.0))
    features['local_std_mean'] = float(np.mean(local_std))
    features['local_std_p75'] = float(np.percentile(local_std, 75))

    # Global intensity statistics
    arr_mean = float(arr.mean())
    arr_std = float(arr.std())
    features['arr_std'] = arr_std
    features['arr_skew'] = float(np.mean((arr - arr_mean) ** 3) / (arr_std ** 3 + 1e-8))

    return features


def camera_augmentations(arr: np.ndarray) -> List[np.ndarray]:
    """
    Generates 8 variants of arr with camera-style transforms to simulate
    sensor optical differences, noise, contrast, and scale jitter.
    """
    variants = [arr]

    # 1. Soft lens blur
    variants.append(gaussian(arr, sigma=1.0))

    # 2. Camera unsharp masking
    blurred = gaussian(arr, sigma=1.5)
    sharpened = np.clip(arr + 0.5 * (arr - blurred), -3.0, 3.0)
    variants.append(sharpened)

    # 3. Sensor noise
    rng = np.random.RandomState(42)
    noisy = arr + rng.normal(0, 0.05, arr.shape).astype(np.float32)
    variants.append(noisy)

    # 4. Gamma bright
    arr_01 = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    variants.append(arr_01 ** 0.7 * 2.0 - 1.0)

    # 5. Gamma dark
    variants.append(arr_01 ** 1.4 * 2.0 - 1.0)

    # 6. Scale jitter +4%
    h, w = arr.shape
    rescaled = rescale(arr, 1.04, anti_aliasing=True)
    rh, rw = rescaled.shape
    dh, dw = (rh - h) // 2, (rw - w) // 2
    variants.append(rescaled[dh:dh + h, dw:dw + w])

    # 7. Scale jitter -4%
    rescaled2 = rescale(arr, 0.96, anti_aliasing=True)
    padded = np.pad(
        rescaled2,
        (((h - rescaled2.shape[0]) // 2 + 1, (h - rescaled2.shape[0]) // 2 + 1),
         ((w - rescaled2.shape[1]) // 2 + 1, (w - rescaled2.shape[1]) // 2 + 1)),
        mode='reflect'
    )[:h, :w]
    variants.append(padded)

    return variants


def extract_features_for_photo(
    img_path: str,
    effective_ppm: float,
    include_morph: bool = True
) -> Dict[str, float]:
    """Extracts all physical texture and edge features for a single photograph."""
    arr = load_and_calibrate(img_path, effective_ppm)
    feats = {}
    feats.update(laplacian_pyramid_features(arr))
    feats.update(edge_and_blob_features(arr))
    if include_morph:
        feats.update(morphological_granulometry(arr))
    return feats


def extract_augmented_features(img_path: str, effective_ppm: float) -> List[Dict[str, float]]:
    """Extracts features for original photo plus 7 camera-augmented variants."""
    arr = load_and_calibrate(img_path, effective_ppm)
    augmented = camera_augmentations(arr)
    results = []
    for aug_arr in augmented:
        f = {}
        f.update(laplacian_pyramid_features(aug_arr))
        f.update(edge_and_blob_features(aug_arr))
        results.append(f)
    return results


def extract_sample_features(
    photo_rows: pd.DataFrame,
    augment: bool = True
) -> Dict[str, float]:
    """
    Extracts features across all photos belonging to one sample,
    incorporating camera augmentations, and aggregates using median.
    """
    all_feats = []

    for _, row in photo_rows.iterrows():
        try:
            if augment:
                feats_list = extract_augmented_features(row['file_path'], row['effective_ppm'])
            else:
                feats_list = [extract_features_for_photo(row['file_path'], row['effective_ppm'], include_morph=False)]
            all_feats.extend(feats_list)
        except Exception as e:
            print(f"Warning: Failed processing {row['file_path']}: {e}")

    if not all_feats:
        return {}

    # Extract morphological features on original un-augmented first photo
    try:
        first_row = photo_rows.iloc[0]
        first_arr = load_and_calibrate(first_row['file_path'], first_row['effective_ppm'])
        morph = morphological_granulometry(first_arr)
        for f in all_feats:
            f.update(morph)
    except Exception as e:
        print(f"Warning: Morphological feature extraction failed: {e}")

    # Aggregate using sample-level median (L1 aligned)
    keys = all_feats[0].keys()
    agg = {k: float(np.median([f[k] for f in all_feats if k in f])) for k in keys}
    return agg


def build_or_load_features(
    catalog: pd.DataFrame,
    cache_path: str,
    augment_train: bool = True
) -> Tuple[pd.DataFrame, np.ndarray, List[str], pd.DataFrame, List[str]]:
    """
    Builds full X_train, Y_train, X_test matrices or loads from cache if present.
    """
    from src.data_loader import TARGET_COLUMNS

    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}...")
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        return data['X_train'], data['Y_train'], data['train_ids'], data['X_test'], data['test_ids']

    print("Extracting physical-scale features for all samples...")
    train_cat = catalog[catalog['split'] == 'train']
    test_cat = catalog[catalog['split'] == 'test']

    train_ids = sorted(train_cat['sample_id'].unique())
    test_ids = sorted(test_cat['sample_id'].unique())

    # Build X_train
    print(f"Processing {len(train_ids)} training samples (with augment={augment_train})...")
    X_train_rows = []
    for sid in train_ids:
        rows = train_cat[train_cat['sample_id'] == sid]
        feats = extract_sample_features(rows, augment=augment_train)
        X_train_rows.append(feats)
    X_train = pd.DataFrame(X_train_rows, index=train_ids)

    # Build Y_train
    Y_train_rows = []
    for sid in train_ids:
        row = train_cat[train_cat['sample_id'] == sid].iloc[0]
        Y_train_rows.append(row[TARGET_COLUMNS].values.astype(np.float64))
    Y_train = np.array(Y_train_rows)

    # Build X_test
    print(f"Processing {len(test_ids)} test samples...")
    X_test_rows = []
    for sid in test_ids:
        rows = test_cat[test_cat['sample_id'] == sid]
        feats = extract_sample_features(rows, augment=False)
        X_test_rows.append(feats)
    X_test = pd.DataFrame(X_test_rows, index=test_ids)

    # Sort columns consistently
    common_cols = sorted(list(set(X_train.columns) & set(X_test.columns)))
    X_train = X_train[common_cols]
    X_test = X_test[common_cols]

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump({
            'X_train': X_train,
            'Y_train': Y_train,
            'train_ids': train_ids,
            'X_test': X_test,
            'test_ids': test_ids
        }, f)
    print(f"Features saved to cache: {cache_path}")

    return X_train, Y_train, train_ids, X_test, test_ids
