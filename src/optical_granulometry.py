"""
Optical Granulometry and Physical Particle Measurement Engine.
Directly measures grain geometry, visible stone fractions, and multi-scale
morphological granulometry on physical-scale normalized soil photographs.
Vectorized and highly optimized for speed (< 0.2s per image).
"""

from typing import Dict, List, Tuple, Optional
import os
import sys
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import filters, morphology

TARGET_PPM = 4.0  # 4 pixels per mm = 0.25 mm per pixel


def load_and_normalize_physical(
    img_path: str,
    effective_ppm: float,
    target_ppm: float = TARGET_PPM,
    max_dimension: int = 1024
) -> Tuple[np.ndarray, float]:
    """
    Loads photograph, converts to grayscale, resamples to uniform physical grid (target_ppm),
    and applies flat-field illumination normalization to strip camera sensor bias.
    """
    img = Image.open(img_path).convert('L')
    w, h = img.size

    scale = target_ppm / effective_ppm
    new_w = max(32, int(w * scale))
    new_h = max(32, int(h * scale))

    if max(new_w, new_h) > max_dimension:
        down_factor = max_dimension / max(new_w, new_h)
        new_w = int(new_w * down_factor)
        new_h = int(new_h * down_factor)
        actual_ppm = target_ppm * down_factor
    else:
        actual_ppm = target_ppm

    resample_filter = Image.LANCZOS if scale < 1.0 else Image.BICUBIC
    img = img.resize((new_w, new_h), resample_filter)
    arr = np.array(img, dtype=np.float32) / 255.0

    # Flat-field Gaussian normalization: removes non-uniform illumination & sensor vignetting
    sigma_px = max(8, int(8.0 * actual_ppm))
    bg = filters.gaussian(arr, sigma=sigma_px)
    norm = arr - bg
    norm = norm / (norm.std() + 1e-6)

    return norm, actual_ppm


def extract_optical_granulometry(
    arr: np.ndarray,
    actual_ppm: float
) -> Dict[str, float]:
    """
    Extracts direct physical particle geometry and morphological opening curve.
    Vectorized and fast.
    """
    feats = {}

    # 1. Multi-Scale Laplacian Octaves (Spatial Frequencies)
    current = arr.copy()
    energies = []
    log_scales = []
    for octave in range(6):
        if current.shape[0] < 8 or current.shape[1] < 8:
            break
        scale_mm = (1.0 / actual_ppm) * (2 ** octave)
        sigma = max(1.0, (2 ** octave) * 0.5)
        blurred = filters.gaussian(current, sigma=sigma)
        band = current - blurred
        band_var = float(np.var(band))

        feats[f'octave_energy_{octave}'] = float(np.log1p(band_var))
        feats[f'octave_kurtosis_{octave}'] = float(np.mean(band ** 4) / ((band_var + 1e-8) ** 2))
        energies.append(feats[f'octave_energy_{octave}'])
        log_scales.append(np.log10(scale_mm))

        current = blurred[::2, ::2]

    # Energy centroid in log10 mm
    if len(energies) > 0:
        pos_e = np.clip(np.array(energies) - min(energies), 0, None)
        if pos_e.sum() > 0:
            feats['energy_log_centroid'] = float(np.average(log_scales, weights=pos_e))
        else:
            feats['energy_log_centroid'] = float(np.mean(log_scales))

    # 2. Fast Morphological Granulometry (Mathematical Sieving Simulation)
    # Using grey opening: opening = dilation(erosion)
    # Physical radii in mm: 0.5, 1.0, 2.0, 4.0, 8.0
    sieve_radii_mm = [0.5, 1.0, 2.0, 4.0, 8.0]
    total_energy = float(np.mean(arr ** 2))
    prev_energy = total_energy

    for r_mm in sieve_radii_mm:
        r_px = max(1, int(r_mm * actual_ppm))
        try:
            # Fast grey opening via ndimage
            opened = ndimage.grey_opening(arr, size=(2 * r_px + 1, 2 * r_px + 1))
            e = float(np.mean(opened ** 2))
            feats[f'morph_energy_{r_mm}mm'] = e
            feats[f'morph_loss_{r_mm}mm'] = float(prev_energy - e)
            prev_energy = e
        except Exception:
            feats[f'morph_energy_{r_mm}mm'] = 0.0
            feats[f'morph_loss_{r_mm}mm'] = 0.0

    # 3. Fast Vectorized Local Roughness & Contrast
    filter_size = max(3, int(2.0 * actual_ppm))
    mean_val = ndimage.uniform_filter(arr, size=filter_size)
    mean_sq = ndimage.uniform_filter(arr ** 2, size=filter_size)
    local_std = np.sqrt(np.maximum(mean_sq - mean_val ** 2, 0.0))
    feats['local_roughness_mean'] = float(np.mean(local_std))
    feats['local_roughness_p75'] = float(np.percentile(local_std, 75))
    feats['local_roughness_p90'] = float(np.percentile(local_std, 90))

    # 4. Direct Coarse Particle Segmentation (Particles >= 2.0 mm)
    # Fast Otsu on local roughness
    thresh = float(filters.threshold_otsu(local_std))
    stone_mask = local_std > thresh
    # Clean noise with binary opening
    struct_size = max(1, int(0.5 * actual_ppm))
    stone_mask = ndimage.binary_opening(stone_mask, structure=np.ones((struct_size, struct_size)))

    labels, num_features = ndimage.label(stone_mask)
    if num_features > 0:
        areas = ndimage.sum(np.ones_like(labels), labels, range(1, min(num_features + 1, 1000)))
        areas_mm2 = np.array(areas) / (actual_ppm ** 2)
        diameters_mm = 2.0 * np.sqrt(areas_mm2 / np.pi)
        
        # Only retain true macroscopic particles >= 2.0 mm
        coarse_d = diameters_mm[diameters_mm >= 2.0]
        feats['num_stones_gt2mm'] = float(len(coarse_d))
        feats['num_stones_gt6mm'] = float(np.sum(coarse_d >= 6.3))
        feats['max_stone_dia_mm'] = float(np.max(coarse_d)) if len(coarse_d) > 0 else 0.0
        
        vols = coarse_d ** 3
        total_vol = float(np.sum(vols))
        if total_vol > 0:
            feats['seg_passing_6_3mm'] = float(np.sum(vols[coarse_d < 6.3]) / total_vol * 100.0)
            feats['seg_passing_20mm'] = float(np.sum(vols[coarse_d < 20.0]) / total_vol * 100.0)
        else:
            feats['seg_passing_6_3mm'] = 100.0
            feats['seg_passing_20mm'] = 100.0
    else:
        feats['num_stones_gt2mm'] = 0.0
        feats['num_stones_gt6mm'] = 0.0
        feats['max_stone_dia_mm'] = 0.0
        feats['seg_passing_6_3mm'] = 100.0
        feats['seg_passing_20mm'] = 100.0

    # 5. Gradient & Edge Dynamics
    sobel_h = ndimage.sobel(arr, axis=0)
    sobel_v = ndimage.sobel(arr, axis=1)
    mag = np.sqrt(sobel_h ** 2 + sobel_v ** 2)
    feats['edge_density'] = float(np.mean(mag))
    feats['edge_p90'] = float(np.percentile(mag, 90))

    return feats
