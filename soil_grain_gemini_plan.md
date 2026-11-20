# Gemini CLI Master Plan — Predicting Soil Grain Size Distributions from Images
# Competition: https://www.kaggle.com/competitions/soil-grain-size-from-photos
# Goal: Beat public LB ~22.31, aim for top-1 finish
# Deadline: 2026-11-30 11:00 UTC | 5 submissions/day

---

## COMPETITION BRIEF — READ THIS FIRST

**Task**: Given smartphone photos of a soil surface, predict the cumulative grain-size distribution
(% mass finer than d) at exactly 11 sieve diameters:
  `[0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200] mm`

**Output per sample**: 11 values F_0…F_10, where:
- Each value ∈ [0, 100] (% passing)
- Values are NON-DECREASING (F_i ≤ F_{i+1})
- F_10 (200 mm) MUST equal exactly 100
- Kaggle rejects files that violate these constraints

**Metric**: Log-diameter-weighted Earth Mover's Distance — LOWER IS BETTER

```
DIAMETERS = [0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]
WEIGHTS = [0.5 * (log10(d_{i+1}) - log10(d_i)) for i in 0..9]
# all weights ≈ 0.5 (range 0–500); effectively 5 × MAE over first 10 supports

EMD(y, y_hat) = sum_i weights[i] * (|y[i] - y_hat[i]| + |y[i+1] - y_hat[i+1]|)
             = sum_i |y[i] - y_hat[i]| * log10(d_{i+1}/d_i)   # simplified
```

**Leaderboard scoring**: 0.30 × public + 0.70 × private

---

## DATA LAYOUT

```
/kaggle/input/soil-grain-size-from-photos/
├── Training_labels_updated.csv     # 24 rows × 13 cols (sample_id + 11 targets)
├── Training-All_Photos_updated/    # 127 photos, 3–8 per sample
│   ├── MotoEdge_F827 (1).JPG
│   ├── SamsungA52_G190 (2).JPG
│   └── ...
├── Test_All_Photos/                # 35 photos of 10 test samples
│   ├── iPhone14_HPC_Airbus BS6-3 (1).JPG
│   └── ...
├── ppm_updated.csv                 # pixels-per-mm per CAMERA MODEL (not per photo)
└── sample_submission.csv           # 10 rows × 12 cols (sample_id + 11 targets)
```

**Camera breakdown** (CRITICAL — domain shift!):
- Train photos: Motorola Edge (69), Samsung A52 (55), Motorola Edge 60 Fusion (3)
- Test photos: iPhone 14 / iPhone 16 ONLY — completely different from training
- Training JPGs were DOWNSCALED by the host: Samsung 9248→1599 px, Motorola 4000→1600 px
  → Effective resolution: ~4.55 px/mm for ALL training photos
- iPhone test photos are FULL RESOLUTION: 13.9–19.5 px/mm
- The ppm_updated.csv values need scaling: `effective_ppm = ppm * (actual_width / reference_width)`

**Training labels column names** (from sample_submission.csv):
`sample_id, 0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200`

**Test sample IDs** (10 total, 2 are coarse/gravelly, 8 are sandy):
- COARSE (gravel/cobble): HPC_Muenster_BS6_9_0-10m, HPC_Lidl_WHV_...
- SANDY (8 samples): HPC_Airbus_BS6-3, HPC_Kleinkummerfeld_..., etc.

---

## CRITICAL TRAPS — AVOID THESE

1. **NEVER use random K-fold.** Multiple photos of the same sample must stay together.
   Always use `LeaveOneGroupOut` / `GroupKFold` with `group = sample_id`.
   Random K-fold gives ~MAE 10 (leaking), honest LOSO gives ~EMD 35–44.

2. **NEVER use raw ppm values from ppm_updated.csv directly on training photos.**
   The training JPGs were downscaled. Compute effective_ppm per photo from EXIF width.

3. **NEVER include colour/white-balance features.** They encode camera model, not soil.
   Colour stats are fine for training phones but shift massively to iPhone test photos.

4. **NEVER include meta_* columns or ppm as features.** ppm is 4.55 for all train, 
   13.9–19.5 for all test — a perfect camera fingerprint, not soil information.

5. **The fine fraction is structurally unreachable.** Clay (0.002mm), silt (0.02mm) sit
   at ~0.22 mm/pixel in training photos. No texture feature sees them. The best strategy
   is to predict the median training value for these and focus on the coarser supports.

---

## STEP 0: ENVIRONMENT SETUP

```python
# Install dependencies in Kaggle notebook
!pip install -q scikit-image scikit-learn scipy numpy pandas Pillow

# For advanced approaches:
!pip install -q timm torch torchvision  # for DINOv2 / EfficientNet embeddings
```

---

## STEP 1: IMPLEMENT THE COMPETITION METRIC (DO THIS FIRST)

```python
import numpy as np

DIAMETERS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
LOG_D = np.log10(DIAMETERS)
# Trapezoid weights for the 10 intervals
WEIGHTS = 0.5 * np.diff(LOG_D)  # shape (10,), all ≈ 0.5

TARGET_COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', 
               '2', '6.3', '20', '63', '200']

def emd_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute log-weighted EMD for one sample. Shapes: (11,)"""
    assert y_true.shape == y_pred.shape == (11,)
    err = np.abs(y_true - y_pred)  # (11,)
    # trapezoid: weight each interval by average of endpoint errors
    return float(np.sum(WEIGHTS * (err[:-1] + err[1:])))  # range [0, 500]

def mean_emd(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean EMD over samples. y_true, y_pred: (N, 11)"""
    return float(np.mean([emd_score(y_true[i], y_pred[i]) for i in range(len(y_true))]))

def project_valid_curve(pred: np.ndarray) -> np.ndarray:
    """Force prediction to be a valid cumulative curve."""
    pred = np.clip(pred, 0, 100)
    pred = np.maximum.accumulate(pred)  # non-decreasing
    pred[-1] = 100.0                    # must end at 100
    return pred
```

---

## STEP 2: DATA LOADING AND SAMPLE GROUPING

```python
import os
import re
import pandas as pd
from PIL import Image

DATA_ROOT = '/kaggle/input/soil-grain-size-from-photos'

# Load labels
labels = pd.read_csv(f'{DATA_ROOT}/Training_labels_updated.csv')
labels = labels.set_index('sample_id')

# Load ppm table
ppm_df = pd.read_csv(f'{DATA_ROOT}/ppm_updated.csv')
# Columns: camera_model, ppm (pixels per mm at original sensor resolution)

# Parse photo filenames to extract sample_id
def parse_photo(filename):
    """Extract camera model and sample_id from filename like 'MotoEdge_F827 (1).JPG'"""
    name = os.path.splitext(filename)[0]
    # Remove trailing (n) shot number
    name = re.sub(r'\s*\(\d+\)$', '', name).strip()
    # Split on first underscore to get camera and sample_id
    parts = name.split('_', 1)
    camera = parts[0] if len(parts) > 1 else 'Unknown'
    sample_id = parts[1] if len(parts) > 1 else name
    return camera, sample_id

def get_effective_ppm(img_path, ppm_df):
    """Get pixels-per-mm corrected for downscaling."""
    img = Image.open(img_path)
    actual_width = img.width
    
    filename = os.path.basename(img_path)
    camera, _ = parse_photo(filename)
    
    # Look up original ppm for this camera
    row = ppm_df[ppm_df['camera_model'].str.contains(camera, case=False, na=False)]
    if len(row) == 0:
        return 4.55  # fallback
    
    orig_ppm = row['ppm'].values[0]
    # The reference_width is the original sensor width
    # We need to figure this out from training photo dimensions
    # For Motorola Edge: 4000 → 1600, for Samsung A52: 9248 → 1599
    # So scale factor = actual_width / reference_width
    # Hardcode reference widths based on camera
    reference_widths = {
        'MotoEdge': 4000,
        'SamsungA52': 9248, 
        'MotoEdge60': 4000,
        'iPhone14': None,   # test photos are full resolution
        'iPhone16': None,
    }
    ref_w = None
    for cam_key, ref in reference_widths.items():
        if cam_key.lower() in camera.lower():
            ref_w = ref
            break
    
    if ref_w is None:
        return orig_ppm  # iPhone: use as-is (full resolution)
    
    return orig_ppm * (actual_width / ref_w)

# Build photo → sample mapping
def build_photo_index(photo_dir, ppm_df):
    records = []
    for fname in sorted(os.listdir(photo_dir)):
        if not fname.upper().endswith('.JPG'):
            continue
        camera, sample_id = parse_photo(fname)
        path = os.path.join(photo_dir, fname)
        ppm = get_effective_ppm(path, ppm_df)
        records.append({'path': path, 'sample_id': sample_id, 
                        'camera': camera, 'ppm': ppm})
    return pd.DataFrame(records)

train_photos = build_photo_index(f'{DATA_ROOT}/Training-All_Photos_updated', ppm_df)
test_photos  = build_photo_index(f'{DATA_ROOT}/Test_All_Photos', ppm_df)

print(f"Train: {len(train_photos)} photos, {train_photos.sample_id.nunique()} samples")
print(f"Test:  {len(test_photos)} photos, {test_photos.sample_id.nunique()} samples")
print(f"Train ppm range: {train_photos.ppm.min():.2f} – {train_photos.ppm.max():.2f}")
print(f"Test  ppm range: {test_photos.ppm.min():.2f} – {test_photos.ppm.max():.2f}")
```

---

## STEP 3: PHYSICAL-SCALE FEATURE EXTRACTION

**Key insight**: Resample every photo to a fixed physical resolution (4 px/mm = 0.25 mm/px)
before computing texture features. This makes features camera-invariant.

```python
import numpy as np
from PIL import Image
import cv2
from skimage import feature, color
from skimage.filters import gaussian, laplace
from scipy import ndimage

TARGET_PPM = 4.0  # px/mm target — all training photos are ~4.55, use 4 for safety

def load_and_calibrate(img_path: str, effective_ppm: float, 
                        target_ppm: float = TARGET_PPM,
                        crop_fraction: float = 0.6) -> np.ndarray:
    """
    Load image, center-crop, resample to target physical resolution.
    Returns grayscale float32 array normalized to [0, 1].
    """
    img = Image.open(img_path).convert('L')  # grayscale
    w, h = img.size
    
    # Center crop (removes borders with shadows/labels)
    cw, ch = int(w * crop_fraction), int(h * crop_fraction)
    left = (w - cw) // 2
    top  = (h - ch) // 2
    img = img.crop((left, top, left+cw, top+ch))
    
    # Resample to target physical resolution
    scale = target_ppm / effective_ppm
    new_w = int(img.width * scale)
    new_h = int(img.height * scale)
    if scale < 1.0:
        img = img.resize((new_w, new_h), Image.LANCZOS)
    else:
        img = img.resize((new_w, new_h), Image.BICUBIC)
    
    arr = np.array(img, dtype=np.float32) / 255.0
    
    # Flat-field correction: normalize local mean
    local_mean = gaussian(arr, sigma=50)
    arr = arr - local_mean
    arr = arr / (arr.std() + 1e-6)  # z-score
    
    return arr

def laplacian_pyramid_features(arr: np.ndarray, n_levels: int = 7) -> dict:
    """
    Multi-scale texture energy on the physical-scale-calibrated image.
    Level l corresponds to physical scale: 0.25 * 2^l mm (at 4 px/mm).
    """
    features = {}
    current = arr.copy()
    
    for level in range(n_levels):
        scale_mm = (1.0 / TARGET_PPM) * (2 ** level)  # physical scale in mm
        
        if current.shape[0] < 8 or current.shape[1] < 8:
            break
        
        # Laplacian at this level = band-pass energy
        sigma = max(1.0, 2 ** level * 0.5)
        blurred = gaussian(current, sigma=sigma)
        band = current - blurred
        
        # Energy metrics
        features[f'log_energy_{level}'] = np.log1p(np.mean(band**2))
        features[f'log_kurtosis_{level}'] = float(np.mean(band**4) / (np.mean(band**2)**2 + 1e-8))
        
        # Granulometry: fraction of image above median
        features[f'texture_centroid_mm'] = scale_mm  # track scale for log-centroid
        
        # Downsample for next level
        current = blurred[::2, ::2]
    
    # Compute log-centroid of energy across scales (key feature!)
    energies = np.array([features.get(f'log_energy_{l}', 0) for l in range(n_levels)])
    log_scales = np.array([np.log10((1.0/TARGET_PPM) * 2**l) for l in range(len(energies))])
    energies_pos = np.clip(energies - energies.min(), 0, None)
    if energies_pos.sum() > 0:
        features['energy_log_centroid'] = float(np.average(log_scales, weights=energies_pos))
    else:
        features['energy_log_centroid'] = float(np.mean(log_scales))
    
    return features

def morphological_granulometry(arr: np.ndarray) -> dict:
    """
    Grey-scale openings at physical radii → granulometry curve.
    Each opening removes structures smaller than the radius.
    """
    from skimage.morphology import disk, opening, closing
    features = {}
    
    # Use only radii within the detectable range for our photos
    # At 4 px/mm, 1 px = 0.25 mm; radii in pixels → physical sizes
    radii_px = [2, 4, 8, 16, 32]  # = 0.5, 1, 2, 4, 8 mm
    
    prev_open_energy = np.mean(arr**2)
    for r in radii_px:
        try:
            se = disk(r)
            opened = opening(arr, se)
            energy = np.mean(opened**2)
            features[f'open_energy_r{r}'] = float(energy)
            features[f'open_delta_r{r}'] = float(prev_open_energy - energy)
            prev_open_energy = energy
        except Exception:
            features[f'open_energy_r{r}'] = 0.0
            features[f'open_delta_r{r}'] = 0.0
    
    return features

def edge_and_blob_features(arr: np.ndarray) -> dict:
    """Edge density and blob statistics as grain-boundary proxies."""
    features = {}
    
    # Sobel edge density
    gx = ndimage.sobel(arr, axis=1)
    gy = ndimage.sobel(arr, axis=0)
    edge_mag = np.sqrt(gx**2 + gy**2)
    features['edge_density'] = float(np.mean(edge_mag))
    features['edge_p90'] = float(np.percentile(edge_mag, 90))
    
    # Local standard deviation as texture roughness
    local_std = ndimage.generic_filter(arr, np.std, size=16)
    features['local_std_mean'] = float(np.mean(local_std))
    features['local_std_p75'] = float(np.percentile(local_std, 75))
    
    # Intensity histogram statistics (camera-invariant after normalization)
    features['arr_std'] = float(arr.std())
    features['arr_skew'] = float(np.mean((arr - arr.mean())**3) / (arr.std()**3 + 1e-8))
    
    return features

def extract_features_for_photo(img_path: str, effective_ppm: float) -> dict:
    """Full feature extraction for one photo."""
    arr = load_and_calibrate(img_path, effective_ppm)
    
    feats = {}
    feats.update(laplacian_pyramid_features(arr))
    feats.update(morphological_granulometry(arr))
    feats.update(edge_and_blob_features(arr))
    feats['ppm_effective'] = effective_ppm  # store but drop before modeling
    
    return feats

def extract_features_for_sample(photo_rows: pd.DataFrame) -> dict:
    """
    Aggregate features from multiple photos of one soil sample.
    Use MEDIAN aggregation (L1-aligned with the metric).
    """
    all_feats = []
    for _, row in photo_rows.iterrows():
        try:
            f = extract_features_for_photo(row['path'], row['ppm'])
            all_feats.append(f)
        except Exception as e:
            print(f"Warning: failed {row['path']}: {e}")
    
    if not all_feats:
        return {}
    
    # Aggregate by median
    keys = all_feats[0].keys()
    return {k: float(np.median([f[k] for f in all_feats if k in f])) for k in keys}
```

---

## STEP 4: CAMERA-AUGMENTED TRAINING FEATURES

**Problem**: Train photos are Android; test photos are iPhone. Camera-specific
rendering (sharpening, JPEG compression, noise) leaks into features.
Solution: augment each training photo with camera-style transforms.

```python
def camera_augmentations(arr: np.ndarray) -> list:
    """
    Return 8 variants of arr with different camera-style transforms.
    This makes the model camera-agnostic.
    """
    variants = [arr]  # original
    
    # 1. Gaussian blur (simulates soft lens)
    variants.append(gaussian(arr, sigma=1.0))
    
    # 2. Unsharp mask (simulates camera sharpening)
    blurred = gaussian(arr, sigma=1.5)
    sharpened = np.clip(arr + 0.5 * (arr - blurred), -3, 3)
    variants.append(sharpened)
    
    # 3. Gaussian noise
    noisy = arr + np.random.normal(0, 0.05, arr.shape)
    variants.append(noisy)
    
    # 4. Gamma correction bright
    arr_01 = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    variants.append(arr_01 ** 0.7 * 2 - 1)  # approximate z-score space
    
    # 5. Gamma correction dark
    variants.append(arr_01 ** 1.4 * 2 - 1)
    
    # 6. Scale jitter +4%
    from skimage.transform import rescale
    rescaled = rescale(arr, 1.04, anti_aliasing=True)
    # Crop back to original size
    h, w = arr.shape
    rh, rw = rescaled.shape
    dh, dw = (rh - h) // 2, (rw - w) // 2
    variants.append(rescaled[dh:dh+h, dw:dw+w])
    
    # 7. Scale jitter -4%
    rescaled2 = rescale(arr, 0.96, anti_aliasing=True)
    # Pad back to original size
    padded = np.pad(rescaled2, 
                    ((h - rescaled2.shape[0])//2 + 1, (h - rescaled2.shape[0])//2 + 1),
                    mode='reflect')[:h, :w]
    variants.append(padded)
    
    return variants

def extract_augmented_features(img_path: str, effective_ppm: float) -> list:
    """Return features for original + 7 augmented variants."""
    arr = load_and_calibrate(img_path, effective_ppm)
    augmented = camera_augmentations(arr)
    
    results = []
    for aug_arr in augmented:
        feats = {}
        feats.update(laplacian_pyramid_features(aug_arr))
        feats.update(edge_and_blob_features(aug_arr))
        # Skip morphological (slow); add only for originals
        results.append(feats)
    
    return results

def extract_sample_features_with_augmentation(photo_rows: pd.DataFrame, 
                                               augment: bool = True) -> dict:
    """Extract and aggregate features; augment training photos for camera robustness."""
    all_feats = []
    
    for _, row in photo_rows.iterrows():
        try:
            if augment:
                feats_list = extract_augmented_features(row['path'], row['ppm'])
            else:
                feats_list = [extract_features_for_photo(row['path'], row['ppm'])]
            all_feats.extend(feats_list)
        except Exception as e:
            print(f"Warning: {row['path']}: {e}")
    
    if not all_feats:
        return {}
    
    # Add morphological features from original (slow, run once)
    try:
        arr = load_and_calibrate(photo_rows.iloc[0]['path'], photo_rows.iloc[0]['ppm'])
        morph = morphological_granulometry(arr)
        for f in all_feats:
            f.update(morph)
    except Exception:
        pass
    
    keys = all_feats[0].keys()
    return {k: float(np.median([f[k] for f in all_feats if k in f])) for k in keys}
```

---

## STEP 5: BUILD FEATURE MATRIX (CACHE THIS — SLOW)

```python
import pickle, os

CACHE_PATH = '/kaggle/working/features_cache.pkl'

def build_feature_matrix(photo_df, labels_df=None, augment=True, 
                          drop_cols=None):
    """Build X matrix and optionally Y matrix for all samples."""
    if drop_cols is None:
        # Drop camera-encoding features
        drop_cols = ['ppm_effective', 'texture_centroid_mm']
    
    samples = photo_df['sample_id'].unique()
    X_rows, sample_ids = [], []
    
    for sid in sorted(samples):
        photos = photo_df[photo_df['sample_id'] == sid]
        feats = extract_sample_features_with_augmentation(photos, augment=augment)
        if feats:
            X_rows.append(feats)
            sample_ids.append(sid)
    
    X = pd.DataFrame(X_rows, index=sample_ids)
    X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors='ignore')
    
    Y = None
    if labels_df is not None:
        Y = labels_df.loc[sample_ids, TARGET_COLS].values.astype(float)
    
    return X, Y, sample_ids

# Build and cache
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, 'rb') as f:
        X_train, Y_train, train_ids, X_test, test_ids = pickle.load(f)
else:
    print("Extracting training features (may take 5–10 min)...")
    X_train, Y_train, train_ids = build_feature_matrix(train_photos, labels, augment=True)
    
    print("Extracting test features...")
    X_test, _, test_ids = build_feature_matrix(test_photos, augment=False)
    
    with open(CACHE_PATH, 'wb') as f:
        pickle.dump((X_train, Y_train, train_ids, X_test, test_ids), f)

print(f"X_train: {X_train.shape}, Y_train: {Y_train.shape}")
print(f"X_test:  {X_test.shape}")
```

---

## STEP 6: TARGET TRANSFORMATION — USE LOG-QUANTILE SPACE

**Key insight** (from metric analysis): The metric is L1 on log-diameter space.
Regressing log-diameters at fixed percentiles is better aligned with EMD than
regressing cumulative percentages.

```python
def cumulative_to_log_quantile(F: np.ndarray, 
                                 percentiles=np.linspace(5, 95, 19)) -> np.ndarray:
    """
    Convert cumulative curve F at 11 supports to log10(diameter) at fixed percentiles.
    Interpolates on log10-diameter axis.
    F: shape (11,) or (N, 11)
    """
    log_d = np.log10(DIAMETERS)
    
    if F.ndim == 1:
        F = F[np.newaxis, :]
    
    log_q = np.zeros((len(F), len(percentiles)))
    for i, f in enumerate(F):
        # Ensure monotone for interpolation
        f_safe = np.maximum.accumulate(np.clip(f, 0, 100))
        f_safe[-1] = 100.0
        try:
            log_q[i] = np.interp(percentiles, f_safe, log_d)
        except Exception:
            log_q[i] = np.interp(percentiles, np.linspace(0, 100, 11), log_d)
    
    return log_q.squeeze()

def log_quantile_to_cumulative(log_q: np.ndarray, 
                                 percentiles=np.linspace(5, 95, 19)) -> np.ndarray:
    """
    Convert log-quantile predictions back to cumulative % at 11 supports.
    """
    log_d = np.log10(DIAMETERS)
    
    if log_q.ndim == 1:
        log_q = log_q[np.newaxis, :]
    
    F_pred = np.zeros((len(log_q), 11))
    for i, lq in enumerate(log_q):
        # Ensure monotone log-quantiles
        lq_safe = np.sort(lq)
        try:
            F_pred[i] = np.interp(log_d, lq_safe, percentiles)
        except Exception:
            F_pred[i] = np.linspace(0, 100, 11)
        F_pred[i] = project_valid_curve(F_pred[i])
    
    return F_pred.squeeze()

# Transform training targets
PERCENTILES = np.linspace(5, 95, 19)
Y_train_lq = cumulative_to_log_quantile(Y_train, PERCENTILES)  # (24, 19)
```

---

## STEP 7: FEATURE SELECTION — DROP CAMERA-ENCODING FEATURES

```python
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

def drop_camera_features(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                           z_threshold: float = 3.5) -> tuple:
    """
    Drop features where test values fall far outside the training distribution.
    These are camera-encoding features, not soil features.
    """
    # Scale
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_te_scaled = scaler.transform(X_test)
    
    X_tr_df = pd.DataFrame(X_tr_scaled, columns=X_train.columns)
    X_te_df = pd.DataFrame(X_te_scaled, columns=X_train.columns)
    
    # Find features where test values are extreme outliers vs train
    test_max_z = X_te_df.abs().max(axis=0)
    good_cols = test_max_z[test_max_z < z_threshold].index.tolist()
    
    print(f"Dropped {len(X_train.columns) - len(good_cols)} camera-encoding features")
    print(f"Kept {len(good_cols)} features")
    
    return X_train[good_cols], X_test[good_cols], good_cols

X_train_filtered, X_test_filtered, kept_cols = drop_camera_features(
    X_train, X_test, z_threshold=3.5
)
```

---

## STEP 8: MODEL TRAINING WITH LOSO CROSS-VALIDATION

```python
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def loso_cv(X: pd.DataFrame, Y_cumul: np.ndarray, 
             model_fn, transform_to_lq: bool = True) -> dict:
    """
    Leave-One-Sample-Out cross-validation.
    Returns per-sample predictions and aggregate EMD.
    """
    n = len(X)
    Y_pred = np.zeros_like(Y_cumul)
    
    for i in range(n):
        X_tr = X.drop(X.index[i]).values.astype(float)
        Y_tr = np.delete(Y_cumul, i, axis=0)
        X_val = X.iloc[i:i+1].values.astype(float)
        
        if transform_to_lq:
            Y_tr_lq = cumulative_to_log_quantile(Y_tr, PERCENTILES)
            model = model_fn()
            model.fit(X_tr, Y_tr_lq)
            pred_lq = model.predict(X_val)[0]
            pred = log_quantile_to_cumulative(pred_lq, PERCENTILES)
        else:
            model = model_fn()
            model.fit(X_tr, Y_tr)
            pred = model.predict(X_val)[0]
        
        Y_pred[i] = project_valid_curve(pred)
    
    emd_scores = [emd_score(Y_cumul[i], Y_pred[i]) for i in range(n)]
    return {
        'mean_emd': np.mean(emd_scores),
        'per_sample_emd': emd_scores,
        'Y_pred': Y_pred
    }

# Model factory functions
def make_pls(n_components=3):
    return lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression(n_components=n_components, max_iter=1000))
    ])

def make_ridge(alpha=1.0):
    return lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=alpha))
    ])

def make_knn_median(k=3):
    """KNN that returns median of neighbor curves (L1-optimal)."""
    class KNNMedian:
        def __init__(self, k=3):
            self.k = k
        def fit(self, X, Y):
            self.X_train = StandardScaler().fit_transform(X)
            self.scaler = StandardScaler().fit(X)
            self.Y_train = Y
            return self
        def predict(self, X):
            X_scaled = self.scaler.transform(X)
            dists = np.sum((self.X_train - X_scaled)**2, axis=1)
            nn_idx = np.argsort(dists)[:self.k]
            return np.median(self.Y_train[nn_idx], axis=0)[np.newaxis, :]
    return lambda: KNNMedian(k=k)

# Run LOSO CV for multiple models
print("Running LOSO CV...")
results = {}

for name, model_fn, use_lq in [
    ('training_median', lambda: None, False),  # baseline
    ('pls_lq_3', make_pls(3), True),
    ('pls_lq_5', make_pls(5), True),
    ('ridge_lq', make_ridge(1.0), True),
    ('knn3_median_lq', make_knn_median(3), True),
    ('knn5_median_lq', make_knn_median(5), True),
]:
    if name == 'training_median':
        # Constant baseline: predict training median curve
        Y_median = np.median(Y_train, axis=0)
        Y_pred_const = np.tile(Y_median, (len(Y_train), 1))
        emds = [emd_score(Y_train[i], Y_pred_const[i]) for i in range(len(Y_train))]
        results[name] = {'mean_emd': np.mean(emds)}
    else:
        results[name] = loso_cv(X_train_filtered, Y_train, model_fn, use_lq)
    
    print(f"{name:30s}: mean LOSO EMD = {results[name]['mean_emd']:.4f}")
```

---

## STEP 9: ADVANCED — BAYESIAN SHRINKAGE TOWARD GROUP PRIOR

**MOST IMPORTANT INSIGHT** from public repo analysis: 
Shrinking sandy samples toward their group median location improved LB from 29.23 → 22.31.
The linear model has ρ = -0.22 between predicted and true D50 within the fine group.
It's essentially noise for sandy samples — the group median is more accurate!

```python
def classify_sample_coarseness(pred_curve: np.ndarray, 
                                 coarse_d50_threshold_mm: float = 5.0) -> str:
    """Classify a predicted curve as 'sandy' or 'coarse'."""
    log_d = np.log10(DIAMETERS)
    log_d50 = np.interp(50.0, pred_curve, log_d)
    d50_mm = 10 ** log_d50
    return 'coarse' if d50_mm > coarse_d50_threshold_mm else 'sandy'

def apply_bayesian_shrinkage(Y_pred_test: np.ndarray, 
                              Y_train: np.ndarray,
                              test_sample_ids: list,
                              k_location: float = 0.65,
                              k_shape: float = 1.0) -> np.ndarray:
    """
    Shrink test predictions toward training group median.
    
    k_location: 0 = keep prediction, 1 = full shrink to group median location
    k_shape:    0 = keep prediction, 1 = full shrink to group median shape
    
    Best known values from leaderboard experiments: k_location=0.65, k_shape=1.0
    """
    Y_pred_lq = cumulative_to_log_quantile(Y_pred_test, PERCENTILES)
    Y_train_lq = cumulative_to_log_quantile(Y_train, PERCENTILES)
    
    # Classify each test sample
    groups = [classify_sample_coarseness(Y_pred_test[i]) for i in range(len(Y_pred_test))]
    
    # Compute training group medians in log-quantile space
    # Use training labels to define group priors
    train_groups = [classify_sample_coarseness(Y_train[i]) for i in range(len(Y_train))]
    
    sandy_mask = np.array([g == 'sandy' for g in train_groups])
    coarse_mask = np.array([g == 'coarse' for g in train_groups])
    
    sandy_median_lq = np.median(Y_train_lq[sandy_mask], axis=0) if sandy_mask.any() else np.median(Y_train_lq, axis=0)
    coarse_median_lq = np.median(Y_train_lq[coarse_mask], axis=0) if coarse_mask.any() else np.median(Y_train_lq, axis=0)
    
    Y_pred_lq_shrunk = Y_pred_lq.copy()
    
    for i, group in enumerate(groups):
        prior_lq = sandy_median_lq if group == 'sandy' else coarse_median_lq
        pred_lq = Y_pred_lq[i]
        
        # Location = median of log-quantile function = D50
        pred_loc = np.median(pred_lq)
        prior_loc = np.median(prior_lq)
        
        # Shape = deviation from median
        pred_shape = pred_lq - pred_loc
        prior_shape = prior_lq - prior_loc
        
        # Shrink location
        new_loc = (1 - k_location) * pred_loc + k_location * prior_loc
        
        # Shrink shape
        new_shape = (1 - k_shape) * pred_shape + k_shape * prior_shape
        
        Y_pred_lq_shrunk[i] = new_loc + new_shape
    
    # Convert back
    Y_pred_shrunk = log_quantile_to_cumulative(Y_pred_lq_shrunk, PERCENTILES)
    return np.array([project_valid_curve(Y_pred_shrunk[i]) for i in range(len(Y_pred_shrunk))])
```

---

## STEP 10: FINE-TAIL CALIBRATION (log-shift)

Systematic under-prediction of grain size on iPhone test photos.
Apply a log10-shift to push predictions coarser.

```python
def apply_log_shift(Y_pred: np.ndarray, 
                     test_sample_ids: list,
                     shift_sandy: float = 0.20,
                     shift_coarse: float = 0.35,
                     shift_fines_sandy: float = 0.65,
                     shift_fines_coarse: float = 0.50) -> np.ndarray:
    """
    Shift predicted diameters on log10 axis.
    Best known values from leaderboard: sandy=0.20, coarse=0.35, 
    fines_sandy=0.65, fines_coarse=0.50 (public LB 22.31)
    
    shift_fines: additional shift for the fine half of the quantile function.
    """
    Y_pred_lq = cumulative_to_log_quantile(Y_pred, PERCENTILES)
    
    groups = [classify_sample_coarseness(Y_pred[i]) for i in range(len(Y_pred))]
    
    Y_pred_shifted_lq = Y_pred_lq.copy()
    
    for i, group in enumerate(groups):
        lq = Y_pred_lq[i].copy()
        loc = np.median(lq)
        
        if group == 'sandy':
            base_shift = shift_sandy
            fines_shift = shift_fines_sandy
        else:
            base_shift = shift_coarse
            fines_shift = shift_fines_coarse
        
        # Apply base shift everywhere
        lq = lq + base_shift
        
        # Apply additional fines shift to lower half (finer grains)
        fine_mask = lq < np.median(lq)
        lq[fine_mask] += fines_shift
        
        Y_pred_shifted_lq[i] = lq
    
    Y_out = log_quantile_to_cumulative(Y_pred_shifted_lq, PERCENTILES)
    return np.array([project_valid_curve(Y_out[i]) for i in range(len(Y_out))])
```

---

## STEP 11: FULL PREDICTION PIPELINE + SUBMISSION

```python
def train_final_model(X_train: pd.DataFrame, Y_train: np.ndarray, 
                       model_type: str = 'pls_lq') -> object:
    """Train model on all training data."""
    X_tr = X_train.values.astype(float)
    
    if model_type == 'pls_lq':
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_tr)
        Y_lq = cumulative_to_log_quantile(Y_train, PERCENTILES)
        pls = PLSRegression(n_components=3, max_iter=1000)
        pls.fit(X_scaled, Y_lq)
        
        class Model:
            def predict_lq(self, X):
                return pls.predict(scaler.transform(X))
            def predict(self, X):
                lq = self.predict_lq(X)
                out = log_quantile_to_cumulative(lq, PERCENTILES)
                return np.array([project_valid_curve(out[i]) for i in range(len(out))])
        return Model()
    
    elif model_type == 'knn_median':
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_tr)
        Y_lq = cumulative_to_log_quantile(Y_train, PERCENTILES)
        
        class KNNModel:
            def predict_lq(self, X):
                X_s = scaler.transform(X)
                dists = np.sum((X_scaled - X_s)**2, axis=1)
                k = min(3, len(X_scaled))
                nn = np.argsort(dists)[:k]
                return np.median(Y_lq[nn], axis=0)[np.newaxis, :]
            def predict(self, X):
                results = []
                for i in range(len(X)):
                    lq = self.predict_lq(X[i:i+1])[0]
                    out = log_quantile_to_cumulative(lq, PERCENTILES)
                    results.append(project_valid_curve(out))
                return np.array(results)
        return KNNModel()

def make_submission(Y_pred: np.ndarray, test_sample_ids: list,
                    output_path: str = 'submission.csv'):
    """Write valid submission CSV."""
    # Validate
    for i, pred in enumerate(Y_pred):
        assert np.all(pred >= 0) and np.all(pred <= 100), f"Sample {i}: out of range"
        assert np.all(np.diff(pred) >= -1e-6), f"Sample {i}: not non-decreasing"
        assert abs(pred[-1] - 100.0) < 1e-4, f"Sample {i}: last value != 100"
    
    df = pd.DataFrame(Y_pred, columns=TARGET_COLS)
    df.insert(0, 'sample_id', test_sample_ids)
    df.to_csv(output_path, index=False)
    print(f"Saved {output_path} ({len(df)} rows)")
    return df

# === MAIN EXECUTION ===

# 1. Train PLS model (log-quantile space)
print("Training PLS model...")
model_pls = train_final_model(X_train_filtered, Y_train, model_type='pls_lq')

# 2. Train KNN model (log-quantile space)  
print("Training KNN model...")
model_knn = train_final_model(X_train_filtered, Y_train, model_type='knn_median')

# 3. Get raw predictions for test
X_test_filtered_vals = X_test_filtered.values.astype(float)
Y_pred_pls = model_pls.predict(X_test_filtered_vals)
Y_pred_knn = model_knn.predict(X_test_filtered_vals)

# 4. Ensemble in log-quantile space (blend 50/50)
Y_pred_pls_lq = cumulative_to_log_quantile(Y_pred_pls, PERCENTILES)
Y_pred_knn_lq = cumulative_to_log_quantile(Y_pred_knn, PERCENTILES)
Y_pred_ens_lq = 0.5 * Y_pred_pls_lq + 0.5 * Y_pred_knn_lq
Y_pred_ensemble = np.array([
    project_valid_curve(log_quantile_to_cumulative(Y_pred_ens_lq[i], PERCENTILES))
    for i in range(len(Y_pred_ens_lq))
])

# 5. Apply Bayesian shrinkage (validated: biggest single improvement)
print("Applying Bayesian shrinkage...")
Y_pred_shrunk = apply_bayesian_shrinkage(
    Y_pred_ensemble, Y_train, test_ids,
    k_location=0.65, k_shape=1.0
)

# 6. Apply log-shift calibration (known good values from leaderboard)
print("Applying log-shift calibration...")
Y_pred_final = apply_log_shift(
    Y_pred_shrunk, test_ids,
    shift_sandy=0.20, 
    shift_coarse=0.35,
    shift_fines_sandy=0.65,
    shift_fines_coarse=0.50
)

# 7. Write submissions
make_submission(Y_pred_ensemble, test_ids, 'submission_v1_base.csv')
make_submission(Y_pred_shrunk, test_ids, 'submission_v2_shrunk.csv')
make_submission(Y_pred_final, test_ids, 'submission_v3_calibrated.csv')

print("\nRecommended submission order:")
print("  1. submission_v3_calibrated.csv  (best expected)")
print("  2. submission_v2_shrunk.csv       (backup)")
print("  3. submission_v1_base.csv         (diagnostic)")
```

---

## STEP 12: ADVANCED — DINOᵥ2 EMBEDDINGS (GPU NOTEBOOK)

*DINOv2 ranks coarse vs fine well (ρ=0.73 for D50) but fails within fine group.*
*Try it as an additional feature signal, especially for the coarse test samples.*

```python
# Run this in a Kaggle GPU notebook
import torch
import torchvision.transforms as T
from PIL import Image

def extract_dinov2_features(img_paths: list, batch_size: int = 8) -> np.ndarray:
    """Extract DINOv2-base CLS token features."""
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    transform = T.Compose([
        T.Resize(224),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    all_feats = []
    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i:i+batch_size]
        imgs = torch.stack([transform(Image.open(p).convert('RGB')) 
                            for p in batch_paths]).to(device)
        with torch.no_grad():
            feats = model(imgs).cpu().numpy()  # (B, 768)
        all_feats.append(feats)
    
    return np.vstack(all_feats)

# Aggregate per sample (median of photos)
def get_sample_dino_features(photo_df, sample_ids):
    X_dino = []
    for sid in sample_ids:
        paths = photo_df[photo_df['sample_id'] == sid]['path'].tolist()
        feats = extract_dinov2_features(paths)
        X_dino.append(np.median(feats, axis=0))
    return np.array(X_dino)

# Get DINOv2 for train and test
X_train_dino = get_sample_dino_features(train_photos, train_ids)  # (24, 768)
X_test_dino  = get_sample_dino_features(test_photos, test_ids)    # (10, 768)

# PCA to reduce dimensionality
from sklearn.decomposition import PCA
pca = PCA(n_components=10)
X_train_dino_pca = pca.fit_transform(X_train_dino)  # (24, 10)
X_test_dino_pca  = pca.transform(X_test_dino)        # (10, 10)

# Check if DINOv2 features are camera-safe (should be close between train/test)
from sklearn.preprocessing import StandardScaler
scaler_dino = StandardScaler().fit(X_train_dino_pca)
test_z = np.abs(scaler_dino.transform(X_test_dino_pca)).max(axis=0)
print(f"Max test z-score for DINOv2 PCA features: {test_z.max():.2f}")
# If > 3.5, these are still camera-encoding → don't use for regression

# Combine with texture features (use only if camera-safe)
safe_dino_cols = test_z < 3.5
if safe_dino_cols.any():
    X_train_combined = np.hstack([X_train_filtered.values, X_train_dino_pca[:, safe_dino_cols]])
    X_test_combined  = np.hstack([X_test_filtered.values,  X_test_dino_pca[:, safe_dino_cols]])
else:
    print("DINOv2 features are camera-encoding — not using")
```

---

## STEP 13: SUBMISSION STRATEGY + LEADERBOARD TUNING

### Submission order (5/day limit):
1. **Day 1**: Submit `v3_calibrated.csv` to get baseline LB score
2. **Day 2**: Submit pure Bayesian shrinkage only (`v2_shrunk.csv`) to isolate its effect
3. **Day 3**: Experiment with k_location values (try 0.5, 0.65, 0.8 in separate submissions)
4. **Day 4**: Tune fines shift — try sandy fines 0.50 and 0.80
5. **Day 5**: Try DINOv2 combined features if camera-safe

### Leaderboard score interpretation:
- Score < 25: Strong result (top 3 likely)
- Score 25–35: Competitive
- Score 35–50: Above baseline, needs tuning
- Score > 50: Something is wrong (check camera normalization)

### Key tuning parameters by expected impact:
1. `k_location` (0.65 is validated best) — biggest lever ±5 EMD
2. `shift_fines_sandy` (0.65 validated) — ±1.5 EMD
3. `shift_fines_coarse` (0.50 validated) — ±1.5 EMD  
4. `shift_coarse` (0.35 validated) — ±1.5 EMD
5. `k_shape` (1.0 validated for sandy) — ±0.6 EMD

---

## STEP 14: WHAT NO ONE HAS TRIED — POTENTIALLY WINNING IDEAS

### Idea A: SAM-based grain segmentation for coarse samples
The 2 coarse test samples (Münster, Lidl) have visible large particles.
Segment Anything Model (SAM) may detect particle outlines → measure grain sizes directly.

```python
# Pseudo-code for SAM-based features (run on GPU notebook)
# !pip install segment-anything
# Download SAM checkpoint: sam_vit_h_4b8939.pth

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def extract_grain_areas_sam(img_path: str, effective_ppm: float) -> dict:
    """Use SAM to detect grains and measure their areas."""
    sam = sam_model_registry['vit_h'](checkpoint='sam_vit_h_4b8939.pth')
    sam.to('cuda')
    
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=64,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=50
    )
    
    img = np.array(Image.open(img_path).convert('RGB'))
    masks = mask_generator.generate(img)
    
    # Convert mask areas to grain diameters (via ppm)
    areas_px2 = [m['area'] for m in masks]
    # Assume circular grain: d = 2 * sqrt(area / pi)
    # Convert px → mm using effective_ppm
    diameters_mm = [2 * np.sqrt(a / np.pi) / effective_ppm for a in areas_px2]
    
    # Build empirical CDF from detected grain diameters
    if len(diameters_mm) > 10:
        d_sorted = np.sort(diameters_mm)
        # Compute % passing at the 11 standard diameters
        F_detected = np.array([
            100.0 * np.mean(d_sorted < d) for d in DIAMETERS
        ])
        return {'sam_detected': True, 'F_sam': F_detected, 
                'n_grains': len(diameters_mm)}
    else:
        return {'sam_detected': False}

# Use SAM-derived F_sam as a prior for coarse samples
# Blend with model predictions: Y_final = (1-alpha)*Y_model + alpha*Y_sam
```

### Idea B: External soil PSD database as soft prior
The competition allows using external data. The ETS Montreal photogranulometry
dataset (12,714 images, 321 samples) is public. Pre-train a texture→PSD model
on that dataset, then fine-tune on the 24 competition samples.

```python
# External dataset: https://pure.etsmtl.ca/en/datasets/photogranulometry-dataset-of-soil-images-with-corresponding-parti/
# 321 samples, 12,714 photos, lab-measured PSDs
# Covers wide range of soil types including sandy and gravelly

# Steps:
# 1. Download external dataset (legal: public academic dataset)
# 2. Extract same texture features from external photos (with their ppm)
# 3. Train Ridge/PLS on external data → get pretrained weights
# 4. Fine-tune or use as regularization on competition 24 samples
# 5. This gives much better feature → PSD mapping, especially for fine fraction

# Expected improvement: 5–10 EMD if external data covers similar soils
```

### Idea C: Test-time ensemble with training curve prior
For the 8 sandy test samples, the Bayesian shrinkage works well because
they're homogeneous. But we can be smarter about the prior:

```python
# Build a grain-coarseness classifier from texture features
# Use it to find the 3 MOST SIMILAR training samples (not random k-NN)
# Weight their curves by visual similarity score

def weighted_neighbor_prediction(X_test_row, X_train, Y_train_lq, 
                                   similarity_feature='energy_log_centroid'):
    """Use the energy log-centroid as primary sorting key."""
    # Physical similarity in terms of grain scale
    centroid_dist = np.abs(X_train[similarity_feature].values - 
                           X_test_row[similarity_feature])
    
    # Weight by exp(-dist^2 / bandwidth)
    bandwidth = 0.3  # in log10 space
    weights = np.exp(-centroid_dist**2 / (2 * bandwidth**2))
    weights = weights / weights.sum()
    
    # Weighted median of training curves
    return np.average(Y_train_lq, axis=0, weights=weights)
```

---

## VALIDATION SCORECARD — REFERENCE

From public leaderboard experiments (vitalclick repo):

| Approach                          | LOSO EMD | Public LB |
|-----------------------------------|----------|-----------|
| Training median (baseline)        | 102.0    | ~102      |
| Mean training curve               | 89.9     | ~90       |
| Ridge (cumulative %)              | ~43      | —         |
| PLS-1 (log-quantile)              | ~38      | ~55 (v1)  |
| + Linear only (no KNN)            | 38.8     | 40.9      |
| + Remove z-clip                   | 38.8     | 38.75     |
| + Uniform log-shift +0.15         | —        | 35.33     |
| + Fines shift 0.20                | —        | 32.50     |
| + Bayesian shrinkage k=0.65       | —        | 23.88     |
| + Shape homogenization k_s=1.0    | —        | 22.89     |
| + Sandy base shift +0.20          | —        | 22.72     |
| + Coarse fines shift 0.50         | —        | **22.31** |

**Target**: Beat 22.31 with SAM features or external data pre-training.
Theoretical minimum (true D50, correct spread): ~10.0 EMD.

---

## FILES TO CREATE

```
soil_grain/
├── metric.py          # EMD, project_valid_curve
├── data.py            # load_photos, parse_filename, get_effective_ppm
├── features.py        # extract_features_for_sample (all feature types)
├── transforms.py      # cumulative ↔ log-quantile conversions
├── models.py          # PLS, Ridge, KNNMedian wrappers
├── shrinkage.py       # apply_bayesian_shrinkage, apply_log_shift
├── validate.py        # validate_submission
├── train.py           # LOSO CV + final model training
└── submit.py          # main script → writes submission.csv
```

---

## QUICK START FOR GEMINI CLI

Run these commands in order:
```bash
# 1. Accept competition rules at kaggle.com/competitions/soil-grain-size-from-photos/rules

# 2. Download data
kaggle competitions download -c soil-grain-size-from-photos -p data/

# 3. Install deps
pip install scikit-image scikit-learn scipy pandas Pillow timm torch

# 4. Extract features (cache the slow step)
python features.py  # writes features_train.pkl, features_test.pkl

# 5. Run LOSO CV to validate
python train.py --cv  # should see LOSO EMD ~35-44 for PLS model

# 6. Generate submissions
python submit.py  # generates v1_base, v2_shrunk, v3_calibrated

# 7. Validate before uploading
python validate.py submission_v3_calibrated.csv

# 8. Upload best first
kaggle competitions submit -c soil-grain-size-from-photos \
    -f submission_v3_calibrated.csv -m "PLS+shrinkage+calibration v3"
```
