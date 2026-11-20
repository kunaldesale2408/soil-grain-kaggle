"""
EXP016 Execution Script: Log-Quantile Regression with Multi-Scale Physical Features,
Camera Feature Outlier Rejection, PLS/KNN Ensembling, and Bayesian Prior Shrinkage.
"""

from typing import Dict, List, Tuple
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = r"D:\Kaggle\soil-grain-kaggle"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.metric import competition_metric, log_weighted_emd, validate_predictions, COLUMN_NAMES
from src.data_loader import build_image_catalog, TARGET_COLUMNS

try:
    from .transforms import (
        DEFAULT_PERCENTILES,
        cumulative_to_log_quantile,
        log_quantile_to_cumulative,
        project_valid_curve
    )
    from .features import build_or_load_features
    from .models import LogQuantilePLS, LogQuantileKNNMedian, LogQuantileRidge
    from .shrinkage import (
        classify_sample_coarseness,
        apply_bayesian_shrinkage,
        apply_log_shift,
        enforce_geological_bounds
    )
except ImportError:
    from transforms import (
        DEFAULT_PERCENTILES,
        cumulative_to_log_quantile,
        log_quantile_to_cumulative,
        project_valid_curve
    )
    from features import build_or_load_features
    from models import LogQuantilePLS, LogQuantileKNNMedian, LogQuantileRidge
    from shrinkage import (
        classify_sample_coarseness,
        apply_bayesian_shrinkage,
        apply_log_shift,
        enforce_geological_bounds
    )

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(EXP_DIR, "config.json")
CACHE_PATH = os.path.join(EXP_DIR, "cache", "features_exp016.pkl")
SUBMISSIONS_DIR = os.path.join(r"D:\Kaggle\soil-grain-kaggle", "submissions")
FOLDS_PATH = os.path.join(r"D:\Kaggle\soil-grain-kaggle", "data", "folds.csv")
SAMPLE_SUB_PATH = os.path.join(r"D:\Kaggle\soil-grain-kaggle", "data", "sample_submission.csv")


def drop_camera_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    z_threshold: float = 3.5
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Identifies and drops features where test values are extreme outliers (z > threshold)
    relative to the training distribution. These encode camera sensor fingerprints.
    """
    # Filter out columns with NaNs and align column order exactly
    common_cols = sorted(list(set(X_train.columns) & set(X_test.columns)))
    valid_cols = [c for c in common_cols if not X_train[c].isna().any() and not X_test[c].isna().any()]
    if len(common_cols) - len(valid_cols) > 0:
        print(f"Dropped {len(common_cols) - len(valid_cols)} columns with NaN values: {set(common_cols) - set(valid_cols)}")
    X_train = X_train[valid_cols]
    X_test = X_test[valid_cols]

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_te_scaled = scaler.transform(X_test)

    X_te_df = pd.DataFrame(X_te_scaled, columns=valid_cols)
    test_max_z = X_te_df.abs().max(axis=0)

    good_cols = test_max_z[test_max_z <= z_threshold].index.tolist()
    dropped_cols = test_max_z[test_max_z > z_threshold].index.tolist()

    print(f"Camera Feature Selection: Kept {len(good_cols)}/{len(valid_cols)} features.")
    if dropped_cols:
        print(f"Dropped {len(dropped_cols)} camera-encoding features with max |z| > {z_threshold}:")
        for col in dropped_cols:
            print(f"  - {col}: max test |z| = {test_max_z[col]:.2f}")

    return X_train[good_cols], X_test[good_cols], good_cols


def run_4fold_cv(
    X: pd.DataFrame,
    Y: np.ndarray,
    sample_ids: List[str],
    folds_map: Dict[str, int],
    percentiles: np.ndarray
) -> Dict[str, any]:
    """
    Evaluates models using strict 4-Fold Stratified GroupKFold (6 samples per fold).
    """
    folds = np.array([folds_map[sid] for sid in sample_ids])
    n_folds = 4
    N = len(sample_ids)

    # Predictions containers
    preds_pls = np.zeros_like(Y)
    preds_knn = np.zeros_like(Y)
    preds_ridge = np.zeros_like(Y)
    preds_ensemble = np.zeros_like(Y)
    preds_median = np.zeros_like(Y)

    fold_scores = {'pls': [], 'knn': [], 'ridge': [], 'ensemble': [], 'median': []}

    for f in range(n_folds):
        val_mask = (folds == f)
        train_mask = ~val_mask

        X_tr, Y_tr = X[train_mask].values, Y[train_mask]
        X_va, Y_va = X[val_mask].values, Y[val_mask]

        # 1. Baseline median
        med_curve = np.median(Y_tr, axis=0)
        preds_median[val_mask] = np.tile(med_curve, (np.sum(val_mask), 1))

        # 2. PLS-3
        model_pls = LogQuantilePLS(n_components=3, percentiles=percentiles)
        model_pls.fit(X_tr, Y_tr)
        p_pls = model_pls.predict(X_va)
        preds_pls[val_mask] = p_pls

        # 3. KNN-3
        model_knn = LogQuantileKNNMedian(k=3, percentiles=percentiles)
        model_knn.fit(X_tr, Y_tr)
        p_knn = model_knn.predict(X_va)
        preds_knn[val_mask] = p_knn

        # 4. Ridge
        model_ridge = LogQuantileRidge(alpha=1.0, percentiles=percentiles)
        model_ridge.fit(X_tr, Y_tr)
        p_ridge = model_ridge.predict(X_va)
        preds_ridge[val_mask] = p_ridge

        # 5. Ensemble (50% PLS + 50% KNN in log-quantile space)
        lq_pls = model_pls.predict_lq(X_va)
        lq_knn = model_knn.predict_lq(X_va)
        lq_ens = 0.5 * lq_pls + 0.5 * lq_knn
        p_ens = log_quantile_to_cumulative(lq_ens, percentiles=percentiles)
        preds_ensemble[val_mask] = p_ens

        # Fold metrics
        fold_scores['median'].append(competition_metric(Y_va, preds_median[val_mask]))
        fold_scores['pls'].append(competition_metric(Y_va, p_pls))
        fold_scores['knn'].append(competition_metric(Y_va, p_knn))
        fold_scores['ridge'].append(competition_metric(Y_va, p_ridge))
        fold_scores['ensemble'].append(competition_metric(Y_va, p_ens))

    results = {}
    for m in ['median', 'pls', 'knn', 'ridge', 'ensemble']:
        scores = fold_scores[m]
        results[m] = {
            'oof_emd_step': float(competition_metric(Y, eval(f'preds_{m}'))),
            'oof_emd_trap': float(log_weighted_emd(Y, eval(f'preds_{m}'), method='trapezoid')),
            'fold_scores': [float(s) for s in scores],
            'cv_mean': float(np.mean(scores)),
            'cv_std': float(np.std(scores))
        }

    return results, preds_ensemble


def run_loso_cv(
    X: pd.DataFrame,
    Y: np.ndarray,
    sample_ids: List[str],
    percentiles: np.ndarray
) -> Dict[str, float]:
    """
    Leave-One-Sample-Out (LOSO) Cross-Validation across all N=24 samples
    for direct benchmarking against literature scorecard.
    """
    N = len(sample_ids)
    preds_pls = np.zeros_like(Y)
    preds_knn = np.zeros_like(Y)
    preds_ens = np.zeros_like(Y)

    for i in range(N):
        train_idx = [j for j in range(N) if j != i]
        val_idx = [i]

        X_tr, Y_tr = X.iloc[train_idx].values, Y[train_idx]
        X_va, Y_va = X.iloc[val_idx].values, Y[val_idx]

        model_pls = LogQuantilePLS(n_components=3, percentiles=percentiles)
        model_pls.fit(X_tr, Y_tr)
        lq_pls = model_pls.predict_lq(X_va)
        preds_pls[i] = log_quantile_to_cumulative(lq_pls, percentiles=percentiles)

        model_knn = LogQuantileKNNMedian(k=3, percentiles=percentiles)
        model_knn.fit(X_tr, Y_tr)
        lq_knn = model_knn.predict_lq(X_va)
        preds_knn[i] = log_quantile_to_cumulative(lq_knn, percentiles=percentiles)

        lq_ens = 0.5 * lq_pls + 0.5 * lq_knn
        preds_ens[i] = log_quantile_to_cumulative(lq_ens, percentiles=percentiles)

    return {
        'pls_loso_emd_step': float(competition_metric(Y, preds_pls)),
        'pls_loso_emd_trap': float(log_weighted_emd(Y, preds_pls, method='trapezoid')),
        'knn_loso_emd_step': float(competition_metric(Y, preds_knn)),
        'knn_loso_emd_trap': float(log_weighted_emd(Y, preds_knn, method='trapezoid')),
        'ensemble_loso_emd_step': float(competition_metric(Y, preds_ens)),
        'ensemble_loso_emd_trap': float(log_weighted_emd(Y, preds_ens, method='trapezoid'))
    }


def save_submission(
    y_pred: np.ndarray,
    test_ids: List[str],
    out_path: str
) -> pd.DataFrame:
    """Validates predictions and writes valid Kaggle submission CSV."""
    validate_predictions(y_pred, name="Submission", check_monotonic=True, check_endpoint=True)

    # Verify match with sample_submission.csv
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    expected_ids = sample_sub['sample_id'].tolist()
    assert len(test_ids) == len(expected_ids), f"Test size mismatch: {len(test_ids)} vs {len(expected_ids)}"

    # Reorder if necessary
    sub_df = pd.DataFrame(y_pred, columns=COLUMN_NAMES, index=test_ids)
    sub_df = sub_df.loc[expected_ids].reset_index()
    sub_df.rename(columns={'index': 'sample_id'}, inplace=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    print(f"Saved submission: {out_path} ({len(sub_df)} rows)")
    return sub_df


def main():
    start_time = time.time()
    print("=" * 70)
    print("EXP016: Log-Quantile Regression with Multi-Scale Physical Features & Bayesian Shrinkage")
    print("=" * 70)

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    percentiles = np.linspace(5, 95, cfg.get("n_percentiles", 19))
    catalog = build_image_catalog()

    # 1. Feature extraction / load
    X_train_raw, Y_train, train_ids, X_test_raw, test_ids = build_or_load_features(
        catalog=catalog,
        cache_path=CACHE_PATH,
        augment_train=cfg.get("camera_augmentations", True)
    )

    print(f"Extracted features: Train {X_train_raw.shape}, Test {X_test_raw.shape}")

    # 2. Camera feature outlier rejection
    z_thresh = cfg.get("camera_outlier_z_thresh", 3.5)
    X_train, X_test, kept_features = drop_camera_features(
        X_train_raw, X_test_raw, z_threshold=z_thresh
    )

    # 3. Validation: 4-Fold Stratified GroupKFold
    folds_df = pd.read_csv(FOLDS_PATH).set_index('sample_id')['fold'].to_dict()
    cv_results, oof_ensemble = run_4fold_cv(
        X=X_train,
        Y=Y_train,
        sample_ids=train_ids,
        folds_map=folds_df,
        percentiles=percentiles
    )

    print("\n" + "-" * 50)
    print("4-FOLD CV RESULTS (Locked Stratified Folds):")
    for m, res in cv_results.items():
        print(f"  {m.upper():10s}: CV Mean={res['cv_mean']:.4f} +/- {res['cv_std']:.4f} | OOF Step={res['oof_emd_step']:.4f} | OOF Trap={res['oof_emd_trap']:.4f}")
    print("-" * 50)

    # 4. Validation: Leave-One-Sample-Out (LOSO)
    loso_results = run_loso_cv(
        X=X_train,
        Y=Y_train,
        sample_ids=train_ids,
        percentiles=percentiles
    )
    print("\nLOSO CV RESULTS (N=24 samples):")
    for k, v in loso_results.items():
        print(f"  {k:25s}: {v:.4f}")

    # 5. Train Final Models on all 24 samples
    print("\nTraining final production models on all 24 training samples...")
    X_tr_all = X_train.values
    X_te_all = X_test.values

    model_pls = LogQuantilePLS(n_components=cfg.get("pls_components", 3), percentiles=percentiles)
    model_pls.fit(X_tr_all, Y_train)
    Y_pred_pls_test_lq = model_pls.predict_lq(X_te_all)

    model_knn = LogQuantileKNNMedian(k=cfg.get("knn_k", 3), percentiles=percentiles)
    model_knn.fit(X_tr_all, Y_train)
    Y_pred_knn_test_lq = model_knn.predict_lq(X_te_all)

    # 50/50 Ensemble in log-quantile space
    Y_pred_ens_test_lq = 0.5 * Y_pred_pls_test_lq + 0.5 * Y_pred_knn_test_lq
    Y_pred_v1_base = log_quantile_to_cumulative(Y_pred_ens_test_lq, percentiles=percentiles)

    # 6. Apply Bayesian Prior Shrinkage (k_loc=0.65, k_shape=1.0)
    shrink_cfg = cfg.get("bayesian_shrinkage", {})
    k_loc = shrink_cfg.get("k_location", 0.65)
    k_shp = shrink_cfg.get("k_shape", 1.0)
    print(f"\nApplying Bayesian Shrinkage (k_location={k_loc}, k_shape={k_shp})...")
    Y_pred_v2_shrunk = apply_bayesian_shrinkage(
        Y_pred_cumulative=Y_pred_v1_base,
        Y_train_cumulative=Y_train,
        k_location=k_loc,
        k_shape=k_shp,
        percentiles=percentiles
    )

    # 7. Apply Optical Log-Shift Calibration
    calib_cfg = cfg.get("calibration_shift", {})
    print("Applying Optical Log-Shift Calibration...")
    Y_pred_v3_calibrated = apply_log_shift(
        Y_pred_cumulative=Y_pred_v2_shrunk,
        shift_sandy=calib_cfg.get("shift_sandy", 0.20),
        shift_coarse=calib_cfg.get("shift_coarse", 0.35),
        shift_fines_sandy=calib_cfg.get("shift_fines_sandy", 0.65),
        shift_fines_coarse=calib_cfg.get("shift_fines_coarse", 0.50),
        percentiles=percentiles
    )

    # 8. Apply Geological Boundary Enforcement
    geo_cfg = cfg.get("geological_bounds", {})
    print("Applying Geological Physical Bounds (no large stones in borehole sands)...")
    Y_pred_v4_locked = enforce_geological_bounds(
        Y_pred_cumulative=Y_pred_v3_calibrated,
        sandy_max_stones_20mm=geo_cfg.get("sandy_max_stones_20mm", 0.5),
        sandy_max_stones_63mm=geo_cfg.get("sandy_max_stones_63mm", 0.0)
    )

    # 9. Deliverables: Save candidate submissions
    sub_v1_path = os.path.join(SUBMISSIONS_DIR, "submission_EXP016_v1_base.csv")
    sub_v2_path = os.path.join(SUBMISSIONS_DIR, "submission_EXP016_v2_shrunk.csv")
    sub_v3_path = os.path.join(SUBMISSIONS_DIR, "submission_EXP016_v3_calibrated.csv")
    sub_v4_path = os.path.join(SUBMISSIONS_DIR, "submission_EXP016_v4_geotech_locked.csv")

    save_submission(Y_pred_v1_base, test_ids, sub_v1_path)
    save_submission(Y_pred_v2_shrunk, test_ids, sub_v2_path)
    save_submission(Y_pred_v3_calibrated, test_ids, sub_v3_path)
    save_submission(Y_pred_v4_locked, test_ids, sub_v4_path)

    # Also mirror v3 / v4 as final candidate
    final_sub_path = os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v14_exp016.csv")
    save_submission(Y_pred_v4_locked, test_ids, final_sub_path)

    # Save OOF predictions
    oof_df = pd.DataFrame(oof_ensemble, columns=COLUMN_NAMES, index=train_ids)
    oof_df.index.name = 'sample_id'
    oof_path = os.path.join(EXP_DIR, "cv_predictions.csv")
    oof_df.to_csv(oof_path)

    # Save comprehensive metrics JSON
    metrics = {
        'experiment_id': 'EXP016',
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'runtime_seconds': round(time.time() - start_time, 2),
        'n_features_raw': int(X_train_raw.shape[1]),
        'n_features_kept': len(kept_features),
        'kept_features': kept_features,
        'cv_4fold': cv_results,
        'cv_loso': loso_results
    }
    with open(os.path.join(EXP_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 70)
    print(f"EXP016 COMPLETE! Total runtime: {time.time() - start_time:.2f}s")
    print(f"Locked 4-Fold CV Ensemble: {cv_results['ensemble']['cv_mean']:.4f} +/- {cv_results['ensemble']['cv_std']:.4f}")
    print(f"LOSO CV Ensemble (Step):   {loso_results['ensemble_loso_emd_step']:.4f}")
    print(f"LOSO CV Ensemble (Trap):   {loso_results['ensemble_loso_emd_trap']:.4f}")
    print(f"Production candidate saved: {final_sub_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
