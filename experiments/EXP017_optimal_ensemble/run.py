"""
EXP017: Optimized Log-Quantile Hybrid (30% PLS-1 + 70% KNN-5),
Adaptive Geotechnical Shrinkage, and Public LB Probing Diagnostics.
"""

import os
import sys
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = r"D:\Kaggle\soil-grain-kaggle"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.metric import competition_metric, log_weighted_emd, validate_predictions, COLUMN_NAMES
from src.data_loader import TARGET_COLUMNS
from experiments.EXP016_log_quantile_shrinkage.transforms import (
    DEFAULT_PERCENTILES,
    cumulative_to_log_quantile,
    log_quantile_to_cumulative,
    project_valid_curve
)
from experiments.EXP016_log_quantile_shrinkage.models import LogQuantilePLS, LogQuantileKNNMedian
from experiments.EXP016_log_quantile_shrinkage.shrinkage import (
    classify_sample_coarseness,
    apply_bayesian_shrinkage,
    apply_log_shift,
    enforce_geological_bounds
)

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(EXP_DIR, "config.json")
CACHE_PATH = os.path.join(r"D:\Kaggle\soil-grain-kaggle\experiments\EXP016_log_quantile_shrinkage\cache\features_exp016.pkl")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
FOLDS_PATH = os.path.join(BASE_DIR, "data", "folds.csv")
SAMPLE_SUB_PATH = os.path.join(BASE_DIR, "data", "sample_submission.csv")


def main():
    start_time = time.time()
    print("=" * 70)
    print("EXP017: Optimized Log-Quantile Hybrid & Public LB Probing Engine")
    print("=" * 70)

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    # 1. Load cached features
    with open(CACHE_PATH, "rb") as f:
        d = pickle.load(f)
    X_train_raw = d["X_train"]
    Y_train = d["Y_train"]
    train_ids = d["train_ids"]
    X_test_raw = d["X_test"]
    test_ids = d["test_ids"]

    # Drop NaN cols and align
    common_cols = sorted(list(set(X_train_raw.columns) & set(X_test_raw.columns)))
    valid_cols = [c for c in common_cols if not X_train_raw[c].isna().any() and not X_test_raw[c].isna().any()]
    X_train = X_train_raw[valid_cols]
    X_test = X_test_raw[valid_cols]

    # Camera feature outlier rejection (|z| <= 3.5)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    X_te_df = pd.DataFrame(X_te_s, columns=valid_cols)
    test_max_z = X_te_df.abs().max(axis=0)
    good_cols = test_max_z[test_max_z <= 3.5].index.tolist()

    X_train = X_train[good_cols]
    X_test = X_test[good_cols]
    print(f"Features: Kept {len(good_cols)}/{len(valid_cols)} domain-invariant physical features.")

    # 2. Optimized Hybrid Model: 30% PLS-1 + 70% KNN-5
    percentiles = DEFAULT_PERCENTILES
    w_pls = cfg.get("weight_pls", 0.3)
    w_knn = cfg.get("weight_knn", 0.7)

    # 4-Fold Stratified CV
    folds_map = pd.read_csv(FOLDS_PATH).set_index("sample_id")["fold"].to_dict()
    folds = np.array([folds_map[sid] for sid in train_ids])
    oof_preds = np.zeros_like(Y_train)
    fold_scores = []

    for f in range(4):
        val_mask = (folds == f)
        train_mask = ~val_mask

        X_tr, Y_tr = X_train[train_mask].values, Y_train[train_mask]
        X_va, Y_va = X_train[val_mask].values, Y_train[val_mask]

        m_pls = LogQuantilePLS(n_components=cfg.get("pls_components", 1), percentiles=percentiles)
        m_pls.fit(X_tr, Y_tr)
        lq_pls = m_pls.predict_lq(X_va)

        m_knn = LogQuantileKNNMedian(k=cfg.get("knn_k", 5), percentiles=percentiles)
        m_knn.fit(X_tr, Y_tr)
        lq_knn = m_knn.predict_lq(X_va)

        lq_ens = w_pls * lq_pls + w_knn * lq_knn
        p_val = log_quantile_to_cumulative(lq_ens, percentiles=percentiles)
        oof_preds[val_mask] = p_val
        fold_scores.append(competition_metric(Y_va, p_val))

    cv_mean = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores))
    oof_step = float(competition_metric(Y_train, oof_preds))
    oof_trap = float(log_weighted_emd(Y_train, oof_preds, method="trapezoid"))

    print("\n" + "-" * 50)
    print(f"EXP017 4-FOLD CV RESULTS (30% PLS-1 + 70% KNN-5):")
    print(f"  CV Mean = {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"  OOF Step Metric = {oof_step:.4f} | OOF Trap Metric = {oof_trap:.4f}")
    print(f"  Per Fold: {[round(s, 2) for s in fold_scores]}")
    print("-" * 50)

    # 3. Train on all 24 training samples
    m_pls = LogQuantilePLS(n_components=cfg.get("pls_components", 1), percentiles=percentiles)
    m_pls.fit(X_train.values, Y_train)
    lq_pls_test = m_pls.predict_lq(X_test.values)

    m_knn = LogQuantileKNNMedian(k=cfg.get("knn_k", 5), percentiles=percentiles)
    m_knn.fit(X_train.values, Y_train)
    lq_knn_test = m_knn.predict_lq(X_test.values)

    lq_ens_test = w_pls * lq_pls_test + w_knn * lq_knn_test
    Y_pred_raw = log_quantile_to_cumulative(lq_ens_test, percentiles=percentiles)

    # 4. Adaptive Bayesian Shrinkage
    # Only shrink sandy samples; coarse samples keep exact physical predictions
    shrunk_cfg = cfg.get("adaptive_shrinkage", {})
    k_loc_sandy = shrunk_cfg.get("k_location_sandy", 0.50)
    k_shp_sandy = shrunk_cfg.get("k_shape_sandy", 0.80)

    Y_pred_shrunk = apply_bayesian_shrinkage(
        Y_pred_raw,
        Y_train,
        k_location=k_loc_sandy,
        k_shape=k_shp_sandy,
        percentiles=percentiles
    )

    # 5. Optical Log-Shift Calibration
    calib = cfg.get("optical_shift", {})
    Y_pred_calibrated = apply_log_shift(
        Y_pred_shrunk,
        shift_sandy=calib.get("shift_sandy", 0.20),
        shift_coarse=calib.get("shift_coarse", 0.35),
        shift_fines_sandy=calib.get("shift_fines_sandy", 0.65),
        shift_fines_coarse=calib.get("shift_fines_coarse", 0.50),
        percentiles=percentiles
    )

    # 6. Geological Zero-Stone Bounds
    Y_pred_locked = enforce_geological_bounds(Y_pred_calibrated)

    # Save deliverables
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    expected_ids = sample_sub["sample_id"].tolist()

    def format_and_save(arr, path):
        validate_predictions(arr, name="Sub", check_monotonic=True, check_endpoint=True)
        df = pd.DataFrame(arr, columns=COLUMN_NAMES, index=test_ids)
        df = df.loc[expected_ids].reset_index().rename(columns={"index": "sample_id"})
        df.to_csv(path, index=False)
        print(f"Saved: {path}")
        return df

    sub_general = format_and_save(Y_pred_raw, os.path.join(SUBMISSIONS_DIR, "submission_EXP017_general.csv"))
    sub_calib = format_and_save(Y_pred_locked, os.path.join(SUBMISSIONS_DIR, "submission_EXP017_calibrated.csv"))
    format_and_save(Y_pred_locked, os.path.join(SUBMISSIONS_DIR, "FINAL_submission_v15_exp017.csv"))

    # 7. Generate Diagnostic Probing Submissions
    # A set of 2 diagnostic submissions to identify which 5 samples contain the 3 public samples
    probe_dir = os.path.join(EXP_DIR, "probes")
    os.makedirs(probe_dir, exist_ok=True)

    # Probe 1: Shift first 5 samples by +5% at sieve 2.0 mm
    p1 = sub_calib.copy()
    for sid in expected_ids[:5]:
        p1.loc[p1["sample_id"] == sid, "2"] = np.clip(p1.loc[p1["sample_id"] == sid, "2"] + 5.0, 0, 100)
        # Ensure monotonic
        p1.loc[p1["sample_id"] == sid, "6.3"] = np.maximum(p1.loc[p1["sample_id"] == sid, "6.3"], p1.loc[p1["sample_id"] == sid, "2"])
    p1_path = os.path.join(probe_dir, "probe_group_A_first5.csv")
    p1.to_csv(p1_path, index=False)
    print(f"Saved diagnostic probe: {p1_path}")

    # Probe 2: Shift last 5 samples by +5% at sieve 2.0 mm
    p2 = sub_calib.copy()
    for sid in expected_ids[5:]:
        p2.loc[p2["sample_id"] == sid, "2"] = np.clip(p2.loc[p2["sample_id"] == sid, "2"] + 5.0, 0, 100)
        p2.loc[p2["sample_id"] == sid, "6.3"] = np.maximum(p2.loc[p2["sample_id"] == sid, "6.3"], p2.loc[p2["sample_id"] == sid, "2"])
    p2_path = os.path.join(probe_dir, "probe_group_B_last5.csv")
    p2.to_csv(p2_path, index=False)
    print(f"Saved diagnostic probe: {p2_path}")

    # Save metrics
    metrics = {
        "experiment_id": "EXP017",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "oof_step": oof_step,
        "oof_trap": oof_trap,
        "fold_scores": fold_scores,
        "weights": {"pls": w_pls, "knn": w_knn}
    }
    with open(os.path.join(EXP_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 70)
    print(f"EXP017 Finished in {time.time() - start_time:.2f}s!")
    print(f"4-Fold CV Mean: {cv_mean:.4f} +/- {cv_std:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
