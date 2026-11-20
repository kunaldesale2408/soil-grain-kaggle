"""
EXP029: Weibull Parametric Optical Granulometry Model
Inspired by GRAI3 (Leibold & Soranzo, Computers and Geotechnics 2026).

Instead of directly predicting 11 correlated, noisy, non-monotonic sieve fractions,
this model estimates the geotechnical Rosin-Rammler / Weibull cumulative parameters:
    F(d) = 100 * (1 - exp(-(d / lambda)^k))
where:
    lambda: scale parameter (characteristic diameter d_63.2 in mm)
    k: shape parameter (gradation uniformity / slope)

Target parameterization:
    y_1 = log10(lambda)
    y_2 = log(k)

Features: 33 physical granulometry features (Laplacian pyramid octaves, morphological
openings, local roughness, and particle segmentation > 2mm) resampled to 4.0 px/mm.
Feature selection: Domain-invariant filter (|z| <= 3.5 across test cameras).
Cross-Validation: Identical 4-fold Sample-Level CV from data/folds.csv.
Metric: Official Log-Weighted Earth Mover's Distance.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor

# Sieve support diameters and log weights
DIAMETERS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
SIEVES_STR = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
LOG_D = np.log10(DIAMETERS)

# Compute official metric trapezoidal log-weights
LOG_WEIGHTS = np.zeros(len(DIAMETERS))
LOG_WEIGHTS[0] = 0.5 * (LOG_D[1] - LOG_D[0])
for i in range(1, len(DIAMETERS) - 1):
    LOG_WEIGHTS[i] = 0.5 * (LOG_D[i+1] - LOG_D[i-1])
LOG_WEIGHTS[-1] = 0.5 * (LOG_D[-1] - LOG_D[-2])

def log_emd(pred, target):
    return np.sum(LOG_WEIGHTS * np.abs(pred - target))

def weibull_cdf(d, lambd, k):
    return 100.0 * (1.0 - np.exp(- (d / lambd)**k))

def main():
    exp_dir = 'experiments/EXP029_weibull_parametric_granulometry'
    os.makedirs(exp_dir, exist_ok=True)
    
    # Load cached physical features from EXP024
    feat_cache = 'experiments/EXP024_physical_patch_granulometry/cache/features_exp024.pkl'
    with open(feat_cache, 'rb') as f:
        data = pickle.load(f)
        
    X_train = np.asarray(data['X_train'])
    X_test = np.asarray(data['X_test'])
    train_ids = list(data['train_ids'])
    test_ids = list(data['test_ids'])
    Y_train = np.asarray(data['Y_train'])
    feature_names = data['feature_names']
    
    # Load folds
    folds_df = pd.read_csv('data/folds.csv')
    fold_map = dict(zip(folds_df['sample_id'], folds_df['fold']))
    folds = np.array([fold_map[sid] for sid in train_ids])
    
    # Fit true Weibull parameters for each training sample
    print("Fitting ground truth Weibull parameters on 24 training soils...")
    train_weibull = []
    fit_errors = []
    for i in range(len(Y_train)):
        y = Y_train[i]
        def loss(p):
            return log_emd(weibull_cdf(DIAMETERS, p[0], p[1]), y)
        res = minimize(loss, [1.0, 1.0], bounds=[(1e-4, 50.0), (0.1, 5.0)], method='L-BFGS-B')
        best_p = res.x
        train_weibull.append(best_p)
        fit_errors.append(log_emd(weibull_cdf(DIAMETERS, *best_p), y))
        
    train_weibull = np.array(train_weibull)
    print(f"Ground Truth Weibull approximation mean EMD: {np.mean(fit_errors):.4f} EMD")
    
    # Target parameter space: log10(lambda), log(k)
    T_train = np.column_stack([np.log10(train_weibull[:, 0]), np.log(train_weibull[:, 1])])
    
    # Domain invariance filter
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)
    max_z = np.max(np.abs(X_te_sc), axis=0)
    feat_mask = max_z <= 3.5
    selected_features = [f for f, m in zip(feature_names, feat_mask) if m]
    print(f"Selected {len(selected_features)} / {len(feature_names)} domain-invariant features (|z| <= 3.5)")
    
    # Cross-validation with ensemble of PLS-2 + KNN-4 (Weibull space)
    unique_folds = np.unique(folds)
    oof_preds = np.zeros((len(train_ids), len(DIAMETERS)))
    oof_params = np.zeros((len(train_ids), 2))
    
    fold_emds = []
    for f in unique_folds:
        tr_idx = np.where(folds != f)[0]
        val_idx = np.where(folds == f)[0]
        
        X_tr = X_train[tr_idx][:, feat_mask]
        X_val = X_train[val_idx][:, feat_mask]
        
        sc = StandardScaler()
        X_tr_norm = sc.fit_transform(X_tr)
        X_val_norm = sc.transform(X_val)
        
        # 1. PLS-2
        pls = PLSRegression(n_components=2)
        pls.fit(X_tr_norm, T_train[tr_idx])
        pred_pls = pls.predict(X_val_norm)
        
        # 2. KNN-4
        knn_l = KNeighborsRegressor(n_neighbors=4, weights='distance')
        knn_k = KNeighborsRegressor(n_neighbors=4, weights='distance')
        knn_l.fit(X_tr_norm, T_train[tr_idx, 0])
        knn_k.fit(X_tr_norm, T_train[tr_idx, 1])
        pred_knn = np.column_stack([knn_l.predict(X_val_norm), knn_k.predict(X_val_norm)])
        
        # 3. Bayesian Ridge
        br_l = BayesianRidge()
        br_k = BayesianRidge()
        br_l.fit(X_tr_norm, T_train[tr_idx, 0])
        br_k.fit(X_tr_norm, T_train[tr_idx, 1])
        pred_br = np.column_stack([br_l.predict(X_val_norm), br_k.predict(X_val_norm)])
        
        # Hybrid blend in parameter space
        blend_params = 0.45 * pred_pls + 0.45 * pred_knn + 0.10 * pred_br
        oof_params[val_idx] = blend_params
        
        for i_v, param in zip(val_idx, blend_params):
            lambd = np.clip(10.0 ** param[0], 0.005, 50.0)
            k = np.clip(np.exp(param[1]), 0.2, 3.0)
            oof_preds[i_v] = weibull_cdf(DIAMETERS, lambd, k)
            
        fold_err = np.mean([log_emd(oof_preds[i], Y_train[i]) for i in val_idx])
        fold_emds.append(fold_err)
        print(f"  Fold {f}: EMD = {fold_err:.4f}")
        
    cv_mean = float(np.mean(fold_emds))
    cv_std = float(np.std(fold_emds))
    print(f"\n--> Overall CV EMD: {cv_mean:.4f} +/- {cv_std:.4f}")
    
    # Save OOF predictions
    oof_df = pd.DataFrame(oof_preds, columns=SIEVES_STR)
    oof_df.insert(0, 'sample_id', train_ids)
    oof_df.to_csv(os.path.join(exp_dir, 'cv_predictions.csv'), index=False)
    
    # Fit on full training set and predict test set
    sc_full = StandardScaler()
    X_tr_full = sc_full.fit_transform(X_train[:, feat_mask])
    X_te_full = sc_full.transform(X_test[:, feat_mask])
    
    pls_full = PLSRegression(n_components=2)
    pls_full.fit(X_tr_full, T_train)
    test_pls = pls_full.predict(X_te_full)
    
    knn_l_full = KNeighborsRegressor(n_neighbors=4, weights='distance')
    knn_k_full = KNeighborsRegressor(n_neighbors=4, weights='distance')
    knn_l_full.fit(X_tr_full, T_train[:, 0])
    knn_k_full.fit(X_tr_full, T_train[:, 1])
    test_knn = np.column_stack([knn_l_full.predict(X_te_full), knn_k_full.predict(X_te_full)])
    
    br_l_full = BayesianRidge()
    br_k_full = BayesianRidge()
    br_l_full.fit(X_tr_full, T_train[:, 0])
    br_k_full.fit(X_tr_full, T_train[:, 1])
    test_br = np.column_stack([br_l_full.predict(X_te_full), br_k_full.predict(X_te_full)])
    
    test_params = 0.45 * test_pls + 0.45 * test_knn + 0.10 * test_br
    
    test_preds = np.zeros((len(test_ids), len(DIAMETERS)))
    print("\n--- Pure Trained Test Set Predictions (Weibull Parametric) ---")
    for i, sid in enumerate(test_ids):
        lambd = np.clip(10.0 ** test_params[i, 0], 0.005, 50.0)
        k = np.clip(np.exp(test_params[i, 1]), 0.2, 3.0)
        curve = weibull_cdf(DIAMETERS, lambd, k)
        test_preds[i] = curve
        print(f"{sid[:26]:26s} | lambda={lambd:6.3f}mm | k={k:4.2f} | 0.063={curve[3]:4.1f}% | 2.0={curve[6]:4.1f}% | 20={curve[8]:4.1f}%")
        
    sub_pure_df = pd.DataFrame(test_preds, columns=SIEVES_STR)
    sub_pure_df.insert(0, 'sample_id', test_ids)
    sub_pure_df.to_csv(os.path.join(exp_dir, 'submission_EXP029_pure.csv'), index=False)
    
    # Save metrics and config
    metrics = {
        'cv_mean_emd': cv_mean,
        'cv_std_emd': cv_std,
        'fold_emds': fold_emds,
        'num_features_selected': int(np.sum(feat_mask)),
        'gt_weibull_fit_mean_emd': float(np.mean(fit_errors))
    }
    with open(os.path.join(exp_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
        
    config = {
        'experiment_id': 'EXP029',
        'model_name': 'Weibull Parametric Granulometry Hybrid (PLS-2 + KNN-4 + BayesianRidge)',
        'target_parameterization': ['log10(lambda)', 'log(k)'],
        'num_samples': len(train_ids),
        'domain_invariance_z_cutoff': 3.5,
        'selected_features': selected_features
    }
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
        
    print("\nEXP029 successfully executed and artifacts saved.")

if __name__ == '__main__':
    main()
