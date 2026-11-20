import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, HuberRegressor, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

with open('experiments/EXP024_physical_patch_granulometry/cache/features_exp024.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = np.asarray(data['X_train'])
X_test = np.asarray(data['X_test'])
train_ids = list(data['train_ids'])
test_ids = list(data['test_ids'])
Y_train = np.asarray(data['Y_train'])

sieve_cols = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
diameters = np.array([float(c) for c in sieve_cols])
log_d = np.log10(diameters)
weights = np.zeros(len(diameters))
weights[0] = 0.5 * (log_d[1] - log_d[0])
for i in range(1, len(diameters) - 1):
    weights[i] = 0.5 * (log_d[i+1] - log_d[i-1])
weights[-1] = 0.5 * (log_d[-1] - log_d[-2])

def weibull_cdf(d, lambd, k):
    return 100.0 * (1.0 - np.exp(- (d / lambd)**k))

def emd(p, y):
    return np.sum(weights * np.abs(p - y))

# Step 1: Fit true Weibull parameters for each training sample
train_weibull = []
for i in range(len(Y_train)):
    y = Y_train[i]
    def loss(p):
        return emd(weibull_cdf(diameters, p[0], p[1]), y)
    res = minimize(loss, [1.0, 1.0], bounds=[(1e-4, 50.0), (0.1, 5.0)], method='L-BFGS-B')
    train_weibull.append([res.x[0], res.x[1]])

train_weibull = np.array(train_weibull)
# Transform targets to log space for regression
T_train = np.column_stack([np.log10(train_weibull[:, 0]), np.log(train_weibull[:, 1])])

# Load folds
folds_df = pd.read_csv('data/folds.csv')
fold_map = dict(zip(folds_df['sample_id'], folds_df['fold']))
folds = np.array([fold_map[sid] for sid in train_ids])

print(f"Features shape: {X_train.shape}")
print(f"Number of folds: {len(np.unique(folds))}")

# Domain invariance feature selection: compute z-scores on test vs train
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)
max_z = np.max(np.abs(X_te_sc), axis=0)
feat_mask = max_z <= 3.5
print(f"Selected {np.sum(feat_mask)} / {len(feat_mask)} domain-invariant features")

models = {
    'Ridge_alpha10': lambda: Ridge(alpha=10.0),
    'BayesianRidge': lambda: BayesianRidge(),
    'Huber': lambda: HuberRegressor(),
    'KNN3_distance': lambda: KNeighborsRegressor(n_neighbors=3, weights='distance'),
    'KNN4_distance': lambda: KNeighborsRegressor(n_neighbors=4, weights='distance'),
    'PLS2': lambda: PLSRegression(n_components=2),
    'PLS3': lambda: PLSRegression(n_components=3),
}

for name, model_fn in models.items():
    oof_preds = np.zeros((len(train_ids), len(diameters)))
    oof_params = np.zeros_like(T_train)
    
    for f in np.unique(folds):
        train_idx = np.where(folds != f)[0]
        val_idx = np.where(folds == f)[0]
        
        X_tr = X_train[train_idx][:, feat_mask]
        X_val = X_train[val_idx][:, feat_mask]
        
        sc = StandardScaler()
        X_tr_norm = sc.fit_transform(X_tr)
        X_val_norm = sc.transform(X_val)
        
        # Fit model on log_lambda and log_k
        if 'PLS' in name:
            m = model_fn()
            m.fit(X_tr_norm, T_train[train_idx])
            pred_params = m.predict(X_val_norm)
        else:
            # MultiOutput via separate models
            m1 = model_fn()
            m2 = model_fn()
            m1.fit(X_tr_norm, T_train[train_idx, 0])
            m2.fit(X_tr_norm, T_train[train_idx, 1])
            pred_params = np.column_stack([m1.predict(X_val_norm), m2.predict(X_val_norm)])
            
        oof_params[val_idx] = pred_params
        for v_i, param in zip(val_idx, pred_params):
            pred_lambd = 10.0 ** param[0]
            pred_k = np.exp(param[1])
            # Bound within physically plausible range
            pred_lambd = np.clip(pred_lambd, 0.001, 100.0)
            pred_k = np.clip(pred_k, 0.1, 5.0)
            oof_preds[v_i] = weibull_cdf(diameters, pred_lambd, pred_k)
            
    # Compute CV EMD
    fold_emds = []
    for f in np.unique(folds):
        val_idx = np.where(folds == f)[0]
        f_emd = np.mean([emd(oof_preds[i], Y_train[i]) for i in val_idx])
        fold_emds.append(f_emd)
    mean_emd = np.mean(fold_emds)
    std_emd = np.std(fold_emds)
    print(f"Model {name:20s} | CV EMD: {mean_emd:.4f} +/- {std_emd:.4f}")

print("\n=== Predicting Test Samples with Blend (50% PLS2 + 50% KNN4) ===")
# Fit on full train
m_pls = PLSRegression(n_components=2)
sc_full = StandardScaler()
X_tr_sc = sc_full.fit_transform(X_train[:, feat_mask])
X_te_sc = sc_full.transform(X_test[:, feat_mask])
m_pls.fit(X_tr_sc, T_train)
pls_test_params = m_pls.predict(X_te_sc)

m_knn1 = KNeighborsRegressor(n_neighbors=4, weights='distance')
m_knn2 = KNeighborsRegressor(n_neighbors=4, weights='distance')
m_knn1.fit(X_tr_sc, T_train[:, 0])
m_knn2.fit(X_tr_sc, T_train[:, 1])
knn_test_params = np.column_stack([m_knn1.predict(X_te_sc), m_knn2.predict(X_te_sc)])

blend_params = 0.5 * pls_test_params + 0.5 * knn_test_params

for i, sid in enumerate(test_ids):
    lambd = 10.0 ** blend_params[i, 0]
    k = np.exp(blend_params[i, 1])
    curve = weibull_cdf(diameters, lambd, k)
    print(f"{sid[:26]:26s} | lambda={lambd:6.3f}mm | k={k:4.2f} | 0.063={curve[3]:4.1f}% | 2.0={curve[6]:4.1f}% | 20={curve[8]:4.1f}%")
