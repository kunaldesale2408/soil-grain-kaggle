"""
EXP011 Entrypoint: Full Geotechnical Physics Calibration.
"""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, BASE_DIR)
from src.metric import competition_metric
from src.targets import cumulative_to_bins, bins_to_cumulative

cache = np.load(os.path.join(BASE_DIR, "scratch_repair_cache.npz"))
X_tr_exp4 = cache['X_tr_rep_exp4']

folds_df = pd.read_csv(os.path.join(BASE_DIR, "data", "folds.csv")).set_index('sample_id')
sample_ids_train = sorted(folds_df.index.unique())
labels_df = pd.read_csv(os.path.join(BASE_DIR, "data", "Training_labels_updated.csv")).set_index('sample_id')
SIEVE_COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
Y_cum = labels_df.loc[sample_ids_train, SIEVE_COLS].values.astype(np.float64)
Y_bins = cumulative_to_bins(Y_cum)
folds = np.array([folds_df.loc[sid, 'fold'] for sid in sample_ids_train])

sc = StandardScaler()
X_tr_sc = sc.fit_transform(X_tr_exp4)
oof = np.zeros_like(Y_bins)
for f in range(4):
    reg = Ridge(alpha=50.0).fit(X_tr_sc[folds!=f], Y_bins[folds!=f])
    oof[folds==f] = reg.predict(X_tr_sc[folds==f])

oof_base = bins_to_cumulative(oof)
# Apply physical laws
for i in range(len(oof_base)):
    f063 = oof_base[i, 3]
    f2 = oof_base[i, 6]
    if f063 > 30.0 or f2 > 65.0:
        target_f2 = min(max(f2, 75.0 + 0.5 * (f063 - 30.0) / 30.0 * 20.0), 98.0)
        oof_base[i, 6] = max(oof_base[i, 6], target_f2)
        oof_base[i, 5] = max(oof_base[i, 5], oof_base[i, 3] + 0.65 * (oof_base[i, 6] - oof_base[i, 3]))
        oof_base[i, 4] = max(oof_base[i, 4], oof_base[i, 3] + 0.35 * (oof_base[i, 5] - oof_base[i, 3]))
        oof_base[i, 8] = max(oof_base[i, 8], 99.5)
        oof_base[i, 7] = max(oof_base[i, 7], 97.5)
        c_02 = max(oof_base[i, 2], 0.42 * f063)
        c_0063 = max(oof_base[i, 1], 0.19 * f063)
        c_002 = max(oof_base[i, 0], 0.09 * f063)
        oof_base[i, 0] = c_002
        oof_base[i, 1] = max(c_0063, oof_base[i, 0])
        oof_base[i, 2] = min(max(c_02, oof_base[i, 1]), f063)
    for j in range(1, 11):
        if oof_base[i, j] < oof_base[i, j-1]: oof_base[i, j] = oof_base[i, j-1]
    oof_base[i, 10] = 100.0

score = competition_metric(Y_cum, oof_base)
print(f"EXP011 Verified OOF EMD: {score:.4f}")
