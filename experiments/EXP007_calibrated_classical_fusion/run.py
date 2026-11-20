"""
EXP007: Calibrated Classical-Dominant Geotechnical Fusion.
Entrypoint script preserving the exact experiment execution code.
"""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, BASE_DIR)
from src.metric import competition_metric
from src.targets import cumulative_to_bins, bins_to_cumulative

cache = np.load(os.path.join(BASE_DIR, "scratch_repair_cache.npz"))
X_tr_exp4 = cache['X_tr_rep_exp4']
X_tr_dino = cache['X_tr_rep_dino']

folds_df = pd.read_csv(os.path.join(BASE_DIR, "data", "folds.csv")).set_index('sample_id')
sample_ids_train = sorted(folds_df.index.unique())
labels_df = pd.read_csv(os.path.join(BASE_DIR, "data", "Training_labels_updated.csv")).set_index('sample_id')
SIEVE_COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
Y_cum = labels_df.loc[sample_ids_train, SIEVE_COLS].values.astype(np.float64)
Y_bins = cumulative_to_bins(Y_cum)
folds = np.array([folds_df.loc[sid, 'fold'] for sid in sample_ids_train])

# EXP004
sc_e4 = StandardScaler()
X_tr_e4_sc = sc_e4.fit_transform(X_tr_exp4)
oof_e4 = np.zeros_like(Y_bins)
for f in range(4):
    reg = Ridge(alpha=50.0).fit(X_tr_e4_sc[folds!=f], Y_bins[folds!=f])
    oof_e4[folds==f] = reg.predict(X_tr_e4_sc[folds==f])
oof_e4_cum = bins_to_cumulative(oof_e4)

# DINOv2
sc_d = StandardScaler()
X_tr_d_sc = sc_d.fit_transform(X_tr_dino)
oof_d = np.zeros_like(Y_bins)
for f in range(4):
    pca = PCA(n_components=4, random_state=42)
    reg = Ridge(alpha=10.0).fit(pca.fit_transform(X_tr_d_sc[folds!=f]), Y_bins[folds!=f])
    oof_d[folds==f] = reg.predict(pca.transform(X_tr_d_sc[folds==f]))
oof_d_cum = bins_to_cumulative(oof_d)

oof_blend_cum = 0.75 * oof_e4_cum + 0.25 * oof_d_cum
score = competition_metric(Y_cum, oof_blend_cum)
print(f"EXP007 Verified OOF EMD: {score:.4f}")
