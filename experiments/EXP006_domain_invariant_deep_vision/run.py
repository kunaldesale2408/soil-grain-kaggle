"""
EXP006: Domain-Invariant Deep Foundation Features & Geotechnical Texture Ensemble.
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

EXP_DIR = os.path.dirname(__file__)
feats_path = os.path.join(EXP_DIR, "features_cache.npz")
cache = np.load(feats_path)

X_tr_rgb = cache['X_tr_rgb']
X_te_rgb = cache['X_te_rgb']
X_tr_gray = cache['X_tr_gray']
X_te_gray = cache['X_te_gray']
X_tr_geo = cache['X_tr_geo']
X_te_geo = cache['X_te_geo']

folds_df = pd.read_csv(os.path.join(BASE_DIR, "data", "folds.csv")).set_index('sample_id')
sample_ids_train = sorted(folds_df.index.unique())
labels_df = pd.read_csv(os.path.join(BASE_DIR, "data", "Training_labels_updated.csv")).set_index('sample_id')
SIEVE_COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
Y_cum = labels_df.loc[sample_ids_train, SIEVE_COLS].values.astype(np.float64)
Y_bins = cumulative_to_bins(Y_cum)
folds = np.array([folds_df.loc[sid, 'fold'] for sid in sample_ids_train])

# Pipeline 1: RGB DINOv2
pca1 = PCA(n_components=2, random_state=42)
X_tr_p1 = pca1.fit_transform(StandardScaler().fit_transform(X_tr_rgb))
oof_p1 = np.zeros_like(Y_bins)
for f in range(4):
    reg = Ridge(alpha=5.0).fit(X_tr_p1[folds!=f], Y_bins[folds!=f])
    oof_p1[folds==f] = reg.predict(X_tr_p1[folds==f])
oof1_cum = bins_to_cumulative(oof_p1)

# Pipeline 2: Grayscale DINOv2
pca2 = PCA(n_components=2, random_state=42)
X_tr_p2 = pca2.fit_transform(StandardScaler().fit_transform(X_tr_gray))
oof_p2 = np.zeros_like(Y_bins)
for f in range(4):
    reg = Ridge(alpha=5.0).fit(X_tr_p2[folds!=f], Y_bins[folds!=f])
    oof_p2[folds==f] = reg.predict(X_tr_p2[folds==f])
oof2_cum = bins_to_cumulative(oof_p2)

# Pipeline 3: Geotechnical Texture
X_tr_p3 = StandardScaler().fit_transform(X_tr_geo)
oof_p3 = np.zeros_like(Y_bins)
for f in range(4):
    reg = Ridge(alpha=30.0).fit(X_tr_p3[folds!=f], Y_bins[folds!=f])
    oof_p3[folds==f] = reg.predict(X_tr_p3[folds==f])
oof3_cum = bins_to_cumulative(oof_p3)

oof_blend_cum = 0.50 * oof1_cum + 0.30 * oof2_cum + 0.20 * oof3_cum
score = competition_metric(Y_cum, oof_blend_cum)
print(f"EXP006 Tri-Fusion Verified OOF EMD: {score:.4f}")
