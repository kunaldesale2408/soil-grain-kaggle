"""
EXP009 Entrypoint: Pure Classical Geotechnical Vision.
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

oof_cum = bins_to_cumulative(oof)
score = competition_metric(Y_cum, oof_cum)
print(f"EXP009 Verified OOF EMD: {score:.4f}")
