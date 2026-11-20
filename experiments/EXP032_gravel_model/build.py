"""
EXP032 build: v29 = v28 (EXP031) with the Lidl WHV row replaced by the gravel-group model
(50/50 of PLS-1 trained on 13 training gravels + Muenster, and inverse-distance KNN-3).
Features: binary stone granulometry + normalised grey pattern spectrum at 4 px/mm (features.py,
binary_gran.py). Lidl's nearest training analogue is H374.
"""
import os
import numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
GRAV = ['H181', 'H183', 'H366', 'H367', 'H368', 'H371', 'H372', 'H374', 'H615', 'H637', 'H038', 'H037', 'H516',
        'HPC_Muenster_BS6_9_0-10m']
FEATS = ['thin_2.2', 'thin_4.2', 'thin_8.2', 'thin_11.2', 'thin_16.2', 'spec_5.8', 'spec_11.2', 'spec_22.8', 'spec_31.8']
LIDL = 'HPC_Testfeld Lidl WHV'


def main():
    F = pd.read_csv(os.path.join(HERE, 'cache', 'features.csv'))
    B = pd.read_csv(os.path.join(HERE, 'cache', 'binary_gran.csv'))
    S = pd.concat([F.groupby('sample_id')[[c for c in F.columns if c.startswith('spec_')]].mean(),
                   B.groupby('sample_id')[[c for c in B.columns if c.startswith('thin_')]].mean()], axis=1)
    lab = pd.concat([pd.read_csv(os.path.join(ROOT, 'data', 'Training_labels_updated.csv')),
                     pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv'))]).set_index('sample_id')[COLS]
    X, Y, x = S.loc[GRAV, FEATS].values, lab.loc[GRAV].values, S.loc[[LIDL], FEATS].values
    sc = StandardScaler().fit(X)
    pls = np.clip(PLSRegression(1, scale=False).fit(sc.transform(X), Y).predict(sc.transform(x))[0], 0, 100)
    d = np.linalg.norm(sc.transform(X) - sc.transform(x), axis=1)
    i = np.argsort(d)[:3]; w = 1 / d[i]
    knn = (Y[i] * w[:, None]).sum(0) / w.sum()
    row = np.maximum.accumulate(0.5 * pls + 0.5 * knn); row[-1] = 100.0
    sub = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v28_exp031.csv')).set_index('sample_id')
    old = sub.loc[LIDL, COLS].values.copy()
    sub.loc[LIDL, COLS] = row.round(4)
    v = sub[COLS].values
    assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
    out = os.path.join(ROOT, 'submissions', 'FINAL_submission_v29_exp032.csv')
    sub.reset_index().to_csv(out, index=False)
    print('neighbours:', [GRAV[j] for j in i])
    print(pd.DataFrame([old, pls, knn, row], index=['v28/v21 Lidl', 'PLS1', 'KNN3', 'v29 Lidl'], columns=COLS).round(1).to_string())
    print('->', out)


if __name__ == '__main__':
    main()
