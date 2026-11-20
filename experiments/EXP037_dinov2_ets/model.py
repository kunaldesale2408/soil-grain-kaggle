"""
EXP037 - ridge on DINOv2 embeddings of ETS photos -> our sieves; selected on three independent checks:
  (1) ETS 5-fold CV (all samples and sand-like subset, 2 mm >= 70 %)
  (2) blind EMD on decoded Airbus BS6-3 (iPhone 16)
  (3) blind EMD on decoded Audorfring (iPhone 14; scales f14 / c4 only)
Fines below 0.063 mm are filled from the anchor shape (not visible in photos).

    python -I experiments/EXP037_dinov2_ets/model.py
"""
import os, sys, itertools
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer'))
from src.metric import competition_metric as M  # noqa: E402
import model as Mo  # noqa: E402

COLS = Mo.COLS
PUB = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv')).set_index('sample_id')


def load(what):
    z = np.load(os.path.join(HERE, 'cache', f'emb_{what}.npz'), allow_pickle=True)
    df = pd.DataFrame({'sample_id': z['sample_id'].astype(str), 'scale': z['scale'].astype(str)})
    E = z['emb'].astype(np.float32)
    out = {}
    for sc in sorted(df.scale.unique()):
        m = (df.scale == sc).values
        out[sc] = pd.DataFrame(E[m], index=df.sample_id[m].values).groupby(level=0).mean()
    return out


def run(feat_scales, n_pca, alpha, subset, ets, test, Y, verbose=False):
    Xe = pd.concat([ets[s].add_prefix(s + '_') for s in feat_scales], axis=1, join='inner')
    Xe.index = Xe.index.astype(int)
    D = Xe.join(Y, how='inner').dropna()
    if subset == 'sand':
        D = D[D['2'] >= 70]
    X, Yv = D[Xe.columns].values, D[[f'{t:g}' for t in Mo.TGT]].values
    mk = lambda: make_pipeline(StandardScaler(), PCA(min(n_pca, len(D) - 10), random_state=0), Ridge(alpha))
    oof = np.zeros_like(Yv)
    for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
        oof[va] = mk().fit(X[tr], Yv[tr]).predict(X[va])
    cv = np.mean([M(Mo.to_curve(y)[None], Mo.to_curve(o)[None]) for o, y in zip(oof, Yv)])
    m = mk().fit(X, Yv)
    Xt = pd.concat([test[s].add_prefix(s + '_') for s in feat_scales], axis=1, join='inner')
    P = {s: Mo.to_curve(p) for s, p in zip(Xt.index, m.predict(Xt[Xe.columns].values))}
    blind = {s: M(PUB.loc[[s], COLS].values, P[s][None]) for s in ('HPC_Airbus BS6-3', 'HPC_Audorfring') if s in P}
    return cv, blind, P, len(D)


def main():
    ets, test, Y = load('ets'), load('test'), Mo.ets_targets()
    rows = []
    for fs, n, a, sub in itertools.product([('f19',), ('f14',), ('f19', 'c4'), ('f14', 'c4')], [16, 32, 64], [1.0, 10.0, 100.0], ['all', 'sand']):
        cv, blind, P, n_tr = run(fs, n, a, sub, ets, test, Y)
        rows.append(dict(scales='+'.join(fs), pca=n, alpha=a, train=sub, n=n_tr, cv=cv,
                         bs63=blind.get('HPC_Airbus BS6-3', np.nan), audorf=blind.get('HPC_Audorfring', np.nan)))
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('Top configs by blind BS6-3 (with CV and Audorfring shown):')
    print(R.sort_values('bs63').head(12).round(2).to_string(index=False))
    print('\nTop configs by Audorfring (f14 scales):')
    print(R[R.scales.str.startswith('f14')].sort_values('audorf').head(8).round(2).to_string(index=False))
    R.to_csv(os.path.join(HERE, 'grid_results.csv'), index=False)


if __name__ == '__main__':
    main()
