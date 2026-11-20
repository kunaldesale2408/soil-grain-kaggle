"""
EXP039 - DINOv2 (f14) sand model with more ETS photos per sample (up to 4, different trays) and
test-time augmentation (96 tiles x 4 views). Compared with the EXP037 baseline on identical checks:
  ETS CV (GroupKFold by sample, sand-like 2 mm >= 70 %), blind Airbus BS6-3, blind Audorfring (raw and
  anchored with the BS6-3 offset).
Training modes: 'mean' = one row per sample (photo embeddings averaged); 'rows' = one row per photo.

    python -I experiments/EXP039_dinov2_more_data/model.py
"""
import os, sys, itertools, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, 'experiments', 'EXP037_dinov2_ets', 'cache')      # test embeddings
# all 865 ETS photos (EXP037's 290 + 575 extra f14 rows). Kept here so EXP037's own cache stays
# exactly as v34 was built from it (EXP037.load() averages every photo in its file).
ETS_ALL = os.path.join(HERE, 'cache', 'emb_ets_all865.npz')
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer'))
from src.metric import competition_metric as M  # noqa: E402
import model as Mo  # noqa: E402

COLS = Mo.COLS
PUB = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv')).set_index('sample_id')
TG = [f'{t:g}' for t in Mo.TGT]


def load_rows(fname, scale='f14'):
    z = np.load(os.path.join(CACHE, fname), allow_pickle=True)    # absolute fname overrides CACHE
    m = z['scale'].astype(str) == scale
    return pd.DataFrame(z['emb'][m].astype(np.float32), index=z['sample_id'][m].astype(str)), z['fname'][m].astype(str)


def evaluate(train_rows, test_emb, mode, n_pca, alpha, Y, max_photos=None, sand_thr=70.0):
    R = train_rows.copy(); R.index = R.index.astype(int)
    R = R[R.index.isin(Y.index[Y['2'] >= sand_thr])]
    if max_photos:
        R = R.groupby(level=0).head(max_photos)
    if mode == 'mean':
        R = R.groupby(level=0).mean()
    X, g = R.values, R.index.values
    Yv = Y.loc[R.index, TG].values
    mk = lambda: make_pipeline(StandardScaler(), PCA(n_pca, random_state=0), Ridge(alpha))
    oof = np.zeros_like(Yv)
    for tr, va in GroupKFold(5).split(X, groups=g):
        oof[va] = mk().fit(X[tr], Yv[tr]).predict(X[va])
    per = pd.Series([M(Mo.to_curve(y)[None], Mo.to_curve(o)[None]) for o, y in zip(oof, Yv)], index=g)
    cv = per.groupby(level=0).mean().mean()                       # per sample, then mean
    m = mk().fit(X, Yv)
    P = {s: Mo.to_curve(p) for s, p in zip(test_emb.index, m.predict(test_emb.values))}
    t = lambda s: PUB.loc[[s], COLS].values
    off = Mo.ANCHOR - P['HPC_Airbus BS6-3']
    au_anc = np.maximum.accumulate(np.clip(P['HPC_Audorfring'] + off, 0, 100)); au_anc[-1] = 100
    return dict(cv=cv, bs63=M(t('HPC_Airbus BS6-3'), P['HPC_Airbus BS6-3'][None]),
                audorf=M(t('HPC_Audorfring'), P['HPC_Audorfring'][None]),
                audorf_anch=M(t('HPC_Audorfring'), au_anc[None]), n_rows=len(R)), P


def main():
    Y = Mo.ets_targets()
    ets, _ = load_rows(ETS_ALL)
    test_base = load_rows('emb_test.npz')[0].groupby(level=0).mean()
    tta_path = os.path.join(CACHE, 'emb_test_f14_tta96.npz')
    tests = {'test24': test_base}
    if os.path.exists(tta_path):
        tests['test96tta'] = load_rows('emb_test_f14_tta96.npz')[0].groupby(level=0).mean()
    print('ETS f14 photos per sand sample:', ets.index.value_counts().describe()[['mean', 'max']].round(2).to_dict())
    rows = []
    for (tname, temb), mode, maxp, n, a in itertools.product(tests.items(), ['mean', 'rows'], [1, None], [32, 64], [1.0, 10.0, 100.0]):
        if mode == 'rows' and maxp == 1:
            continue
        r, _ = evaluate(ets, temb, mode, n, a, Y, max_photos=maxp)
        rows.append(dict(test=tname, mode=mode, photos='1' if maxp == 1 else 'all', pca=n, alpha=a, **r))
    R = pd.DataFrame(rows)
    R['blind_mean'] = (R.bs63 + R.audorf_anch) / 2
    pd.set_option('display.width', 220)
    print(R.sort_values('blind_mean').round(2).to_string(index=False))
    R.to_csv(os.path.join(HERE, 'grid_results.csv'), index=False)


if __name__ == '__main__':
    main()
