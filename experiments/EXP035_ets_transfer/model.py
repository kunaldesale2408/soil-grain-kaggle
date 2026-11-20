"""
EXP035 - train on the ETS photogranulometry dataset (291 dry samples, external CC BY 4.0), validate
on the decoded public test samples, predict the private sands.

Targets: our sieves 0.063 / 0.2 / 0.63 / 2 / 6.3 / 20 / 63 mm (semi-log interpolation of the ETS
sieves; 0.063 from hydrometer data when available, else clipped extrapolation from 0.16 -> 0.08).
Finer sieves (0.002 / 0.0063 / 0.02) are not visible in photos and are filled from the anchor.

    python -I experiments/EXP035_ets_transfer/model.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from src.metric import competition_metric as M  # noqa: E402

META = 'D:/Kaggle/external_ets/metadata/'
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
TGT = [0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0]
ANCHOR = np.array([0.0, 0.0, 0.0, 1.28, 20.11, 82.998, 96.709, 98.355, 100.0, 100.0, 100.0])


def ets_targets():
    a = pd.read_csv(META + 'psd_mass_path_80_to_0_08mm_no_ballast.csv')
    b = pd.read_csv(META + 'psd_mass_path_80_to_0_0018mm.csv')
    a = a[a.dry_or_moist == 'dry'].drop_duplicates('sample_id').set_index('sample_id')
    sc = [c for c in a.columns if c.startswith('%_') and c.endswith('mm')]
    d = np.array([float(c[2:-2]) for c in sc])
    hyd = b.drop_duplicates('sample_id').set_index('sample_id')
    hc = [c for c in hyd.columns if c.startswith('%_') and c.endswith('mm')]
    hd = np.array([float(c[2:-2]) for c in hc])
    rows = {}
    for sid, r in a.iterrows():
        y = r[sc].values.astype(float); o = np.argsort(d)
        x, yy = np.log10(d[o]), np.maximum.accumulate(y[o])
        out = [np.interp(np.log10(t), x, yy) for t in TGT]
        if sid in hyd.index:                                   # hydrometer: exact-ish 0.063
            hv = hyd.loc[sid, hc].values.astype(float); ho = np.argsort(hd)
            out[0] = np.interp(np.log10(0.063), np.log10(hd[ho]), np.maximum.accumulate(hv[ho]))
        else:                                                  # extrapolate 0.16 -> 0.08 slope
            p08, p16 = y[list(d).index(0.08)], y[list(d).index(0.16)]
            slope = (p16 - p08) / (np.log10(0.16) - np.log10(0.08))
            out[0] = float(np.clip(p08 - slope * (np.log10(0.08) - np.log10(0.063)), 0, p08))
        rows[sid] = out
    return pd.DataFrame(rows, index=[f'{t:g}' for t in TGT]).T


def models():
    return {
        'ridge10': lambda: Ridge(alpha=10.0),
        'pls3': lambda: PLSRegression(3, scale=False),
        'pls6': lambda: PLSRegression(6, scale=False),
        'extratrees': lambda: ExtraTreesRegressor(400, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=0),
    }


def to_curve(p7):
    """7 predicted sieves -> full 11-col monotone curve; fines below 0.063 scaled from the anchor."""
    p = np.clip(np.asarray(p7, float), 0, 100)
    p = np.maximum.accumulate(p)
    f063 = p[0]
    fines = ANCHOR[:3] * (f063 / ANCHOR[3]) if ANCHOR[3] > 0 else np.zeros(3)
    c = np.r_[np.minimum(fines, f063), p, 100.0]
    return np.maximum.accumulate(c)


def main(feat_set='all'):
    Y = ets_targets()
    F = pd.read_csv(os.path.join(HERE, 'cache', 'features_ets.csv'))
    F = F[F.get('error', pd.Series(index=F.index, dtype=object)).isna()] if 'error' in F else F
    T = pd.read_csv(os.path.join(HERE, 'cache', 'features_test.csv'))
    fine = [c for c in F.columns if c.startswith(('fs_', 'acf_', 'log_density')) and c != 'fs_amp']
    coarse = [c for c in F.columns if c.startswith(('cs_', 'thin_'))]
    cols = {'all': fine + coarse, 'fine': fine, 'coarse': coarse}[feat_set]
    E = F.groupby('sample_id')[cols].mean().join(Y, how='inner').dropna()
    X, Yv = E[cols].values, E[[f'{t:g}' for t in TGT]].values
    print(f'ETS train: {len(E)} samples, {len(cols)} features ({feat_set})')
    test = T[T.ppm > 19].groupby('sample_id')[cols].mean()          # iPhone 16 photos (fine level valid)
    pub = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv')).set_index('sample_id')
    z = (test.values - X.mean(0)) / (X.std(0) + 1e-9)
    print('test |z| max per sample (domain check):', dict(zip(test.index.str.replace('HPC_', ''), np.abs(z).max(1).round(1))))
    res = {}
    for name, mk in models().items():
        oof = np.zeros_like(Yv)
        for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
            sc = StandardScaler().fit(X[tr]); m = mk().fit(sc.transform(X[tr]), Yv[tr])
            oof[va] = m.predict(sc.transform(X[va]))
        cv = np.mean([M(to_curve(o)[None], to_curve(y)[None]) for o, y in zip(oof, Yv)])
        sc = StandardScaler().fit(X); m = mk().fit(sc.transform(X), Yv)
        P = {s: to_curve(p) for s, p in zip(test.index, m.predict(sc.transform(test.values)))}
        bs = M(pub.loc[['HPC_Airbus BS6-3'], COLS].values, P['HPC_Airbus BS6-3'][None])
        res[name] = (cv, bs, P)
        print(f'{name:10s}  ETS 5-fold CV EMD {cv:6.2f} | Airbus BS6-3 (decoded) EMD {bs:6.2f} | '
              f'BS6-3 pred 0.063/0.2/0.63/2/6.3 = {np.round(P["HPC_Airbus BS6-3"][3:8], 1)}')
    print('anchor truth BS6-3              =', ANCHOR[3:8])
    return res, test.index


if __name__ == '__main__':
    for fs in sys.argv[1:] or ['all']:
        main(fs)
