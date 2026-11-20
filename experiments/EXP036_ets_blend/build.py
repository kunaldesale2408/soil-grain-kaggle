"""
EXP036 - blend two independent estimates for the six private iPhone-16 sands:
  A) v30: anchor transfer with calibrated grain-scale measures (EXP034)
  B) ETS-anchored: models trained on the external ETS photogranulometry set (290 dry samples,
     CC BY 4.0, doi:10.20383/103.01316), used only for DIFFERENCES vs the decoded anchor:
        pred_s = truth(BS6-3) + model(s) - model(BS6-3)       (mean of ridge10, ridge30, pls6)
     Blind check: ridge10 predicts BS6-3 itself with EMD 7.7.
v32 = 0.5*A + 0.5*B on sieves 0.063..6.3 mm (finer sieves and >= 20 mm kept from v30).
Lidl WHV and public rows unchanged (the ETS gravel model fails on Muenster: EMD 85-124).
Also writes the pure ETS-anchored variant (v33) for the hedge analysis.

    python -I experiments/EXP036_ets_blend/build.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer'))
import model as Mo  # noqa: E402

COLS = Mo.COLS
SANDS = ['HPC_Airbus BS10-4bis7', 'HPC_Airbus BS12-5bis8', 'HPC_Kleinkummerfeld 18-3',
         'HPC_Kleinkummerfeld 2-2', 'HPC_Kleinkummerfeld 2-3', 'HPC_Kleinkummerfeld 9-4']
MID = ['0.063', '0.2', '0.63', '2', '6.3']


def ets_anchored():
    Y = Mo.ets_targets()
    F = pd.read_csv(os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer', 'cache', 'features_ets.csv'))
    T = pd.read_csv(os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer', 'cache', 'features_test.csv'))
    fine = [c for c in F.columns if c.startswith(('fs_', 'acf_', 'log_density')) and c != 'fs_amp']
    cols = fine + [c for c in F.columns if c.startswith(('cs_', 'thin_'))]
    E = F.groupby('sample_id')[cols].mean().join(Y, how='inner').dropna()
    X, Yv = E[cols].values, E[[f'{t:g}' for t in Mo.TGT]].values
    test = T[T.ppm > 19].groupby('sample_id')[cols].mean()
    anc = pd.Series(Mo.ANCHOR[3:10], index=[f'{t:g}' for t in Mo.TGT])
    outs = []
    for mk in (lambda: Ridge(10.0), lambda: Ridge(30.0), lambda: PLSRegression(6, scale=False)):
        sc = StandardScaler().fit(X); m = mk().fit(sc.transform(X), Yv)
        P = pd.DataFrame(m.predict(sc.transform(test.values)), index=test.index, columns=anc.index)
        outs.append((P.sub(P.loc['HPC_Airbus BS6-3']) + anc).clip(0, 100))
    return sum(outs) / len(outs)


def monotone(row):
    v = np.maximum.accumulate(np.clip(row.astype(float), 0, 100)); v[-1] = 100.0
    return v


def main():
    B = ets_anchored()
    base = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v30_exp034_kmedian.csv')).set_index('sample_id')
    v32, v33 = base.copy(), base.copy()
    for s in SANDS:
        a = base.loc[s, MID].values.astype(float); b = B.loc[s, MID].values.astype(float)
        r32, r33 = base.loc[s, COLS].values.astype(float).copy(), base.loc[s, COLS].values.astype(float).copy()
        r32[3:8] = 0.5 * a + 0.5 * b; r33[3:8] = b
        v32.loc[s, COLS] = monotone(r32).round(4); v33.loc[s, COLS] = monotone(r33).round(4)
    for df, name in [(v32, 'FINAL_submission_v32_exp036_blend.csv'), (v33, 'FINAL_submission_v33_exp036_ets_anchored.csv')]:
        v = df[COLS].values
        assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
        df.reset_index().to_csv(os.path.join(ROOT, 'submissions', name), index=False)
    pd.set_option('display.width', 220)
    show = pd.concat({'v30': base.loc[SANDS, MID], 'ETS': B.loc[SANDS, MID], 'v32 blend': v32.loc[SANDS, MID]}, axis=1)
    show.index = show.index.str.replace('HPC_', '')
    print(show.astype(float).round(1).to_string())


if __name__ == '__main__':
    main()
