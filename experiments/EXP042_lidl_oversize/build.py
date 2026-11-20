"""
EXP042 - Lidl WHV 63 mm consistency fix for both final picks (v36, v29).

The gravel model (EXP032, trained on natural cobbly gravels + Muenster) leaves ~4-5 % of Lidl above 63 mm
(v36: 94.7 % passing 63 mm, v29: 96.0 %). But each pick's own predicted Lidl curve at 0.063..20 mm is almost
exactly a Fuller curve P = 100 (d/D)^n of a standard crushed base-course mixture:
  v36 ~ 0/45 (D ~ 45 mm), v29 ~ 0/32 (D ~ 32 mm), n ~ 0.45.
Extrapolating the SAME fitted curve gives 100 % passing at 63 mm whenever D <= 63 mm, consistent with the
EN 13285 oversize rule (essentially 100 % passes 1.4 D) for 0/32 and 0/45 mixtures.
Rule (model-internal, no image input): fit (D, n) on the predicted sieves 0.063..20 mm; if D < 63 mm, set
the 63 mm value to min(100, 100 (63/D)^n) = 100. Every other value is unchanged.
Corroboration only: the four Lidl photos show angular crushed stone with a fine matrix and no stone near
63 mm (EXP032's visual check said "mostly 10-40 mm").

    python -I experiments/EXP042_lidl_oversize/build.py
"""
import os
import numpy as np, pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
LIDL = 'HPC_Testfeld Lidl WHV'
FIT = ['0.063', '0.2', '0.63', '2', '6.3', '20']
JOBS = [('FINAL_submission_v36_exp041_hand01.csv', 'FINAL_submission_v37_exp042_v36_lidl63.csv'),
        ('FINAL_submission_v29_exp032.csv', 'FINAL_submission_v38_exp042_v29_lidl63.csv')]


def fuller_fit(row):
    d = np.array([float(c) for c in FIT]); p = row[FIT].values.astype(float)
    res = least_squares(lambda t: np.log(100 * (d / t[0]) ** t[1]) - np.log(p), x0=[40.0, 0.45],
                        bounds=([5.0, 0.2], [500.0, 1.0]))
    D, n = res.x
    return D, n, 100 * (d / D) ** n


def main():
    for src, dst in JOBS:
        S = pd.read_csv(os.path.join(ROOT, 'submissions', src)).set_index('sample_id')
        r = S.loc[LIDL, COLS].astype(float)
        D, n, fit = fuller_fit(r)
        new63 = float(min(100.0, 100 * (63 / D) ** n))
        print(f'{src}: Fuller fit D = {D:.1f} mm, n = {n:.3f}; max |fit - pred| on 0.063..20 = '
              f'{np.abs(fit - r[FIT].values).max():.1f}; 63 mm {r["63"]:.1f} -> {new63:.1f}')
        out = S.copy()
        if D < 63:
            out.loc[LIDL, '63'] = round(new63, 4)
        v = out[COLS].values.astype(float)
        assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
        diff = (out[COLS].astype(float) - S[COLS].astype(float)).abs()
        assert diff.drop(index=LIDL).values.max() == 0 and diff.loc[LIDL].drop('63').max() == 0
        path = os.path.join(ROOT, 'submissions', dst)
        if os.path.exists(path):
            raise SystemExit(f'{path} exists - not overwriting')
        out.reset_index().to_csv(path, index=False)
        gain = 0.5 * (100 - r['63'])      # EMD weight of the 20-63 interval is log10(63/20) ~ 0.498
        print(f'  -> {dst}; if truth(63) = 100 the Lidl row improves by ~{gain:.2f} EMD '
              f'(private mean +{gain / 7:.2f})')


if __name__ == '__main__':
    main()
