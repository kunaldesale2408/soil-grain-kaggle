"""
EXP041 - v36 = v34 with the ETS-hand vote retrained on every unmixed (_01) ETS photo (EXP040),
i.e. 1-3 photos of the same type per sample instead of one. Everything else is v34 (EXP038):
per-sieve MEDIAN of v30, ETS-hand, ETS-DINO (EXP037 config) on sieves 0.063..6.3 mm for the six
private iPhone-16 sands; Lidl = PLS gravel row; public rows = decoded labels.

Why: EXP040 ETS-hand all_01 vs first-photo-only: ETS CV 43.18 vs 43.49, blind BS6-3 6.57 vs 7.71,
private predictions move <= 1.1 points per sieve. Mixed photos (_02..) are a different photo type and
are NOT used (EXP039/EXP040).

    python -I experiments/EXP041_v36_hand01/build.py
"""
import os, importlib.util
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'submissions', 'FINAL_submission_v36_exp041_hand01.csv')


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'experiments', *parts))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    b = load('b38', 'EXP038_v34_median3', 'build.py')
    a40 = load('a40', 'EXP040_ets_tray_replicates', 'analyse.py')
    from src.metric import competition_metric as M     # path set by the EXP038/EXP040 modules
    Y = a40.Mo.ets_targets()
    S = a40.photo_sets()
    T0 = pd.read_csv(os.path.join(a40.E35, 'cache', 'features_test.csv'))
    fine = [c for c in S['base'].columns if c.startswith(('fs_', 'acf_', 'log_density')) and c != 'fs_amp']
    cols = fine + [c for c in S['base'].columns if c.startswith(('cs_', 'thin_'))]
    T = T0[T0.ppm > 19].groupby('sample_id')[cols].mean()
    Bh, info = a40.fit_anchored(S['all_01'], Y, T, cols)
    print('ETS-hand all_01:', {k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()})

    base = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v30_exp034_kmedian.csv')).set_index('sample_id')
    v34 = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v34_exp038_median3.csv')).set_index('sample_id')
    A = base.loc[b.SANDS, b.MID].astype(float)
    C, cfg = b.dino_anchored()
    ests = [A, Bh.loc[b.SANDS, b.MID], C.loc[b.SANDS, b.MID]]
    med = pd.concat(ests).groupby(level=0).median().loc[b.SANDS]
    v36 = v34.copy()
    for s in b.SANDS:
        r = v34.loc[s, b.COLS].values.astype(float).copy(); r[3:8] = med.loc[s].values
        v36.loc[s, b.COLS] = b.monotone(r).round(4)
    v = v36[b.COLS].values.astype(float)
    assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
    assert list(v36.index) == list(v34.index)
    others = [s for s in v36.index if s not in b.SANDS]
    assert np.allclose(v36.loc[others, b.COLS].values.astype(float), v34.loc[others, b.COLS].values.astype(float))
    if os.path.exists(OUT):
        raise SystemExit(f'{OUT} exists - not overwriting')
    v36.reset_index().to_csv(OUT, index=False)

    pd.set_option('display.width', 250)
    show = pd.concat({'v30': A, 'ETS-hand _01': Bh.loc[b.SANDS, b.MID], 'ETS-DINO': C.loc[b.SANDS, b.MID],
                      'v34': v34.loc[b.SANDS, b.MID].astype(float), 'v36': v36.loc[b.SANDS, b.MID].astype(float)}, axis=1)
    show.index = show.index.str.replace('HPC_', '')
    print(show.round(1).to_string())
    d = {s.replace('HPC_', ''): round(M(v34.loc[[s], b.COLS].values.astype(float), v36.loc[[s], b.COLS].values.astype(float)), 3)
         for s in b.SANDS}
    print('EMD(v34, v36) per private sand:', d, '| mean over 7 private rows:', round(sum(d.values()) / 7, 3))
    print('->', OUT)


if __name__ == '__main__':
    main()
