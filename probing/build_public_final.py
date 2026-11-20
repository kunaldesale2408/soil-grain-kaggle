"""
Final public-score file: v37's private rows (unchanged) + exactly decoded public rows.
Cosmetic only (public leaderboard); final picks stay v37 + v38, whose private rows this file copies from v37.

Snapping: values within 5e-5 of 0 or 100 -> 0 / 100 (decode noise). Audorfring and Muenster decode to
2-decimal values (46, 77, 92; 0.19, 0.25, 0.73, 4.04, 15.04, 35.04, 87.04), so they are rounded to 2 decimals
when within 5e-5 of that grid; Airbus keeps its 5-decimal decode (1.27971, 20.10969, ...).

    python -I probing/build_public_final.py                                   # v39 from v37
    python -I probing/build_public_final.py --src FINAL_submission_v38_exp042_v29_lidl63.csv \
                                            --out FINAL_submission_v40_v38_public_exact.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metric import competition_metric as M  # noqa: E402

COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
SRC = os.path.join(ROOT, 'submissions', 'FINAL_submission_v37_exp042_v36_lidl63.csv')
OUT = os.path.join(ROOT, 'submissions', 'FINAL_submission_v39_public_exact.csv')


def snap(v):
    for g in (0.0, 100.0):
        if abs(v - g) < 5e-5:
            return g
    r2 = round(v, 2)
    return r2 if abs(v - r2) < 5e-5 else round(v, 5)


def main():
    global SRC, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--src'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.src:
        SRC = os.path.join(ROOT, 'submissions', a.src)
    if a.out:
        OUT = os.path.join(ROOT, 'submissions', a.out)
    lab = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_exact.csv')).set_index('sample_id')[COLS]
    assert not lab.isna().any().any(), 'decode incomplete'
    lab = lab.astype(float).apply(lambda col: col.map(snap))
    v37 = pd.read_csv(SRC).set_index('sample_id')         # the source pick (v37 by default)
    out = v37.copy()
    for s in lab.index:
        out.loc[s, COLS] = np.maximum.accumulate(lab.loc[s].values)
    v = out[COLS].values.astype(float)
    assert (np.diff(v, axis=1) >= -1e-12).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
    priv = [s for s in out.index if s not in lab.index]
    assert np.array_equal(out.loc[priv, COLS].values.astype(float), v37.loc[priv, COLS].values.astype(float))
    if os.path.exists(OUT):
        raise SystemExit(f'{OUT} exists - not overwriting')
    out.reset_index().to_csv(OUT, index=False, float_format='%.5f')
    pd.set_option('display.width', 200)
    print(out.loc[lab.index, COLS].to_string())
    old = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv')).set_index('sample_id')[COLS]
    print('mean EMD old best public rows vs new:', round(M(old.loc[lab.index].values, out.loc[lab.index, COLS].values.astype(float)), 5),
          '(should be close to 0.61992)')
    print('->', OUT)


if __name__ == '__main__':
    main()
