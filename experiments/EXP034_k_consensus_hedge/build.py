"""
EXP034 - calibrated grain-scale consensus + hedge pair for final selection.

Three grain-scale measures relative to the decoded anchor Airbus BS6-3 (EXP030): pattern-spectrum
shift, ACF lag@0.3 ratio, highlight-count density. Two corrections, both measured on the anchor itself:
  1. Compression: digital zoom by known factors (zoom_calib.py) shows each measure under-reports scale
     (true 2.0 -> spectrum 1.58, acf 1.63, count 1.29). Each reading is inverted through its own
     response curve (log-symmetric below 1).
  2. Session blur: the KKF session is slightly softer; blurring the anchor to the same sharpness
     inflates ACF by ~5 % (blur_test.py), so KKF ACF readings are divided by 1.05.
v30 (primary): k = median of the three calibrated measures.
v31 (hedge)  : k = calibrated ACF only (most sensitive measure; says the whole KKF session is coarser).
Kaggle scores the better of the two final picks; the pair covers the largest correlated uncertainty.
Airbus siblings (same site/session as the anchor) are shrunk halfway to k = 1 in log space.
Public rows and the Lidl row are identical to v29.
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP031_anchor_transfer'))
from build import shifted, ANCHOR, COLS  # noqa: E402

RAW = {  # sample: (spectrum, acf, count)  - EXP030 measure.py / acf.py / count.py
    'HPC_Airbus BS10-4bis7':    (0.998, 0.184 / 0.179, 0.984),
    'HPC_Airbus BS12-5bis8':    (0.901, 0.186 / 0.179, 0.944),
    'HPC_Kleinkummerfeld 18-3': (0.925, 0.213 / 0.179, 0.984),
    'HPC_Kleinkummerfeld 9-4':  (0.969, 0.225 / 0.179, 0.992),
    'HPC_Kleinkummerfeld 2-2':  (0.998, 0.211 / 0.179, 1.004),
    'HPC_Kleinkummerfeld 2-3':  (1.253, 0.237 / 0.179, 1.064),
}
TRUE = np.array([1.0, 1.25, 1.5, 2.0])                       # zoom_calib.py response curves
RESP = {'spectrum': np.array([1.0, 1.064, 1.236, 1.579]),
        'acf':      np.array([1.0, 1.182, 1.377, 1.633]),
        'count':    np.array([1.0, 1.058, 1.139, 1.288])}
KKF_ACF_BLUR = 1.05                                          # blur_test.py


def invert(m, name):
    r = RESP[name]
    f = lambda x: float(np.exp(np.interp(np.log(x), np.log(r), np.log(TRUE), right=None)))
    return f(m) if m >= 1 else 1 / f(1 / m)


def calibrated(s):
    sp, ac, co = RAW[s]
    if 'Kleinkummerfeld' in s:
        ac /= KKF_ACF_BLUR
    return invert(sp, 'spectrum'), invert(ac, 'acf'), invert(co, 'count')


def make(rule, name):
    sub = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v29_exp032.csv')).set_index('sample_id')
    ks = {}
    for s in RAW:
        c = calibrated(s)
        k = float(np.median(c)) if rule == 'median' else c[1]
        if 'Airbus' in s:          # same site + same 8-min session as the anchor: prior k = 1, and the
            k = float(np.sqrt(k))  # inversion amplifies noise ~4x near k=1 -> shrink halfway (log space)
        sub.loc[s, COLS] = shifted(ANCHOR, k).round(4)
        ks[s.replace('HPC_', '')] = (tuple(round(x, 2) for x in c), round(k, 3))
    v = sub[COLS].values
    assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
    out = os.path.join(ROOT, 'submissions', name)
    sub.reset_index().to_csv(out, index=False)
    return sub, ks


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    for rule, name in [('median', 'FINAL_submission_v30_exp034_kmedian.csv'), ('acf', 'FINAL_submission_v31_exp034_hedge_acf.csv')]:
        sub, ks = make(rule, name)
        print(f'== {name}')
        for s, (c, k) in ks.items():
            print(f'   {s:22s} calibrated (spec, acf, count) = {c}  ->  k = {k}')
        print(sub.loc[list(RAW), COLS[3:8]].round(1).to_string())
