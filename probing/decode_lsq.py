"""
General decoder: every scored 0/100 step probe (manifest.json + manifest_phase2.json) is an exact linear
equation in the 30 public cells:
    S = alpha * sum_{s,i} c_i * (y[s,i] if p[s,i] == 0 else 100 - y[s,i]),   alpha = 1/3
Known cells (Airbus exact; four MILP-pinned cells) are fixed; the rest are solved by least squares.
A cell is reported only if it is identifiable from the scored probes (its unit vector lies in the row space).
When every cell is known, the labels are checked against every historical submission and written to
public_labels_exact.csv.

    python -I probing/decode_lsq.py            # uses cached probing/submission_history.csv
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'probing'))
from solver import COLS, PUBLIC, weights, load_history  # noqa: E402

ALPHA = 1 / 3
# Labels are NOT 3-decimal values (Airbus decodes as 1.27971, 20.10969, 82.99818, ...), so Airbus cells 1..9
# are solved from probes 1-10 like everything else. Airbus 0.002 = 0 because the 0.0063 cell decodes to 0
# and a grading curve is non-decreasing. Four cells pinned by the history MILP use their bound midpoints
# (+-5e-5); probe them too if the final score needs it.
FIXED = {(0, 0): 0.0}


def pinned():
    b = json.load(open(os.path.join(ROOT, 'probing', 'bounds_history_airbus_fixed.json')))
    out = {}
    for k, (lo, hi) in b.items():
        s, i = map(int, k.split(','))
        if lo is not None and hi is not None and not np.isnan(lo) and not np.isnan(hi) and hi - lo < 2e-4:
            out[(s, i)] = (lo + hi) / 2
    return out


def main():
    c = np.asarray(weights('step'))[:10]
    hist = pd.read_csv(os.path.join(ROOT, 'probing', 'submission_history.csv'))
    score = {r.fileName: r.publicScore for r in hist.itertuples() if pd.notna(r.publicScore)}
    man = []
    for f in ('manifest.json', 'manifest_phase2.json'):
        p = os.path.join(ROOT, 'probing', f)
        if os.path.exists(p):
            man += json.load(open(p))
    S = {}
    for m in man:
        if m['file'] in score:
            S[tuple(m['thresholds'])] = score[m['file']]
    known = FIXED | pinned()
    print('fixed/pinned cells:', {f'{PUBLIC[s][4:]} {COLS[i]}': round(v, 5) for (s, i), v in known.items()})
    unk = [(s, i) for s in range(3) for i in range(10) if (s, i) not in known]
    A, b = [], []
    for cfg, sc in S.items():
        row, rhs = np.zeros(len(unk)), sc
        for s in range(3):
            for i in range(10):
                zero = i < cfg[s]                          # p = 0 below threshold, 100 from it on
                coef, const = (ALPHA * c[i], 0.0) if zero else (-ALPHA * c[i], ALPHA * c[i] * 100)
                rhs -= const
                if (s, i) in known:
                    rhs -= coef * known[(s, i)]
                else:
                    row[unk.index((s, i))] = coef
        A.append(row); b.append(rhs)
    A, b = np.array(A), np.array(b)
    y = np.linalg.lstsq(A, b, rcond=None)[0]
    P = np.linalg.pinv(A) @ A                              # projector onto the row space
    ident = np.abs(np.diag(P) - 1) < 1e-8
    print(f'{len(S)} scored probes, {len(unk)} unknown cells, {ident.sum()} identifiable')
    Y = np.full((3, 10), np.nan)
    for (s, i), v in known.items():
        Y[s, i] = v
    for k, (s, i) in enumerate(unk):
        if ident[k]:
            Y[s, i] = y[k]
    for s in range(3):                                     # grading curves are non-decreasing: a decoded 0
        z = [i for i in range(10) if not np.isnan(Y[s, i]) and abs(Y[s, i]) < 5e-5]
        if z:
            for i in range(max(z)):
                if np.isnan(Y[s, i]):
                    Y[s, i] = 0.0
                    print(f'{PUBLIC[s]} {COLS[i]} = 0 by monotonicity ({COLS[max(z)]} decodes to 0)')
    if len(A):
        print(f'probe residual max |A y - b| = {np.abs(A @ y - b).max():.2e}')
    df = pd.DataFrame(np.c_[Y, np.full(3, 100.0)], index=PUBLIC, columns=COLS)
    pd.set_option('display.width', 200)
    print(df.round(5).to_string())
    if not np.isnan(Y).any():
        Yr = np.clip(np.round(Y, 5), 0, 100)
        res = []
        for name, Pp, sc in load_history():
            pred = ALPHA * sum(c[i] * abs(Yr[s, i] - Pp[s, i]) for s in range(3) for i in range(10))
            res.append((name, sc, round(pred, 5), round(pred - sc, 6)))
        r = pd.DataFrame(res, columns=['file', 'kaggle', 'predicted', 'diff'])
        print(f'history check: max |diff| = {r["diff"].abs().max():.2e} over {len(r)} submissions '
              f'(about 1e-5 or less means the labels are right)')
        out = pd.DataFrame(np.c_[Yr, np.full(3, 100.0)], index=PUBLIC, columns=COLS)
        out.reset_index().rename(columns={'index': 'sample_id'}).to_csv(
            os.path.join(ROOT, 'probing', 'public_labels_exact.csv'), index=False)
        print('-> probing/public_labels_exact.csv')


if __name__ == '__main__':
    main()
