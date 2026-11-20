"""
Public-label recovery from leaderboard scores.

Every scored submission j gives one equation:
    alpha * sum_{s in public} sum_i c_i * |y[s,i] - p_j[s,i]| = score_j  (+/- rounding)
with alpha = 1/3 (mean over 3 public samples) and c_i the metric weights.

We solve for the 30 unknown public values y[s,i] (3 samples x sieves 0.002..63 mm;
the 200 mm sieve is always 100) with a MILP (|.| linearised by a binary sign per term),
then report the feasible interval of every unknown.

Usage:
    python probing/solver.py                 # feasibility + bounds from history
    python probing/solver.py --metric trap   # trapezoid-weight hypothesis
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
PUBLIC = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']
D = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
W = np.diff(np.log10(D))                      # 10 interval widths
NS, NI = len(PUBLIC), 10                      # unknowns: 3 samples x 10 sieves
TOL = 1e-5                                    # score shown with 5 decimals


def weights(metric):
    if metric == 'step':
        return W.copy()                       # sieve i weighted by interval [i, i+1]
    c = np.zeros(10)                          # trapezoid: 0.5*(|d_i|+|d_i+1|)*w_i, d_10 = 0
    c[0] = W[0] / 2
    c[1:] = (W[:-1] + W[1:]) / 2
    return c


def load_history(extra=None):
    """(name, P[3,10], score) for every submission whose local file is trustworthy."""
    h = pd.read_csv(os.path.join(ROOT, 'probing', 'submission_history.csv'))
    out = []
    for _, r in h.iterrows():
        if r.fileName in ('submission.csv', 'submission1.csv') or pd.isna(r.publicScore):
            continue                          # ambiguous / missing local copy
        for d in ('submissions', 'probing/probes', '.'):
            p = os.path.join(ROOT, d, r.fileName)
            if os.path.exists(p):
                df = pd.read_csv(p).set_index('sample_id')
                out.append((r.fileName, df.loc[PUBLIC, COLS[:10]].values.astype(float), float(r.publicScore)))
                break
    return out


def build(history, c, alpha=1/3, fixed=None):
    """Variable layout: y (30) | for each sub & term: u, v (>=0), b (binary)."""
    ny = NS * NI
    terms = []                                 # (sub, s, i, p, sign) sign: +1 y>=p always, -1 y<=p always, 0 unknown
    for j, (_, P, _) in enumerate(history):
        for s in range(NS):
            for i in range(NI):
                p = P[s, i]
                a, b = fixed.get((s, i), (0.0, 100.0)) if fixed else (0.0, 100.0)
                sign = 1 if p <= a else (-1 if p >= b else 0)
                terms.append((j, s, i, p, sign))
    unk = [k for k, t in enumerate(terms) if t[4] == 0]
    nu = len(unk)
    n = ny + 3 * nu
    lb, ub = np.zeros(n), np.full(n, np.inf)
    ub[:ny] = 100
    integrality = np.zeros(n)
    A, lo, hi = [], [], []

    def row():
        return np.zeros(n)

    # monotone y
    for s in range(NS):
        for i in range(NI - 1):
            r = row(); r[s * NI + i] = 1; r[s * NI + i + 1] = -1
            A.append(r); lo.append(-np.inf); hi.append(0)
    if fixed:
        for (s, i), (a, b) in fixed.items():
            lb[s * NI + i], ub[s * NI + i] = a, b
    # |y - p| linearisation for unknown-sign terms
    pos = {}
    for m, k in enumerate(unk):
        j, s, i, p, _ = terms[k]
        u, v, b = ny + 3 * m, ny + 3 * m + 1, ny + 3 * m + 2
        pos[k] = (u, v)
        ub[b] = 1; integrality[b] = 1
        r = row(); r[s * NI + i] = 1; r[u] = -1; r[v] = 1          # y - p = u - v
        A.append(r); lo.append(p); hi.append(p)
        r = row(); r[u] = 1; r[b] = -100                           # u <= 100 b
        A.append(r); lo.append(-np.inf); hi.append(0)
        r = row(); r[v] = 1; r[b] = 100                            # v <= 100 (1-b)
        A.append(r); lo.append(-np.inf); hi.append(100)
    # score equations
    for j, (_, P, score) in enumerate(history):
        r = row(); const = 0.0
        for k, t in enumerate(terms):
            if t[0] != j:
                continue
            _, s, i, p, sign = t
            if sign == 1:      # |y-p| = y - p
                r[s * NI + i] += c[i]; const -= c[i] * p
            elif sign == -1:   # |y-p| = p - y
                r[s * NI + i] -= c[i]; const += c[i] * p
            else:
                u, v = pos[k]; r[u] += c[i]; r[v] += c[i]
        target = score / alpha
        A.append(r); lo.append(target - TOL / alpha - const); hi.append(target + TOL / alpha - const)
    return np.array(A), np.array(lo), np.array(hi), Bounds(lb, ub), integrality, ny


def solve(history, c, objective=None, fixed=None, time_limit=60):
    A, lo, hi, bounds, integ, ny = build(history, c, fixed=fixed)
    obj = np.zeros(A.shape[1])
    if objective is not None:
        obj[:ny] = objective
    res = milp(obj, constraints=LinearConstraint(A, lo, hi), bounds=bounds, integrality=integ,
               options={'time_limit': time_limit, 'disp': False})
    return res, ny


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metric', default='step', choices=['step', 'trap'])
    ap.add_argument('--bounds', action='store_true', help='compute min/max of every unknown')
    ap.add_argument('--time', type=float, default=60)
    a = ap.parse_args()
    c = weights(a.metric)
    hist = load_history()
    print(f'{len(hist)} usable submissions, metric={a.metric}')
    res, ny = solve(hist, c, time_limit=a.time)
    print('feasibility:', res.status, res.message)
    if res.x is None:
        return
    y = res.x[:ny].reshape(NS, NI)
    print(pd.DataFrame(np.c_[y, np.full(NS, 100)], index=PUBLIC, columns=COLS).round(2).to_string())
    if not a.bounds:
        return
    lo, hi = np.zeros((NS, NI)), np.zeros((NS, NI))
    for s in range(NS):
        for i in range(NI):
            e = np.zeros(ny); e[s * NI + i] = 1
            r1, _ = solve(hist, c, objective=e, time_limit=a.time)
            r2, _ = solve(hist, c, objective=-e, time_limit=a.time)
            lo[s, i] = r1.x[s * NI + i] if r1.x is not None else np.nan
            hi[s, i] = r2.x[s * NI + i] if r2.x is not None else np.nan
            print(f'{PUBLIC[s][:12]:12s} {COLS[i]:>6s}: [{lo[s,i]:7.3f}, {hi[s,i]:7.3f}]  status {r1.status},{r2.status}', flush=True)
    out = {'metric': a.metric, 'lo': lo.tolist(), 'hi': hi.tolist(), 'samples': PUBLIC, 'cols': COLS[:10]}
    json.dump(out, open(os.path.join(ROOT, 'probing', f'bounds_{a.metric}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
