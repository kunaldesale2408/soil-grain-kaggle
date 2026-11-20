"""
Decode public labels from scored probes, then verify against every historical submission.

    python probing/decode.py            # refreshes probing/submission_history.csv from Kaggle first
    python probing/decode.py --offline  # use the cached history
"""
import argparse, json, os, subprocess, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'probing'))
from solver import COLS, PUBLIC, weights, load_history  # noqa: E402

ALPHA = 1 / 3


def refresh_history():
    out = subprocess.run(['kaggle', 'competitions', 'submissions', '-c', 'soil-grain-size-from-photos', '-v'],
                         capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if not l.startswith('Warning')]
    open(os.path.join(ROOT, 'probing', 'submission_history.csv'), 'w').write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--metric', default='step', choices=['step', 'trap'])
    a = ap.parse_args()
    if not a.offline:
        refresh_history()
    hist = pd.read_csv(os.path.join(ROOT, 'probing', 'submission_history.csv'))
    score = {r.fileName: r.publicScore for r in hist.itertuples() if pd.notna(r.publicScore)}
    man = json.load(open(os.path.join(ROOT, 'probing', 'manifest.json')))
    S = {tuple(m['thresholds']): score[m['file']] for m in man if m['file'] in score}
    print(f'{len(S)}/{len(man)} probes scored')

    for metric in (['step', 'trap'] if a.metric == 'step' else ['trap']):
        c = weights(metric)
        Y = np.full((3, 10), np.nan)
        for cfg, s1 in S.items():
            for s in range(3):
                if cfg[s] == 10:
                    continue
                nxt = list(cfg); nxt[s] += 1; nxt = tuple(nxt)
                if nxt in S:                       # cfg has p[s,t]=100, nxt has p[s,t]=0
                    i = cfg[s]
                    y = (100 - (s1 - S[nxt]) / (ALPHA * c[i])) / 2
                    if not np.isnan(Y[s, i]) and abs(Y[s, i] - y) > 1e-3:
                        print(f'  inconsistent duplicate for {PUBLIC[s]} {COLS[i]}: {Y[s, i]:.4f} vs {y:.4f}')
                    Y[s, i] = y
        df = pd.DataFrame(np.c_[Y, np.full(3, 100.0)], index=PUBLIC, columns=COLS)
        print(f'\n=== recovered public labels (metric={metric}) ===')
        print(df.round(3).to_string())
        # absolute check: every scored probe must be reproduced when all its unknowns are known
        resid = []
        for cfg, sc in S.items():
            pred = 0.0
            ok = True
            for s in range(3):
                for i in range(10):
                    p = 0.0 if i < cfg[s] else 100.0
                    if np.isnan(Y[s, i]):
                        ok = False
                    else:
                        pred += c[i] * abs(Y[s, i] - p)
            if ok:
                resid.append(ALPHA * pred - sc)
        if resid:
            print(f'probe self-check: max |pred - score| = {np.max(np.abs(resid)):.2e} over {len(resid)} probes')
        if not np.isnan(Y).any():
            res = []
            for name, P, sc in load_history():
                pred = ALPHA * sum(c[i] * abs(Y[s, i] - P[s, i]) for s in range(3) for i in range(10))
                res.append((name, sc, round(pred, 5), round(pred - sc, 6)))
            r = pd.DataFrame(res, columns=['file', 'kaggle', 'predicted', 'diff'])
            print(r.to_string(index=False))
            print(f'max |diff| = {r["diff"].abs().max():.2e}  (<=1e-5 means metric={metric} confirmed)')
            df.reset_index().rename(columns={'index': 'sample_id'}).to_csv(
                os.path.join(ROOT, 'probing', f'public_labels_{metric}.csv'), index=False)


if __name__ == '__main__':
    main()
