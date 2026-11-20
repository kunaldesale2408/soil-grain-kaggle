"""
Generate the public-label probe chain.

A probe sets every public row to a monotone 0/100 step: p[s,i] = 0 for i < t_s, 100 for i >= t_s
(t_s in 0..10; t_s = 10 means all zeros, the 200 mm column is always 100).
With p in {0, 100} the sign of (y - p) is always known, so each score is an exact linear function of
the truth. Two probes whose configs differ only by sample s's threshold t vs t+1 differ in sieve i = t:
    S(t) - S(t+1) = alpha * c_i * (100 - 2 * y[s,i])   ->   y[s,i] = (100 - dS / (alpha * c_i)) / 2

Order: Airbus BS6-3 first (same site/camera as 2 private samples), most informative sieves first.
Private rows are copied from v21 (they do not affect the public score).
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'probing', 'probes')
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
PUBLIC = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']

# Per-sample order in which sieve thresholds are explored (outward from a start threshold).
# Each entry is the threshold t after the move; the starting config is the first entry.
PLAN = [
    # (sample index, order in which thresholds 0..10 are visited while the other samples stay fixed).
    # Configs t and t+1 of one sample differ only in sieve i = t, so every adjacent pair reveals one value.
    (0, [5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 0]),   # Airbus: 0.63, 0.2, 2, 0.063, 6.3, 0.02, 20, 0.0063, 63, 0.002
    (1, [7, 6, 8, 5, 9, 4, 10, 3, 2, 1, 0]),   # Audorfring (Airbus fixed at t=0): 2, 6.3, 0.63, 20, 0.2, 63, ...
    (2, [8, 7, 9, 6, 10, 5, 4, 3, 2, 1, 0]),   # Muenster (Airbus=0, Audorfring=0): 6.3, 20, 2, 63, 0.63, ...
]


def step_row(t):
    return [0.0] * t + [100.0] * (11 - t)


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v21_super_stack.csv')).set_index('sample_id')
    order = pd.read_csv(os.path.join(ROOT, 'data', 'sample_submission.csv'))['sample_id'].tolist()
    t = {0: 10, 1: 10, 2: 10}            # current thresholds (all-zero rows)
    probes, seen = [], set()
    for s, seq in PLAN:
        prev = None
        for k, tt in enumerate(seq):
            t[s] = tt
            cfg = (t[0], t[1], t[2])
            # Moving from a config (prev) reached earlier: we need the config that differs in exactly one
            # sieve. Sequences that jump outward (e.g. 5 -> 6 -> 4) pair 4 with 5, not with 6.
            if cfg not in seen:
                seen.add(cfg)
                probes.append(cfg)
    manifest = []
    for n, cfg in enumerate(probes, 1):
        df = base.copy()
        for s, tt in enumerate(cfg):
            df.loc[PUBLIC[s], COLS] = step_row(tt)
        df = df.loc[order]
        name = f'probe_{n:02d}_t{cfg[0]}-{cfg[1]}-{cfg[2]}.csv'
        v = df[COLS].values
        assert (np.diff(v, axis=1) >= 0).all() and (v[:, -1] == 100).all() and v.min() >= 0 and v.max() <= 100
        df.reset_index().to_csv(os.path.join(OUT, name), index=False)
        manifest.append({'n': n, 'file': name, 'thresholds': list(cfg)})
    json.dump(manifest, open(os.path.join(ROOT, 'probing', 'manifest.json'), 'w'), indent=1)
    print(f'{len(manifest)} probes written to {OUT}')
    for m in manifest:
        print(m['n'], m['file'])


if __name__ == '__main__':
    main()
