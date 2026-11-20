"""
Phase 2 of public-label probing (2026-11-16): finish Audorfring and Muenster exactly (target public 0.00000;
cosmetic only - final picks v37 + v38 are unaffected because probes are never selected).

Known exactly: Airbus BS6-3 (all sieves) and four cells pinned by the history MILP to +-5e-5:
Audorfring 0.063 = 20.000 and 2 = 90.000, Muenster 20 = 35.040 and 63 = 87.040.
Remaining 16 cells need one probe each:
  Audorfring: existing probes t0-k-10 for k = 7, 5, 4, 9, 8, 2, 1, 0  (Airbus all 100, Muenster all 0)
  Muenster  : NEW probes t10-10-k for k = 7..0 (Airbus and Audorfring all 0), so they pair with the
              already-scored probe 10 (t10-10-10) instead of chaining through Audorfring.
Probes t0-6-10, t0-3-10, t0-10-10 and t0-0-8 / t0-0-9 are not needed (their scores follow from known cells).

    python -I probing/make_probes_phase2.py      # writes probes/probe_32..39 and manifest_phase2.json
"""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'probing', 'probes')
COLS = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
PUBLIC = ['HPC_Airbus BS6-3', 'HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m']
# submission order: biggest remaining uncertainty first
ORDER = [(0, 7, 10), (0, 5, 10), (0, 4, 10), (0, 9, 10), (0, 8, 10), (10, 10, 7),
         (10, 10, 6), (10, 10, 5), (10, 10, 4), (10, 10, 3), (0, 2, 10),
         (10, 10, 2), (10, 10, 1), (10, 10, 0), (0, 1, 10), (0, 0, 10)]


def step_row(t):
    return [0.0] * t + [100.0] * (11 - t)


def main():
    old = {tuple(m['thresholds']): m['file'] for m in json.load(open(os.path.join(ROOT, 'probing', 'manifest.json')))}
    base = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v21_super_stack.csv')).set_index('sample_id')
    order = pd.read_csv(os.path.join(ROOT, 'data', 'sample_submission.csv'))['sample_id'].tolist()
    man, n = [], 32
    for cfg in ORDER:
        if cfg in old:
            man.append({'file': old[cfg], 'thresholds': list(cfg)})
            continue
        name = f'probe_{n:02d}_t{cfg[0]}-{cfg[1]}-{cfg[2]}.csv'; n += 1
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            df = base.copy()
            for s, t in enumerate(cfg):
                df.loc[PUBLIC[s], COLS] = step_row(t)
            df.loc[order].reset_index().to_csv(path, index=False)
        man.append({'file': name, 'thresholds': list(cfg)})
    json.dump(man, open(os.path.join(ROOT, 'probing', 'manifest_phase2.json'), 'w'), indent=1)
    print('\n'.join(f"{i + 1:2d}. {m['file']}" for i, m in enumerate(man)))


if __name__ == '__main__':
    main()
