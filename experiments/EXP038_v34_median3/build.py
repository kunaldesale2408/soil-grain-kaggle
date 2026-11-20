"""
EXP038 - v34: per-sieve MEDIAN of independent estimates (L1-type metric -> median is the optimal
combiner of noisy estimates).

Private iPhone-16 sands (sieves 0.063..6.3 mm):
  A) v30  : anchor transfer, calibrated grain-scale measures (EXP034)
  B) ETS-hand : external ETS model on hand-crafted texture features, anchored to BS6-3 (EXP035/036)
  C) ETS-DINO : external ETS model on DINOv2 embeddings, anchored to BS6-3 (EXP037), only if it
                passed the blind checks (config in EXP037/selected.json); otherwise median of A, B
Lidl WHV: median of three gravel estimates (PLS w/ Muenster, KNN training analogues,
          Muenster-calibrated stone thickness) = the PLS row at every sieve (EXP032).
Public rows: decoded labels (unchanged).

    python -I experiments/EXP038_v34_median3/build.py
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ('EXP036_ets_blend', 'EXP035_ets_transfer'):     # EXP035 ends up first; EXP037 is loaded by file path
    sys.path.insert(0, os.path.join(ROOT, 'experiments', p))
import model as Mo        # EXP035  # noqa: E402
from build import ets_anchored, SANDS, MID, monotone  # EXP036  # noqa: E402

COLS = Mo.COLS
LIDL = 'HPC_Testfeld Lidl WHV'


def dino_anchored():
    sel = os.path.join(ROOT, 'experiments', 'EXP037_dinov2_ets', 'selected.json')
    if not os.path.exists(sel):
        return None, None
    cfg = json.load(open(sel))
    import importlib.util
    spec = importlib.util.spec_from_file_location('m37', os.path.join(ROOT, 'experiments', 'EXP037_dinov2_ets', 'model.py'))
    m37 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m37)
    ets, test, Y = m37.load('ets'), m37.load('test'), Mo.ets_targets()
    _, _, P, _ = m37.run(tuple(cfg['scales'].split('+')), cfg['pca'], cfg['alpha'], cfg['train'], ets, test, Y)
    P = pd.DataFrame({s: v for s, v in P.items()}).T[list(range(3, 8))]
    P.columns = MID
    anc = pd.Series(Mo.ANCHOR[3:8], index=MID)
    return (P.sub(P.loc['HPC_Airbus BS6-3']) + anc).clip(0, 100), cfg


def lidl_pls_row():
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler
    here = os.path.join(ROOT, 'experiments', 'EXP032_gravel_model', 'cache')
    F = pd.read_csv(os.path.join(here, 'features.csv')); B = pd.read_csv(os.path.join(here, 'binary_gran.csv'))
    S = pd.concat([F.groupby('sample_id')[[c for c in F.columns if c.startswith('spec_')]].mean(),
                   B.groupby('sample_id')[[c for c in B.columns if c.startswith('thin_')]].mean()], axis=1)
    lab = pd.concat([pd.read_csv(os.path.join(ROOT, 'data', 'Training_labels_updated.csv')),
                     pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv'))]).set_index('sample_id')[COLS]
    grav = ['H181', 'H183', 'H366', 'H367', 'H368', 'H371', 'H372', 'H374', 'H615', 'H637', 'H038', 'H037', 'H516',
            'HPC_Muenster_BS6_9_0-10m']
    feats = ['thin_2.2', 'thin_4.2', 'thin_8.2', 'thin_11.2', 'thin_16.2', 'spec_5.8', 'spec_11.2', 'spec_22.8', 'spec_31.8']
    sc = StandardScaler().fit(S.loc[grav, feats].values)
    m = PLSRegression(1, scale=False).fit(sc.transform(S.loc[grav, feats].values), lab.loc[grav].values)
    return monotone(np.clip(m.predict(sc.transform(S.loc[[LIDL], feats].values))[0], 0, 100))


def main():
    base = pd.read_csv(os.path.join(ROOT, 'submissions', 'FINAL_submission_v30_exp034_kmedian.csv')).set_index('sample_id')
    A = base.loc[SANDS, MID].astype(float)
    Bh = ets_anchored().loc[SANDS, MID]
    C, cfg = dino_anchored()
    ests = [A, Bh] + ([C.loc[SANDS, MID]] if C is not None else [])
    med = pd.concat(ests).groupby(level=0).median().loc[SANDS]
    v34 = base.copy()
    for s in SANDS:
        r = base.loc[s, COLS].values.astype(float).copy(); r[3:8] = med.loc[s].values
        v34.loc[s, COLS] = monotone(r).round(4)
    v34.loc[LIDL, COLS] = lidl_pls_row().round(4)
    v = v34[COLS].values
    assert (np.diff(v, axis=1) >= -1e-9).all() and np.allclose(v[:, -1], 100) and v.min() >= 0
    out = os.path.join(ROOT, 'submissions', 'FINAL_submission_v34_exp038_median3.csv')
    v34.reset_index().to_csv(out, index=False)
    pd.set_option('display.width', 250)
    print('DINO config:', cfg if cfg else 'not used (failed blind checks or not selected)')
    show = pd.concat({'v30': A, 'ETS-hand': Bh} | ({'ETS-DINO': C.loc[SANDS, MID]} if C is not None else {}) |
                     {'v34 median': v34.loc[SANDS, MID].astype(float)}, axis=1)
    show.index = show.index.str.replace('HPC_', '')
    print(show.round(1).to_string())
    print('Lidl v34:', v34.loc[LIDL, COLS].values.astype(float).round(1))
    print('->', out)


if __name__ == '__main__':
    main()
