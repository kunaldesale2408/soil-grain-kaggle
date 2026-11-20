"""
EXP039 diagnostic - is the EXP037 DINO result stable across replicate trays?
Trains the selected EXP037 config (f14, PCA 32, ridge 10, sand-like subset) on ONE photo per sample,
taking the k-th available photo (k = 0..3, quartered replicate trays), and reports CV, blind checks
and the BS6-3-anchored private-sand predictions for each k. If the private predictions swing between
trays, the DINO component is noise and should not get a full vote.

    python -I experiments/EXP039_dinov2_more_data/tray_stability.py
"""
import os, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('m39', os.path.join(HERE, 'model.py'))
E = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(E)   # EXP039 model.py; E.Mo = EXP035 model

SANDS = ['HPC_Airbus BS10-4bis7', 'HPC_Airbus BS12-5bis8', 'HPC_Kleinkummerfeld 2-2', 'HPC_Kleinkummerfeld 2-3',
         'HPC_Kleinkummerfeld 9-4', 'HPC_Kleinkummerfeld 18-3']
MID = ['0.063', '0.2', '0.63', '2', '6.3']


def main():
    Y = E.Mo.ets_targets()
    ets, _ = E.load_rows(E.ETS_ALL)
    ets.index = ets.index.astype(int)
    k = ets.groupby(level=0).cumcount().values
    tests = {'test24': E.load_rows('emb_test.npz')[0].groupby(level=0).mean(),
             'test96tta': E.load_rows('emb_test_f14_tta96.npz')[0].groupby(level=0).mean()}
    anc = pd.Series(E.Mo.ANCHOR[3:8], index=MID)
    rows, preds = [], {}
    for tname, temb in tests.items():
        for kk in range(4):
            R = ets[k == kk]
            r, P = E.evaluate(R, temb, 'mean', 32, 10.0, Y)
            D = pd.DataFrame(P).T[list(range(3, 8))]; D.columns = MID
            D = (D.sub(D.loc['HPC_Airbus BS6-3']) + anc).clip(0, 100)
            preds[(tname, kk)] = D.loc[SANDS]
            rows.append(dict(test=tname, tray=kk, **r))
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print(R.round(2).to_string(index=False))
    S = pd.concat(preds, names=['test', 'tray', 'sample'])
    S.index = S.index.set_levels(S.index.levels[2].str.replace('HPC_', ''), level=2)
    print('\nAnchored private-sand predictions (% passing) per tray:')
    print(S.round(1).to_string())
    spread = S.groupby(level=['test', 'sample']).agg(lambda x: x.max() - x.min())
    print('\nmax-min across trays:')
    print(spread.round(1).to_string())
    R.to_csv(os.path.join(HERE, 'tray_stability.csv'), index=False)
    S.to_csv(os.path.join(HERE, 'tray_stability_preds.csv'))


if __name__ == '__main__':
    main()
