"""
EXP039 follow-up - the ETS protocol photographs each dry tray 5 times, MIXING the soil between photos
(Photogranulometry paper, p.5). Image _01 is the unmixed oven-dried surface; _02.. are mixed.
Embedding distances: _01 vs _01 of other trays 10.1, later vs later 10.7, but _01 vs later image of the
SAME tray 26.6 -> two different photo types, not interchangeable replicates.

Test: train only on first images (_01), averaging over all trays' _01 photos available per sample,
vs the EXP037 baseline (one _01 photo per sample) and vs mixed-only photos.
Primary comparison keeps the EXP037-selected config fixed (PCA 32, ridge 10) to avoid re-selecting
on the blind checks; the other configs are shown only as a robustness view.

    python -I experiments/EXP039_dinov2_more_data/first_image.py
"""
import os, importlib.util, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('m39', os.path.join(HERE, 'model.py'))
E = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(E)
MID = ['0.063', '0.2', '0.63', '2', '6.3']
SANDS = ['HPC_Airbus BS10-4bis7', 'HPC_Airbus BS12-5bis8', 'HPC_Kleinkummerfeld 2-2', 'HPC_Kleinkummerfeld 2-3',
         'HPC_Kleinkummerfeld 9-4', 'HPC_Kleinkummerfeld 18-3']


def main():
    Y = E.Mo.ets_targets()
    R, f = E.load_rows(E.ETS_ALL)
    idx = pd.Series(f).str.extract(r'_(\d\d)\.jpg')[0].values
    k = R.groupby(level=0).cumcount().values
    sets = {'base: first photo only': R[k == 0],
            'all _01 photos (mean)': R[idx == '01'],
            'mixed photos only (mean)': R[idx != '01']}
    print('photos per sample:', {n: round(s.index.value_counts().mean(), 2) for n, s in sets.items()})
    tests = {'test24': E.load_rows('emb_test.npz')[0].groupby(level=0).mean(),
             'test96tta': E.load_rows('emb_test_f14_tta96.npz')[0].groupby(level=0).mean()}
    anc = pd.Series(E.Mo.ANCHOR[3:8], index=MID)
    rows, preds = [], {}
    for (sname, S), (tname, T), n, a in itertools.product(sets.items(), tests.items(), [32, 64], [1.0, 10.0, 100.0]):
        r, P = E.evaluate(S, T, 'mean', n, a, Y)
        rows.append(dict(train=sname, test=tname, pca=n, alpha=a, **r))
        if (n, a) == (32, 10.0):
            D = pd.DataFrame(P).T[list(range(3, 8))]; D.columns = MID
            preds[(sname, tname)] = (D.sub(D.loc['HPC_Airbus BS6-3']) + anc).clip(0, 100).loc[SANDS]
    R2 = pd.DataFrame(rows); R2['blind_mean'] = (R2.bs63 + R2.audorf_anch) / 2
    pd.set_option('display.width', 220)
    print('\nPRIMARY (EXP037 config: PCA 32, ridge 10):')
    print(R2[(R2.pca == 32) & (R2.alpha == 10)].drop(columns=['pca', 'alpha']).round(2).to_string(index=False))
    print('\nrobustness view (all configs), mean over configs:')
    print(R2.groupby(['train', 'test'])[['cv', 'bs63', 'audorf', 'audorf_anch', 'blind_mean']].mean().round(2).to_string())
    P = pd.concat(preds, names=['train', 'test', 'sample'])
    P.index = P.index.set_levels(P.index.levels[2].str.replace('HPC_', ''), level=2)
    print('\nAnchored private-sand predictions (PCA 32, ridge 10):')
    print(P.round(1).to_string())
    R2.to_csv(os.path.join(HERE, 'first_image_results.csv'), index=False)
    P.to_csv(os.path.join(HERE, 'first_image_preds.csv'))


if __name__ == '__main__':
    main()
