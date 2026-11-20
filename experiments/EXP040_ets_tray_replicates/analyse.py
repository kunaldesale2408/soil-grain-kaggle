"""
EXP040 - does the ETS-hand component of v34 change when trained on more ETS photos?
ETS protocol: each dry tray is photographed 5x with MIXING between photos; image _01 = unmixed
oven-dried surface (EXP039 showed _01 and mixed photos are different photo types for DINO).
Photo sets (features per sample = mean over the set's photos):
  base   : EXP035 cache (one _01 photo per sample)  -> what v34 uses
  all_01 : every _01 photo (other trays' _01 added; 1-3 per sample)
  mixed  : mixed photos only (_02.._04), for contrast
Model = EXP036 ensemble (ridge10, ridge30, pls6), anchored: truth(BS6-3) + model(s) - model(BS6-3).
Checks: ETS 5-fold CV (ridge10), blind BS6-3 (ridge10 raw, as in EXP035), and the anchored
private-sand predictions (how far each set moves them).

    python -I experiments/EXP040_ets_tray_replicates/analyse.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer')
sys.path.insert(0, ROOT); sys.path.insert(0, E35)
import model as Mo  # EXP035  # noqa: E402
from src.metric import competition_metric as M  # noqa: E402

TG = [f'{t:g}' for t in Mo.TGT]
SANDS = ['HPC_Airbus BS10-4bis7', 'HPC_Airbus BS12-5bis8', 'HPC_Kleinkummerfeld 18-3',
         'HPC_Kleinkummerfeld 2-2', 'HPC_Kleinkummerfeld 2-3', 'HPC_Kleinkummerfeld 9-4']
MID = ['0.063', '0.2', '0.63', '2', '6.3']
PUB = pd.read_csv(os.path.join(ROOT, 'probing', 'public_labels_best.csv')).set_index('sample_id')


def ok(F):
    return F[F['error'].isna()] if 'error' in F else F


def photo_sets():
    base = ok(pd.read_csv(os.path.join(E35, 'cache', 'features_ets.csv')))
    extra = ok(pd.read_csv(os.path.join(HERE, 'cache', 'features_ets_extra.csv')))
    allp = pd.concat([base, extra], ignore_index=True)
    idx = allp['file'].str.extract(r'_(\d\d)\.jpg')[0]
    return {'base': base, 'all_01': allp[idx == '01'], 'mixed': allp[idx != '01']}


def fit_anchored(F, Y, T, cols):
    E = F.groupby('sample_id')[cols].mean().join(Y, how='inner').dropna()
    X, Yv = E[cols].values, E[TG].values
    anc = pd.Series(Mo.ANCHOR[3:10], index=TG)
    outs = []
    for mk in (lambda: Ridge(10.0), lambda: Ridge(30.0), lambda: PLSRegression(6, scale=False)):
        sc = StandardScaler().fit(X); m = mk().fit(sc.transform(X), Yv)
        P = pd.DataFrame(m.predict(sc.transform(T.values)), index=T.index, columns=TG)
        outs.append((P.sub(P.loc['HPC_Airbus BS6-3']) + anc).clip(0, 100))
    # checks with ridge10 (EXP035 protocol)
    oof = np.zeros_like(Yv)
    for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
        sc = StandardScaler().fit(X[tr]); oof[va] = Ridge(10.0).fit(sc.transform(X[tr]), Yv[tr]).predict(sc.transform(X[va]))
    cv = np.mean([M(Mo.to_curve(o)[None], Mo.to_curve(y)[None]) for o, y in zip(oof, Yv)])
    sc = StandardScaler().fit(X)
    bs = Mo.to_curve(Ridge(10.0).fit(sc.transform(X), Yv).predict(sc.transform(T.loc[['HPC_Airbus BS6-3']].values))[0])
    blind = M(PUB.loc[['HPC_Airbus BS6-3'], Mo.COLS].values, bs[None])
    return sum(outs) / len(outs), dict(n=len(E), photos=round(len(F) / F.sample_id.nunique(), 2), cv=cv, bs63=blind)


def main():
    Y = Mo.ets_targets()
    T0 = pd.read_csv(os.path.join(E35, 'cache', 'features_test.csv'))
    S = photo_sets()
    fine = [c for c in S['base'].columns if c.startswith(('fs_', 'acf_', 'log_density')) and c != 'fs_amp']
    cols = fine + [c for c in S['base'].columns if c.startswith(('cs_', 'thin_'))]
    T = T0[T0.ppm > 19].groupby('sample_id')[cols].mean()
    rows, preds = [], {}
    for name, F in S.items():
        P, r = fit_anchored(F, Y, T, cols)
        preds[name] = P.loc[SANDS, MID]; rows.append(dict(set=name, **r))
    pd.set_option('display.width', 220)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    Pp = pd.concat(preds, axis=1); Pp.index = Pp.index.str.replace('HPC_', '')
    print('\nAnchored private-sand predictions (ETS-hand ensemble):')
    print(Pp.round(1).to_string())
    for name in ('all_01', 'mixed'):
        print(f'max |{name} - base| per sieve:', (preds[name] - preds['base']).abs().max().round(1).to_dict())
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(HERE, 'preds.csv'))


if __name__ == '__main__':
    main()
