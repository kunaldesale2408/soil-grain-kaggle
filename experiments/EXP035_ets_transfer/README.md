# EXP035: Transfer from the ETS photogranulometry dataset (external, CC BY 4.0)

**Data:** Plante St-Cyr et al. (2025), *Photogranulometry v1.0*, doi:10.20383/103.01316: 321 Montréal soils, 45 MP photos at
39.4 µm/px, sieve (and partly hydrometer) PSDs. Allowed by competition rules §6a (public, free).
Local copy at `D:/Kaggle/external_ets`: labels, plus one dry photo per sample (290 photos, 9 GB), downloaded anonymously over HTTPS
(see `download.sh`).

**Features** (`features.py`): identical for ETS and test photos at common scales: fine at 19.525 px/mm (iPhone 16 native) with
pattern-spectrum shape, ACF lags and highlight density; coarse at 4 px/mm with octagon spectrum and binary stone granulometry.
Caches: `cache/features_ets.csv`, `cache/features_test.csv`.

**Results** (`model.py`):
- ETS 5-fold CV EMD is 39–47. This is high because ETS spans silts to gravels.
- **Blind check on the decoded Airbus BS6-3 (iPhone 16):** ridge (alpha 10, all features) scores EMD **7.7**.
  It predicts 0.2 / 0.63 / 2 mm = 19.1 / 74.2 / 99.4; the truth is 20.1 / 83.0 / 96.7.
  The other models score 11–36.
- The coarse-only (gravel) model fails on the decoded iPhone 14 samples: Münster EMD 85–124, Audorfring 29–42.
  It is not used for Lidl, because the ETS trays contain no cobbles.

**Use:** only as *differences* from the anchor: truth(BS6-3) + model(s) − model(BS6-3). The blend is in EXP036.
