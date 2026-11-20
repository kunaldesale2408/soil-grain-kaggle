# EXP040 — ETS-hand component with more ETS photos

**Question.** v34's ETS-hand vote (EXP035/036) was trained on one ETS photo per sample (image `_01`).
Does it change or improve with more photos?

**Data.** EXP035's hand-crafted features computed (EXP035's code unchanged) for the 575 extra ETS photos
of the 192 sand-like samples → `cache/features_ets_extra.csv` (575 rows, 0 errors, about 22 min with 4 workers).
EXP035's own cache is not touched.

**Photo types (see EXP039).** ETS photographs each dry tray 5× and mixes the soil between photos, so `_01`
(unmixed) and `_02..` (mixed) are different photo types. Sets compared:

| set | samples | photos/sample | ETS CV (ridge10) | blind BS6-3 (ridge10) | max change in private preds vs base |
|---|---|---|---|---|---|
| base (= v34's ETS-hand) | 290 | 1.00 | 43.49 | 7.71 | n/a |
| **all `_01`** | 290 | 1.59 | **43.18** | **6.57** | ≤ 1.1 points per sieve |
| mixed only | 192 | 2.11 | (sands only, not comparable) | 12.54 | up to 14.6 points per sieve |

The private predictions are the anchored EXP036 ensemble: ridge10, ridge30 and pls6, applied as
truth(BS6-3) + model(s) − model(BS6-3).

**Result.** `all _01` improves both CV and the only blind check available for hand features. Audorfring has
no fine-level features because iPhone 14 resolution is below 19.5 px/mm. The private predictions barely move, so
this is noise reduction rather than a new opinion. It is used in v36 (EXP041). Mixed photos are not used.

    python -I experiments/EXP040_ets_tray_replicates/features_extra.py --workers 4
    python -I experiments/EXP040_ets_tray_replicates/analyse.py      # -> results.csv, preds.csv
