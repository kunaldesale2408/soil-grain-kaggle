# EXP037: DINOv2 embeddings + external ETS data (best-validated sand model)

`embed.py`: DINOv2-small (local HF cache, offline), greyscale flat-fielded tiles at common physical scales:
f19 (19.5 px/mm, 11.5 mm field), f14 (13.9 px/mm, 16 mm), c4 (4 px/mm, 56 mm). Mean CLS + patch tokens over 24 tiles per photo.
ETS: 290 photos (about 70 min on CPU). Test: 35 photos.

`model.py` grid search (scales × PCA × ridge alpha × train subset). **Selected:** f14, PCA 32, ridge α = 10, trained on ETS sand-like samples
(2 mm ≥ 70 %, n = 192). Stored in `selected.json`.

| check | EMD |
|---|---|
| ETS 5-fold CV (sands) | 20.4 (hand-crafted features: 39–47) |
| blind Airbus BS6-3 (iPhone 16) | 5.9 |
| blind Audorfring (iPhone 14, 20 % fines) | 12.0 → **7.1** after anchoring with the BS6-3 offset |
| Münster (cobbles) | 182: out of domain, not used for gravel |

The selection is stable across α = 1/10/100. Raw Audorfring prediction: fines 18.6 (true 20.0), 0.63 mm 72 (78), 2 mm 87.6 (90).
