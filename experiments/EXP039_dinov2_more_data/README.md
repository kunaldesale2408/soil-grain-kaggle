# EXP039 — DINOv2 sand model: more ETS photos + test-time augmentation

**Question.** Does the ETS-DINO component of v34 (EXP037: f14, PCA 32, ridge 10, sand-like subset,
one ETS photo per sample) get better with more ETS photos per sample and TTA on the test photos?

**Answer: no new candidate.** Nothing beats the EXP037 model on *both* blind checks, so v34 is unchanged.
On the way, I found and fixed something important about the ETS data.

## Data added
- 575 extra dry ETS photos for the 192 sand-like samples (2 mm ≥ 70 %), embedded at f14 (24 tiles).
  Cache: `cache/emb_ets_all865.npz` (EXP037's 290 photos plus the 575 extras).
- Test photos re-embedded with 96 tiles × 4 views (flips and a 90° rotation):
  `../EXP037_dinov2_ets/cache/emb_test_f14_tta96.npz`.

## Key finding: ETS image `_01` is a different kind of photo
The ETS protocol photographs each dry tray **5 times, mixing the soil between photos** (paper p. 5).
Image `_01` is the unmixed, oven-dried surface; `_02…` are after mixing. Embedding distances within a sample:

| pair | mean L2 |
|---|---|
| `_01` vs `_01` of a different tray | 10.1 |
| later vs later image | 10.7 |
| `_01` vs later image of the **same** tray | **26.6** |

So the photos are not interchangeable replicates. Training on mixed photos destroys the transfer to our
test photos, which seem to look like the unmixed surface:

| train set (PCA 32, ridge 10) | test emb | ETS CV | blind BS6-3 | blind Audorfring | Audorfring anchored |
|---|---|---|---|---|---|
| first photo only (= EXP037 / v34) | 24 tiles | 20.66 | 5.28 | 11.39 | **7.28** |
| first photo only | 96 tiles TTA | 20.66 | 3.46 | 8.82 | 7.84 |
| all `_01` photos (1.6 per sample) | 24 tiles | 20.71 | 3.74 | 11.00 | 9.48 |
| all `_01` photos | 96 tiles TTA | 20.71 | **3.32** | 8.83 | 9.16 |
| mixed photos only | 96 tiles TTA | 19.69 | 12.78 | 14.30 | 25.78 |
| all photos averaged (`model.py`) | 96 tiles TTA | 19.28 | 25.08 | 22.27 | 40.44 |

ETS CV improves with mixed photos while the blind checks collapse, which is a clear case of CV not tracking transfer.

**Decision rule (stated before the run):** replace the DINO vote only if a variant beats EXP037 on **both**
blind checks with CV no worse. Each variant improves BS6-3 and worsens anchored Audorfring, so **no change**.
The anchored private-sand predictions of the `_01` variants differ from v34's DINO vote by ≤ 3 points per
sieve. Swapping the vote would move v34's private rows by about 1.9 EMD, which is too much to do without a clear win.

## Reproducibility fix
The extra embeddings were first appended to `../EXP037_dinov2_ets/cache/emb_ets.npz`. EXP037's `load()`
averages every photo in that file, so re-running EXP038 would no longer have reproduced the submitted
v34. That file has been restored to its original 870 rows (290 photos × 3 scales; the original rows were an
untouched prefix). The full set now lives here. Verified: rebuilding v34 in memory matches the submitted
file exactly (max abs diff 0.0). **Future embedding runs must use `embed.py --tag ...`**, which writes a
separate file and doesn't append to EXP037's cache.

## Scripts
- `model.py`: grid (mean vs per-photo rows, 1 vs all photos, PCA, alpha) → `grid_results.csv`
- `tray_stability.py`: one photo per sample, k-th photo → `tray_stability*.csv`
- `first_image.py`: `_01` vs mixed photo sets → `first_image_*.csv`

All are run with `python -I`.
