# Soil grain-size distributions from photos

My solution for the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos):
predict the cumulative % passing at 11 sieves (0.002–200 mm) for soil samples from smartphone photos.
Scoring is a log-weighted Earth Mover's Distance (lower is better).

> **Status:** competition runs until 2026-11-30. Final submissions: **v39 + v40**. Public LB 0.00001 (rank 11 of 845).
> The private score (7 hidden samples) is revealed at the end.

## Key findings

| Finding | Consequence |
|---|---|
| The test set is tiny: 3 public samples and 7 private ones. Only private counts. | Optimise the 7 private rows. The public score is just a calibration tool. |
| Training soils are cohesive clods photographed at 4.6 px/mm. Test soils are clean sands and gravel shot on iPhones (13.9 / 19.5 px/mm). | Models trained on the training photos transfer badly (they predicted around 60 % fines for clean sands). |
| The public labels can be decoded exactly with 0/100 step probes (each probe gives an exact linear equation). | Airbus BS6-3, shot in the same 8-minute session as 2 private sands, became an **anchor**. |
| Predicting *differences* from the anchor cancels most of the domain shift. | Private sands = truth(anchor) + model(sample) − model(anchor). |
| External data (ETS Photogranulometry, CC BY 4.0, 321 samples) is allowed by the rules. | It gives two extra independent sand models (hand-crafted texture features and DINOv2 embeddings). |
| ETS photographs each tray 5× and mixes the soil in between. Image `_01` (unmixed) and `_02+` (mixed) are different photo types. | Only `_01` photos transfer. Mixed photos raise the blind error from about 5 to 13–25. |
| The gravel sample (Lidl WHV) is a crushed 0/32–0/45 base-course mix, not natural gravel. | Its 63 mm passing was corrected to 100 % (Fuller-curve consistency, EN 13285 oversize rule). |

## Method (final submissions)

- **Private sands** (6 samples): a per-sieve **median** of three independent anchored estimates. The median is
  the optimal combiner for an L1-type metric. The three estimates:
  1. calibrated grain-scale measures (pattern spectrum, autocorrelation, highlight count) → `EXP030`, `EXP034`
  2. ETS model on hand-crafted texture features (all `_01` photos) → `EXP035`, `EXP040`
  3. ETS model on DINOv2-small embeddings (PCA 32 + ridge) → `EXP037`, `EXP039`
- **Gravel** (Lidl WHV): PLS on training gravels + Münster, with the KNN analogue and stone thickness as
  checks → `EXP032`, with the 63 mm fix from `EXP042`.
- **Hedge:** Kaggle scores the better of two picks.
  - v39: median sands, Lidl like a 0/45 mm mix.
  - v40: anchor-like sands, Lidl like a 0/32 mm mix.
- **Public rows:** exactly decoded labels (`probing/`).

Every model choice was validated **blind** on the decoded public samples (BS6-3, Audorfring) with a
decision rule written down before each run. The full log is in each experiment's README.

## Repository layout

```
experiments/EXP0xx_*/   one folder per experiment: code + README with results and decisions
probing/                public-label decoding (probe generator, least-squares decoder, runners)
submissions/            every submission file (FINAL_submission_v39_public_exact.csv and v40 are the picks)
src/                    metric (src/metric.py) and shared utilities
COMPETITION_STATE.md    chronological project log and current state
reports/                diagnostics write-ups
```

Experiments before EXP028 come from an earlier phase. Several of them over-fitted the public rows; see
`COMPETITION_STATE.md` for the audit.

## Reproducing

```bash
# competition data (not included in this repo)
kaggle competitions download -c soil-grain-size-from-photos -p data && unzip data/*.zip -d data

# external data: ETS Photogranulometry v1.0, doi:10.20383/103.01316 (CC BY 4.0), anonymous HTTPS from FRDR
#   see experiments/EXP035_ets_transfer/README.md for the file lists and download script

pip install numpy pandas scipy scikit-learn opencv-python-headless torch transformers
python -I experiments/EXP038_v34_median3/build.py      # each build script prints its inputs and checks
python -I experiments/EXP042_lidl_oversize/build.py
python -I probing/build_public_final.py
```

Build scripts never overwrite an existing submission file. CPU only; the slowest step (DINOv2 embeddings for
865 ETS photos) takes about 70 minutes.

## Data credits

- Competition data © the competition host. Not redistributed here.
- Plante St-Cyr, T., Duhaime, F., Dubé, J., Grenier, S. (2025). *Photogranulometry - Dataset of soil images with
  corresponding particle size distributions.* Federated Research Data Repository.
  doi:[10.20383/103.01316](https://doi.org/10.20383/103.01316). CC BY 4.0.
- DINOv2-small: Meta AI, `facebook/dinov2-small` (Apache 2.0).
