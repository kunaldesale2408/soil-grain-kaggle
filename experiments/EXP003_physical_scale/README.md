# EXP003: Physical Scale Normalization Benchmark

## Objective
Investigate whether correcting the train/test physical imaging-scale mismatch improves model generalization under the locked 4-fold Stratified Group-KFold split using the winning EXP002 B2 incremental mass fraction representation.

## Benchmark Results

| Experiment | Representation / Paradigm | Features | Mean CV (EMD) | CV Std | Overall OOF | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Gain vs Control |
|---|---|---|---|---|---|---|---|---|---|---|
| **EXP003-D (Scale-Aware Meta) [WINNER]** | Base + Explicit Camera Scale Meta | 23 | **40.9300** | **9.1561** | **40.9300** | 52.76 | 46.04 | 28.87 | 36.05 | **+1.6090** |
| **EXP003-E4 (Physical-FOV Multi-Scale)** | 200mm Physical Crop + Multi-Scale | 30 | **41.4090** | **8.3908** | **41.4090** | 51.56 | 47.77 | 32.17 | 34.14 | **+1.1300** |
| **EXP003-E3 (Physical-FOV Crop)** | 200mm Physical Crop (Pure Soil) | 18 | **42.3231** | 9.7942 | **42.3231** | 54.49 | 48.90 | 30.06 | 35.84 | **+0.2159** |
| **EXP003-A (Control)** | Pixel Normalized 256x256 (EXP002 B2) | 18 | **42.5390** | 12.6468 | **42.5390** | 60.80 | 47.78 | 29.62 | 31.96 | 0.0000 |
| **EXP003-C (Multi-Scale Full)** | 3 Physical Scales Full Image | 42 | **44.1986** | 11.2601 | **44.1986** | 59.11 | 51.07 | 33.46 | 33.15 | -1.6596 |
| **EXP003-B (Phys-Norm Full)** | 4.56 px/mm Rescaled Full Image | 18 | **44.2666** | 12.1453 | **44.2666** | 63.02 | 47.00 | 33.62 | 33.43 | -1.7276 |

## Key Findings
1. **Physical FOV Normalization works:** Extracting a standardized 200mm physical crop (EXP003-E3: **42.3231**) beats full image pixel resize (EXP003-A: **42.5390**). Adding multi-scale texture to the 200mm crop (EXP003-E4: **41.4090**) achieves a strong **+1.13 point gain**, slashing Fold 0 error from 60.80 down to 51.56!
2. **Scale-Aware Metadata (EXP003-D):** Explicitly augmenting with effective PPM and physical FOV dimensions yielded the lowest CV score overall (**40.9300**, **+1.6090 gain**).
