# EXP004: Classical Geotechnical Vision Benchmark

## Objective
Determine whether explicit soil/grain classical visual features (Color, Texture at physical sieve scales, LBP/Gabor frequency wavelets, Particle Geometry, and Void/Packing structure) improve upon the **40.9300 EMD** baseline established in EXP003.

## Benchmark Results

| Experiment ID | Paradigm / Strategy | Features | Model Family | Mean CV (EMD) | CV Std | Overall OOF | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Gain vs 40.9300 |
|---|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **EXP004-A** | Baseline Scale Features | 23 | Ridge | **40.9300** | 9.1561 | **40.9300** | 52.76 | 46.04 | 28.87 | 36.05 | **-0.0000** |
| **EXP004-B** | Color Augmentation | 61 | Ridge | **42.8437** | 11.6103 | **42.8437** | 61.00 | 44.65 | 30.96 | 34.77 | **-1.9137** |
| **EXP004-C** | Physical Texture (1-20mm) | 43 | Ridge | **42.1780** | 9.5435 | **42.1780** | 54.26 | 47.71 | 29.33 | 37.41 | **-1.2480** |
| **EXP004-D** | LBP & Gabor Texture | 52 | Ridge | **42.5516** | 7.9910 | **42.5516** | 48.01 | 52.68 | 33.87 | 35.64 | **-1.6216** |
| **EXP004-E** | Particle / Grain Segmentation | 44 | Ridge | **45.8698** | 11.2839 | **45.8698** | 57.31 | 56.95 | 33.59 | 35.63 | **-4.9398** |
| **EXP004-F** | Pore & Void Packing Structure | 37 | Ridge | **44.2789** | 8.7922 | **44.2789** | 55.10 | 50.59 | 34.04 | 37.39 | **-3.3489** |
| **EXP004-G** | All Feature Families Combined | 145 | Ridge | **48.1642** | 13.5008 | **48.1642** | 64.47 | 58.49 | 35.82 | 33.87 | **-7.2342** |
| **EXP004-D_Tuned** | LBP & Sieve-Frequency Gabor | 52 | Ridge | **39.4224** | 7.9811 | **39.4224** | 46.18 | 48.54 | 31.30 | 31.68 | **+1.5076** |
| **EXP004-G_Ridge_FC** | All Combined + FC (Ridge) | 145 | Ridge | **43.7805** | 7.8045 | **43.7805** | 51.84 | 51.29 | 35.29 | 36.70 | **-2.8505** |
| **EXP004-G_ElasticNet_FC** | All Combined + FC (ElasticNet) | 145 | ElasticNet | **44.7368** | 9.9346 | **44.7368** | 53.28 | 55.91 | 33.72 | 36.03 | **-3.8068** |
| **EXP004-G_LightGBM_FC** | All Combined + FC (LightGBM) | 145 | LightGBM | **44.1242** | 11.3790 | **44.1242** | 55.28 | 55.72 | 32.84 | 32.65 | **-3.1942** |

## Key Conclusions
1. **EXP004-A strictly reproduced EXP003-D:** Exactly 40.9300 OOF EMD.
2. **New Competition Record Baseline:** **EXP004-D_Tuned** achieved **39.4224 OOF EMD**, a net gain of **+1.5076 points** over EXP003.
3. **Decisive Winning Family:** **LBP & Sieve-Frequency Gabor Wavelets (Feature Family 3)** contributed the most substantial improvements. Decomposing soil images into spatial frequency bands matching actual sieve apertures (2mm, 6mm, 20mm) and local micro-texture primitives directly encodes grain size fractions without the vulnerability of noisy particle segmentation.
4. **Hard Fold 0 Breakthrough:** Fold 0 error dropped from **52.76** (EXP003-D) down to **46.18** under EXP004-D_Tuned.
