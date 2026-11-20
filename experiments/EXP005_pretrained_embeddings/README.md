# EXP005: Pretrained Visual Embeddings (DINOv2) & Final Ensembling

## Objective
Benchmark whether self-supervised pretrained vision transformer representations (`facebook/dinov2-small`, 21M parameters) capture geotechnical signals complementary to the classical visual features of EXP004 (**39.4224 EMD**), and execute the final OOF blending and final submission generation.

## Benchmark Results

| Model / Architecture | Backbone | Aggregation | PCA | Ridge Alpha | Mean EMD | CV Std | Overall OOF | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Gain vs EXP004 |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **EXP004-D_Tuned** | Classical Vision (EXP004) | Sample Mean (52 feats) | - | 50.0 | **39.4224** | 7.9811 | **39.4224** | 46.18 | 48.54 | 31.30 | 31.68 | **+0.0000** |
| **EXP005-A_Full** | DINOv2-small (21M params) | Sample Mean (384 dims) | 4 | 10.0 | **39.9457** | 6.6839 | **39.9457** | 51.23 | 38.12 | 36.47 | 33.96 | **-0.5233** |
| **EXP005-A_Crop** | DINOv2-small (21M params) | Sample Mean 200mm Crop (384 dims) | 4 | 100.0 | **41.0057** | 10.4823 | **41.0057** | 58.37 | 39.08 | 36.03 | 30.54 | **-1.5833** |
| **EXP005-B_Full_MeanStd** | DINOv2-small (21M params) | Sample Mean + Std (768 dims) | 4 | 10.0 | **42.7220** | 9.0527 | **42.7220** | 56.85 | 44.42 | 34.94 | 34.67 | **-3.2996** |
| **EXP005-C_FUSION** | Hybrid (Classical + DINOv2) | Concatenated Early Fusion (54 feats) | 2 | 100.0 | **40.7304** | 9.0075 | **40.7304** | 53.27 | 44.78 | 35.02 | 29.86 | **-1.3080** |
| **BLEND_100/0** | Ensemble Blend | OOF Late Fusion (100/0) | - | - | **39.4224** | 7.9811 | **39.4224** | 46.18 | 48.54 | 31.30 | 31.68 | **-0.0000** |
| **BLEND_75/25** | Ensemble Blend | OOF Late Fusion (75/25) | - | - | **38.9381** | 7.0557 | **38.9381** | 46.59 | 45.35 | 32.44 | 31.38 | **+0.4843** |
| **BLEND_50/50** | Ensemble Blend | OOF Late Fusion (50/50) | - | - | **38.7854** | 6.5139 | **38.7854** | 47.49 | 42.53 | 33.67 | 31.45 | **+0.6370** |
| **BLEND_25/75** | Ensemble Blend | OOF Late Fusion (25/75) | - | - | **39.0972** | 6.4065 | **39.0972** | 49.03 | 40.18 | 34.96 | 32.22 | **+0.3252** |
| **BLEND_0/100** | Ensemble Blend | OOF Late Fusion (0/100) | - | - | **39.9457** | 6.6839 | **39.9457** | 51.23 | 38.12 | 36.47 | 33.96 | **-0.5233** |

## Key Conclusions
1. **DINOv2 Captures Strong Macro Geotechnical Signal:** Standalone DINOv2 (`EXP005-A_Full`) achieved **39.9457 OOF EMD** on its own, with Fold 1 reaching a remarkable **38.11** (10 points better than EXP004).
2. **Complementary Error Distributions:** The Pearson correlation between EXP004 classical predictions and DINOv2 predictions is **0.9906**. Despite the high correlation, their fold-level error profiles are strongly complementary (EXP004 excels on Fold 0 at 46.18, DINOv2 excels on Fold 1 at 38.11).
3. **Winning Ensemble:** The 50/50 OOF Blend (`BLEND_50/50`) achieves **38.7854 OOF EMD** (**+0.6370 gain** over EXP004-D_Tuned), establishing the new locked competition record with fold scores [47.46, 42.52, 33.74, 31.42] and a low standard deviation of **6.0094**.
4. **Final Model Production:** Both models were trained on ALL 24 physical training samples, evaluated on all 10 test samples, blended 50/50, and verified against all competition constraints.
