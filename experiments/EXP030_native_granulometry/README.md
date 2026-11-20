# EXP030: Native-resolution granulometry of the test photos

**Why:** the training soils are cohesive and photograph as clods, so models trained on them read "visible grains" as
"silty soil" (that is why EXP024 predicted about 60 % fines for clean test sands). The test photos are sharp enough
(iPhone 16: 19.5 px/mm, so a 0.3 mm grain is about 6 px) to measure grains directly. We calibrate these measurements on decoded public labels instead of training data.

**Session structure (EXIF):**
- 2025-04-24, within 8 minutes: Airbus BS10-4bis7, BS12-5bis8, BS6-3 (public anchor).
- 2025-04-22: KKF 9-4, 2-3, 18-3 in the morning; 2-2 at 15:44 (ISO 80).
- 2024-07-17: Münster (public), then Lidl WHV.
- 2024-10-08: Audorfring (public).

The tray spans 4017–4081 px in every iPhone 16 photo, so camera height was the same across sessions. Pixel-level sharpness is
also similar (0.40–0.46).

**Measures** (`measure.py`, `acf.py`, caches in `cache/`):
- Grey-level pattern spectrum (openings/closings). Fine level: native 12 mm tiles. Coarse level: 4 px/mm octagons.
- Radially averaged autocorrelation lengths on 16 mm tiles.

**Grain-scale factor k relative to Airbus BS6-3** (k > 1 means coarser):

| sample | spectrum (open+close) | open | close | ACF |
|---|---|---|---|---|
| Airbus BS10 | 1.00 | 1.06 | 0.85 | 1.00–1.05 |
| Airbus BS12 | 0.90 | 0.94 | 0.81 | 1.00–1.04 |
| KKF 18-3 | 0.93 | 0.92 | 0.93 | 1.17–1.19 |
| KKF 9-4 | 0.97 | 1.01 | 0.88 | 1.20–1.26 |
| KKF 2-2 | 1.00 (poor fit, high contrast) | 1.04 | 0.91 | 1.17 |
| KKF 2-3 | 1.25 | 1.44 | 0.94 | 1.30 |

**Reading:** KKF 2-3 is clearly coarser. Airbus BS10 and BS12 match the anchor. The other KKF samples conflict across
measures. The closing spectrum is probably contaminated by shadows and mottling.

**Next:**
1. Segment pebbles (≥ 2 mm) to get the gravel fractions (2 / 6.3 / 20 mm), calibrated on BS6-3 (2 mm = 96.71, 6.3 mm decoded next).
2. Combine the sand-scale measures with shrinkage towards the anchor.
3. Handle Lidl WHV once Münster and Audorfring are decoded.
