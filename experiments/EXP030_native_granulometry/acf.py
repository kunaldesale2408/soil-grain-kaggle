"""
EXP030 - independent grain-scale measure: radially averaged autocorrelation of the flat-fielded
photo on random tiles. For a packing of grains of size D the correlation length scales with D and
is insensitive to contrast. Reports lags (mm) where the ACF falls to 0.5 / 0.3 / 0.15.

    python experiments/EXP030_native_granulometry/acf.py
"""
import os, sys
import numpy as np
import cv2
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import TEST_DIR, PPM, sample_id, load_norm  # noqa: E402

LEVELS = [0.5, 0.3, 0.15]
TILE_MM = 16.0


def radial_acf(tile):
    t = tile - tile.mean()
    # suppress residual shading inside the tile (scale >> grains)
    t = t - cv2.GaussianBlur(t, (0, 0), t.shape[0] / 6)
    F = np.fft.fft2(t * np.outer(np.hanning(t.shape[0]), np.hanning(t.shape[1])))
    ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(F) ** 2)))
    ac /= ac.max()
    c = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - c[0], xx - c[1]).astype(int)
    prof = np.bincount(r.ravel(), ac.ravel()) / np.bincount(r.ravel())
    return prof


def process(fname, n_tiles=24, seed=1):
    cam, sid = sample_id(fname)
    ppm = PPM[cam]
    g = load_norm(fname, ppm)
    H, W = g.shape
    t = int(TILE_MM * ppm)
    rng = np.random.default_rng(seed)
    lags = []
    for _ in range(n_tiles):
        y, x = rng.integers(0, H - t), rng.integers(0, W - t)
        prof = radial_acf(g[y:y + t, x:x + t])
        row = []
        for lv in LEVELS:
            k = np.argmax(prof < lv)
            # linear interpolation between k-1 and k, in mm
            f = (prof[k - 1] - lv) / (prof[k - 1] - prof[k] + 1e-12)
            row.append((k - 1 + f) / ppm)
        lags.append(row)
    return dict(file=fname, sample_id=sid, camera=cam, lags=np.array(lags))


if __name__ == '__main__':
    files = sorted(os.listdir(TEST_DIR))
    with Pool(6) as p:
        res = p.map(process, files)
    import pandas as pd
    rows = []
    for r in res:
        med = np.median(r['lags'], 0)
        rows.append([r['sample_id'].replace('HPC_', ''), r['camera'], *med])
    df = pd.DataFrame(rows, columns=['sample', 'camera'] + [f'lag@{l}' for l in LEVELS])
    g = df.groupby(['camera', 'sample']).agg(['mean', 'min', 'max'])
    pd.set_option('display.width', 200)
    print(g.round(3).to_string())
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', 'acf.npy'),
            np.array(res, dtype=object), allow_pickle=True)
