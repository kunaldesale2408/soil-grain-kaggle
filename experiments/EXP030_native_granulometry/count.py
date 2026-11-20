"""
EXP030 - third grain-scale measure: density of grain highlights (local brightness maxima) per mm^2.
For a packing of grains of size D the count per area ~ 1/D^2, independent of contrast and colour mix.
k relative to the anchor = sqrt(density_anchor / density_sample). iPhone 16 photos only (same ppm).
"""
import os, sys
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import TEST_DIR, PPM, sample_id, load_norm  # noqa

PROM = [0.03, 0.06, 0.10]          # peak prominence above 3x3-ring minimum, relative to local mean
TILE = 600

def process(fname):
    cam, sid = sample_id(fname)
    ppm = PPM[cam]
    g = load_norm(fname, ppm) / 128.0
    gs = cv2.GaussianBlur(g, (0, 0), 1.2)
    mx = ndi.maximum_filter(gs, size=5)
    mn = ndi.minimum_filter(gs, size=9)
    peak = (gs == mx)
    rng = np.random.default_rng(5); H, W = g.shape; out = []
    for _ in range(30):
        y, x = rng.integers(0, H - TILE), rng.integers(0, W - TILE)
        sl = (slice(y, y + TILE), slice(x, x + TILE))
        area_mm2 = (TILE / ppm) ** 2
        out.append([((peak[sl]) & ((gs[sl] - mn[sl]) > p)).sum() / area_mm2 for p in PROM])
    return sid, cam, np.median(np.array(out), 0)

if __name__ == '__main__':
    files = [f for f in sorted(os.listdir(TEST_DIR)) if 'iPhone14' not in f]
    with Pool(6) as p:
        res = p.map(process, files)
    df = pd.DataFrame([[s.replace('HPC_', ''), *v] for s, c, v in res], columns=['sample'] + [f'dens@{p}' for p in PROM])
    g = df.groupby('sample').mean()
    for c in g.columns:
        g['k' + c[4:]] = np.sqrt(g.loc['Airbus BS6-3', c] / g[c])
    pd.set_option('display.width', 200)
    print(g.round(3).sort_values('k@0.06').to_string())
