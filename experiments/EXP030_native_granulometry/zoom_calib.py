"""
Response calibration of the three grain-scale measures: digitally zoom the anchor photos (Airbus BS6-3)
by known factors z and report what each measure says (true k = z). Note: zoom also magnifies optical
blur, so this is an approximation of a genuinely coarser sand photographed with the same camera.
"""
import os, sys
import numpy as np, cv2
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import TEST_DIR, load_norm  # noqa
from acf import radial_acf  # noqa

PPM = 19.525
FINE_PX = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 33, 39, 47]

def zoomed(g, z, rng):
    H, W = g.shape; h, w = int(H / z), int(W / z)
    y, x = (H - h) // 2, (W - w) // 2
    return cv2.resize(g[y:y + h, x:x + w], (int(w * z), int(h * z)), interpolation=cv2.INTER_CUBIC)

def tiles(g, n, t, seed):
    rng = np.random.default_rng(seed); H, W = g.shape
    for _ in range(n):
        y, x = rng.integers(0, H - t), rng.integers(0, W - t); yield g[y:y + t, x:x + t]

def spec(g):
    out = []
    for tl in tiles(g, 16, int(12 * PPM), 0):
        m = tl.mean(); row = []
        for px in FINE_PX:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
            row.append((m - cv2.morphologyEx(tl, cv2.MORPH_OPEN, k).mean()) + (cv2.morphologyEx(tl, cv2.MORPH_CLOSE, k).mean() - m))
        out.append(row)
    return np.array(FINE_PX) / PPM, np.median(out, 0)

def fit_k(d, v, dref, vref):
    best = (1e9, 1)
    for k in np.exp(np.linspace(np.log(0.5), np.log(3), 500)):
        x = np.log(d / k); m = (d >= 0.3) & (d <= 1.7) & (x >= np.log(dref[0])) & (x <= np.log(dref[-1]))
        if m.sum() < 4: continue
        r = np.log(v[m]) - np.interp(x[m], np.log(dref), np.log(vref)); e = np.var(r)
        if e < best[0]: best = (e, k)
    return best[1]

def acf_lag(g, lv=0.3):
    lags = []
    for tl in tiles(g, 16, int(16 * PPM), 1):
        prof = radial_acf(tl); k = np.argmax(prof < lv)
        lags.append((k - 1 + (prof[k - 1] - lv) / (prof[k - 1] - prof[k] + 1e-12)) / PPM)
    return np.median(lags)

def count(g):
    g = g / 128.0; gs = cv2.GaussianBlur(g, (0, 0), 1.2)
    peak = (gs == ndi.maximum_filter(gs, size=5)) & ((gs - ndi.minimum_filter(gs, size=9)) > 0.06)
    return np.median([p.sum() / (p.size / PPM ** 2) for p in tiles(peak.astype(np.uint8), 30, 600, 5)])

if __name__ == '__main__':
    files = [f for f in os.listdir(TEST_DIR) if 'Airbus BS6-3' in f]
    gs = [load_norm(f, PPM) for f in files]
    ref_d, ref_v = zip(*[spec(g) for g in gs]); ref_d, ref_v = ref_d[0], np.mean(ref_v, 0)
    ref_acf = np.mean([acf_lag(g) for g in gs]); ref_cnt = np.mean([count(g) for g in gs])
    print(' z(true) | spectrum  acf   count')
    for z in [1.0, 1.25, 1.5, 2.0]:
        ks, ka, kc = [], [], []
        for g in gs:
            gz = zoomed(g, z, None)
            d, v = spec(gz); ks.append(fit_k(d, v, ref_d, ref_v))
            ka.append(acf_lag(gz) / ref_acf); kc.append(np.sqrt(ref_cnt / count(gz)))
        print(f'  {z:5.2f}  | {np.mean(ks):6.3f}  {np.mean(ka):6.3f}  {np.mean(kc):6.3f}')
