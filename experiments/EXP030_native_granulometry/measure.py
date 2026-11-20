"""
EXP030 - native-resolution optical granulometry of the TEST photos (no training data involved).

Grey-level morphological granulometry (Matheron pattern spectrum) on every test photo:
  openings with discs of growing diameter d remove bright grains smaller than d; the grey volume
  removed (per unit area) is V_open(d). Closings do the same for dark grains: V_close(d).
Sizes are in millimetres (native px/mm per camera), so photos are comparable within a camera.

Two levels so cost stays small:
  fine   : native resolution, random 12 mm tiles, d = 0.15 .. 2.5 mm
  coarse : whole tray interior, resampled per d so the disc is ~16 px, d = 1 .. 63 mm

    python experiments/EXP030_native_granulometry/measure.py [--tiles 20] [--workers 6]
"""
import argparse, os, re, time
import numpy as np
import cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_DIR = os.path.join(ROOT, 'data', 'Test_All_Photos', 'Test_All_Photos')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
PPM = {'iPhone14': 13.942, 'iPhone16': 19.525, 'iPhone_16': 19.525}
FINE_PX = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 33, 39, 47]   # odd disc diameters in px (native)
COARSE_PPM = 4.0
COARSE_R = [2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 63, 90, 126]  # octagon radii in px at 4 px/mm (1..63 mm)
FINE_TILE_MM = 12.0


def sample_id(fname):
    m = re.match(r'(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?\.JPG$', fname)
    return m.group(1), 'HPC_' + m.group(2).replace('Münster', 'Muenster').replace(',', '_')


def disc(d_px):
    d = max(3, int(round(d_px)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def removed(g, k):
    """Mean grey removed by opening (bright) and added by closing (dark)."""
    m = g.mean()
    return m - cv2.morphologyEx(g, cv2.MORPH_OPEN, k).mean(), cv2.morphologyEx(g, cv2.MORPH_CLOSE, k).mean() - m


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_SQUARE = np.ones((3, 3), np.uint8)


def octa(g, r, op):
    """Erode/dilate by an octagon of radius ~r (cross^ceil(r/2) + square^floor(r/2))."""
    f = cv2.erode if op == 'erode' else cv2.dilate
    out = f(g, _CROSS, iterations=(r + 1) // 2)
    return f(out, _SQUARE, iterations=r // 2) if r // 2 else out


def removed_octa(g, r):
    m = g.mean()
    o = octa(octa(g, r, 'erode'), r, 'dilate').mean()
    c = octa(octa(g, r, 'dilate'), r, 'erode').mean()
    return m - o, c - m


def load_norm(fname, ppm):
    img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fname), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    small = cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    flat = cv2.resize(cv2.GaussianBlur(small, (0, 0), 15 * ppm / 4), (W, H), interpolation=cv2.INTER_LINEAR)
    g = 128.0 * g / (flat + 1e-3)
    return g[int(0.10 * H):int(0.90 * H), int(0.05 * W):int(0.95 * W)]   # drop dark tray rims


def process(fname, n_tiles=20, seed=0):
    cam, sid = sample_id(fname)
    ppm = PPM[cam]
    g = load_norm(fname, ppm)
    H, W = g.shape
    # fine level
    t = int(FINE_TILE_MM * ppm)
    rng = np.random.default_rng(seed)
    fo, fc = np.zeros((n_tiles, len(FINE_PX))), np.zeros((n_tiles, len(FINE_PX)))
    for j in range(n_tiles):
        y, x = rng.integers(0, H - t), rng.integers(0, W - t)
        tile = g[y:y + t, x:x + t]
        for i, px in enumerate(FINE_PX):
            fo[j, i], fc[j, i] = removed(tile, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px)))
    # coarse level: whole interior at 4 px/mm, octagon openings
    s = COARSE_PPM / ppm
    gs = cv2.resize(g, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    co, cc = np.zeros(len(COARSE_R)), np.zeros(len(COARSE_R))
    for i, r in enumerate(COARSE_R):
        co[i], cc[i] = removed_octa(gs, r)
    return dict(file=fname, sample_id=sid, camera=cam, ppm=ppm,
                fine_d=np.array(FINE_PX) / ppm, fine_open=fo, fine_close=fc,
                coarse_d=(2 * np.array(COARSE_R) + 1) / COARSE_PPM, coarse_open=co, coarse_close=cc,
                std=float(g.std()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiles', type=int, default=20)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(TEST_DIR) if a.only is None or a.only in f)
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.starmap(process, [(f, a.tiles) for f in files])
    path = os.path.join(OUT, f'spectra_t{a.tiles}.npy')
    np.save(path, np.array(res, dtype=object), allow_pickle=True)
    print(f'{len(res)} photos in {time.time() - t0:.0f}s -> {path}')


if __name__ == '__main__':
    main()
