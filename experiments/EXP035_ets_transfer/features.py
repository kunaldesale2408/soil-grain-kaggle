"""
EXP035 - identical texture features for the ETS photogranulometry photos (external, CC BY 4.0,
doi:10.20383/103.01316) and our test photos, at common physical scales:
  fine   (19.525 px/mm = iPhone 16 native): pattern spectrum (open+close) shape on 12 mm tiles,
          ACF lags, grain-highlight density
  coarse (4 px/mm): octagon pattern spectrum shape and binary stone granulometry
Images are only decoded (cv2); run with `python -I`.

    python -I experiments/EXP035_ets_transfer/features.py --what ets|test [--workers 4]
"""
import argparse, os, re, sys, time
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
ETS_DIR = 'D:/Kaggle/external_ets/images_soil'
TEST_DIR = os.path.join(ROOT, 'data', 'Test_All_Photos', 'Test_All_Photos')
PF = 19.525                                            # fine common scale (px/mm)
PC = 4.0                                               # coarse common scale
FINE_PX = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 33, 39, 47]
OCT_R = [2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 63, 90, 126]
ETS_PPM = 1 / 0.0394
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)); _SQ = np.ones((3, 3), np.uint8)


def octa(g, r, op):
    f = cv2.erode if op == 'erode' else cv2.dilate
    out = f(g, _CROSS, iterations=(r + 1) // 2)
    return f(out, _SQ, iterations=r // 2) if r // 2 else out


def tiles(g, n, t, seed):
    rng = np.random.default_rng(seed); H, W = g.shape
    for _ in range(n):
        y, x = rng.integers(0, H - t), rng.integers(0, W - t)
        yield g[y:y + t, x:x + t]


def radial_acf(t):
    t = t - t.mean(); t = t - cv2.GaussianBlur(t, (0, 0), t.shape[0] / 6)
    F = np.fft.fft2(t * np.outer(np.hanning(t.shape[0]), np.hanning(t.shape[1])))
    ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(F) ** 2))); ac /= ac.max()
    c = np.array(ac.shape) // 2; yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - c[0], xx - c[1]).astype(int)
    return np.bincount(r.ravel(), ac.ravel()) / np.bincount(r.ravel())


def lag(prof, lv):
    k = int(np.argmax(prof < lv))
    return (k - 1 + (prof[k - 1] - lv) / (prof[k - 1] - prof[k] + 1e-12)) / PF


def load(path, ppm, kind):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    if kind == 'ets':                                  # white tray rim + markers
        g = g[int(.12 * H):int(.88 * H), int(.10 * W):int(.90 * W)]
    else:                                              # iPhone: dark rims on the long-axis ends
        g = g[int(.10 * H):int(.90 * H), int(.05 * W):int(.95 * W)] if H > W else \
            g[int(.05 * H):int(.95 * H), int(.10 * W):int(.90 * W)]
    return g


def flat(g, ppm):
    H, W = g.shape
    small = cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    f = cv2.resize(cv2.GaussianBlur(small, (0, 0), 15 * ppm / 4), (W, H), interpolation=cv2.INTER_LINEAR)
    return 128.0 * g / (f + 1e-3)


def features(path, ppm, kind):
    g0 = load(path, ppm, kind)
    row = {}
    # ---- fine level at 19.525 px/mm (only if source resolution allows) ----
    if ppm >= PF * 0.99:
        g = cv2.resize(g0, None, fx=PF / ppm, fy=PF / ppm, interpolation=cv2.INTER_AREA) if ppm > PF * 1.01 else g0
        g = flat(g, PF)
        sp = []
        for t in tiles(g, 24, int(12 * PF), 0):
            m = t.mean(); r = []
            for px in FINE_PX:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
                r.append((m - cv2.morphologyEx(t, cv2.MORPH_OPEN, k).mean()) + (cv2.morphologyEx(t, cv2.MORPH_CLOSE, k).mean() - m))
            sp.append(r)
        sp = np.median(sp, 0)
        for px, v in zip(FINE_PX, sp):
            row[f'fs_{px / PF:.2f}'] = np.log(v / sp[-1] + 1e-6)
        row['fs_amp'] = np.log(sp[-1] + 1e-6)
        profs = [radial_acf(t) for t in tiles(g, 24, int(16 * PF), 1)]
        for lv in (0.5, 0.3, 0.15):
            row[f'acf_{lv}'] = float(np.log(np.median([lag(p, lv) for p in profs])))
        gn = cv2.GaussianBlur(g / 128.0, (0, 0), 1.2)
        dens = []
        for t in tiles(gn, 30, 600, 5):
            pk = (t == ndi.maximum_filter(t, size=5)) & ((t - ndi.minimum_filter(t, size=9)) > 0.06)
            dens.append(pk.sum() / (t.size / PF ** 2))
        row['log_density'] = float(np.log(np.median(dens)))
    # ---- coarse level at 4 px/mm ----
    gc = flat(cv2.resize(g0, None, fx=PC / ppm, fy=PC / ppm, interpolation=cv2.INTER_AREA), PC)
    m = gc.mean(); cs = []
    for r in OCT_R:
        cs.append((m - octa(octa(gc, r, 'erode'), r, 'dilate').mean()) + (octa(octa(gc, r, 'dilate'), r, 'erode').mean() - m))
    cs = np.array(cs)
    for r, v in zip(OCT_R, cs / cs[-1]):
        row[f'cs_{(2 * r + 1) / PC:.1f}'] = v
    gs = cv2.GaussianBlur(gc, (0, 0), 1.0)
    fg = (gs > cv2.GaussianBlur(gs, (0, 0), 20 * PC)).astype(np.uint8); a0 = fg.sum()
    for r in [4, 8, 12, 16, 22, 32]:
        row[f'thin_{(2 * r + 1) / PC:.1f}'] = 1 - octa(octa(fg, r, 'erode'), r, 'dilate').sum() / a0
    return row


def job(args):
    path, ppm, kind, sid = args
    try:
        r = features(path, ppm, kind)
    except Exception as e:                             # corrupt / partial download
        return dict(file=os.path.basename(path), sample_id=sid, kind=kind, error=str(e)[:100])
    r.update(file=os.path.basename(path), sample_id=sid, kind=kind, ppm=ppm)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', choices=['ets', 'test'], required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.what == 'ets':
        jobs = [(os.path.join(ETS_DIR, f), ETS_PPM, 'ets', int(f[:4]))
                for f in sorted(os.listdir(ETS_DIR)) if f.endswith('.jpg')]
    else:
        jobs = []
        for f in sorted(os.listdir(TEST_DIR)):
            m = re.match(r'(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?\.JPG$', f)
            sid = 'HPC_' + m.group(2).replace('Münster', 'Muenster').replace(',', '_')
            jobs.append((os.path.join(TEST_DIR, f), 13.942 if m.group(1) == 'iPhone14' else 19.525, 'test', sid))
    t0 = time.time()
    with Pool(a.workers) as p:
        rows = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, 'cache'), exist_ok=True)
    out = os.path.join(HERE, 'cache', f'features_{a.what}.csv')
    df.to_csv(out, index=False)
    print(f'{len(df)} photos in {time.time() - t0:.0f}s -> {out}; errors: {df.get("error", pd.Series(dtype=str)).notna().sum()}')


if __name__ == '__main__':
    main()
