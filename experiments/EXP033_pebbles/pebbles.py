"""
EXP033 - pebble (>= 2 mm) detection in the sand photos at 10 px/mm.

Sand matrix = strong fine texture (grain boundaries every ~0.3 mm). A pebble surface is locally
smooth at the 0.1-0.3 mm scale. Pebble mask = regions whose fine-texture energy is well below the
photo's sand level, cleaned morphologically; each connected region is one pebble.
Outputs per photo: area share of pebbles with equivalent diameter >= 2 / 4 / 6.3 / 10 / 20 mm,
plus an overlay image for visual QA.

    python experiments/EXP033_pebbles/pebbles.py [--thr 0.45] [--viz]
"""
import argparse, os, sys
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP032_gravel_model'))
from features import meta, TEST_DIR  # noqa: E402

P = 10.0                                  # working px/mm
SIZES = [2.0, 4.0, 6.3, 10.0, 20.0]
VIZ = os.path.join(HERE, 'viz')


def interior(g):
    H, W = g.shape
    return g[int(.10 * H):int(.90 * H), int(.05 * W):int(.95 * W)] if H > W else \
           g[int(.05 * H):int(.95 * H), int(.10 * W):int(.90 * W)]


def pebble_mask(g, thr):
    """Pebbles = blobs whose brightness differs from the surrounding sand after the sand texture
    is averaged out (0.4 mm blur), OR that are locally smooth. thr = relative contrast threshold."""
    gs = cv2.GaussianBlur(g, (0, 0), 0.4 * P)
    loc = cv2.GaussianBlur(cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 51).astype(np.float32), (0, 0), 3 * P)
    rel = (gs - loc) / (loc + 1e-3)
    # sand-texture noise level after the 0.4 mm blur, robust over the photo
    s = 1.4826 * np.median(np.abs(rel - np.median(rel)))
    contrast = (np.abs(rel) > max(thr, 4 * s)).astype(np.uint8)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    e = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 3.0)); e = e / (np.median(e) + 1e-6)
    m = contrast | (e < 0.45).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))      # 0.7 mm
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def process(args):
    fname, thr, viz = args
    cam, sid, ppm = meta(fname, 'test')
    img = cv2.imdecode(np.fromfile(os.path.join(TEST_DIR, fname), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, None, fx=P / ppm, fy=P / ppm, interpolation=cv2.INTER_AREA)
    col = interior(img[:, :, 0]) if False else None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    sl = (slice(int(.10 * H), int(.90 * H)), slice(int(.05 * W), int(.95 * W))) if H > W else \
         (slice(int(.05 * H), int(.95 * H)), slice(int(.10 * W), int(.90 * W)))
    g = g[sl]
    m = pebble_mask(g, thr)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = stats[1:, cv2.CC_STAT_AREA].astype(float)
    # sieve size ~ minor axis of the blob (moments-equivalent ellipse); fall back to eq. diameter
    deq = 2 * np.sqrt(area / np.pi) / P
    big = np.where(deq >= 1.5)[0]
    for j in big:
        x, y, w, h = stats[j + 1, :4]
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == j + 1)
        if len(xs) > 5:
            cov = np.cov(np.vstack([xs, ys]))
            ev = np.sort(np.linalg.eigvalsh(cov))
            deq[j] = 4 * np.sqrt(max(ev[0], 1e-6)) / P            # minor axis = 4*sqrt(min eigval)
    row = dict(file=fname, sample_id=sid, camera=cam, n_pebbles_2mm=int((deq >= 2).sum()))
    for s in SIZES:
        row[f'area_ge_{s:g}'] = 100 * area[deq >= s].sum() / g.size
    if viz:
        os.makedirs(VIZ, exist_ok=True)
        rgb = img[sl].copy()
        keep = np.isin(lab, 1 + np.where(deq >= 2)[0])
        rgb[keep] = (0.5 * rgb[keep] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(os.path.join(VIZ, os.path.splitext(fname)[0].encode('ascii', 'replace').decode() + '.jpg'),
                    cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=float, default=0.45)
    ap.add_argument('--viz', action='store_true')
    a = ap.parse_args()
    files = sorted(os.listdir(TEST_DIR))
    with Pool(6) as p:
        rows = p.map(process, [(f, a.thr, a.viz) for f in files])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, f'pebbles_thr{a.thr}.csv'), index=False)
    pd.set_option('display.width', 200)
    print(df.groupby('sample_id')[[c for c in df.columns if c.startswith(('area', 'n_'))]].mean().round(2).to_string())


if __name__ == '__main__':
    main()
