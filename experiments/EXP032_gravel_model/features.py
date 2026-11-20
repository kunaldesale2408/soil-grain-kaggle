"""
EXP032 - coarse (gravel-range) features at a common 4 px/mm for TRAIN and TEST photos.

At 4 px/mm a 2 mm particle is 8 px, so the gravel fractions (2 / 6.3 / 20 / 63 mm) are visible in
both domains, unlike the sand fraction. Features per photo (on the tray interior, flat-fielded):
  - cumulative grey pattern spectrum (openings + closings with octagons, d = 1.25 .. 63 mm),
    normalised by its value at 63 mm (contrast invariant)
  - stone segmentation: area-weighted distribution of equivalent diameters of bright blobs
    (distance-transform watershed), cumulative share of segmented area finer than d.

    python experiments/EXP032_gravel_model/features.py
"""
import os, re, sys
import numpy as np
import cv2
import pandas as pd
from multiprocessing import Pool
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'EXP030_native_granulometry'))
from measure import removed_octa  # noqa: E402

TRAIN_DIR = os.path.join(ROOT, 'data', 'Training-All_Photos_updated', 'Training-All_Photos_updated')
TEST_DIR = os.path.join(ROOT, 'data', 'Test_All_Photos', 'Test_All_Photos')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
P = 4.0                                                     # common px/mm
R = [2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 63, 90, 126]        # octagon radii (px) -> d = (2r+1)/4 mm
SEG_D = [2.0, 4.0, 6.3, 10.0, 20.0, 40.0, 63.0]


def meta(fname, split):
    if split == 'train':
        m = re.match(r'(Motorola_Edge_60_fusion|Motorola_Edge|Samsung_A52)_([A-Z]\d{3})_(\d+)', fname)
        cam, sid = m.group(1), m.group(2)
        ppm = {'Motorola_Edge_60_fusion': 12.465, 'Motorola_Edge': 4.597, 'Samsung_A52': 4.555}[cam]
    else:
        m = re.match(r'(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?\.JPG$', fname)
        cam, sid = m.group(1), 'HPC_' + m.group(2).replace('Münster', 'Muenster').replace(',', '_')
        ppm = 13.942 if cam == 'iPhone14' else 19.525
    return cam, sid, ppm


def crop_interior(g, cam):
    """Remove tray rims / LED bar with fixed margins per camera (orientation aware)."""
    H, W = g.shape
    if cam == 'Samsung_A52':
        return g[int(.13 * H):int(.90 * H), int(.06 * W):int(.94 * W)]
    if cam == 'Motorola_Edge':
        return g[int(.04 * H):int(.96 * H), int(.08 * W):int(.92 * W)] if W > H else \
               g[int(.08 * H):int(.92 * H), int(.04 * W):int(.96 * W)]
    if cam == 'Motorola_Edge_60_fusion':
        return g[int(.06 * H):int(.94 * H), int(.08 * W):int(.92 * W)]
    # iPhones: rims on the long-axis ends after EXIF rotation
    return g[int(.10 * H):int(.90 * H), int(.05 * W):int(.95 * W)] if H > W else \
           g[int(.05 * H):int(.95 * H), int(.10 * W):int(.90 * W)]


def stones(g):
    """Bright-blob segmentation; returns cumulative area share finer than SEG_D and coverage."""
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    loc = cv2.GaussianBlur(gs, (0, 0), 6 * P)               # 6 mm local reference
    fg = (gs > loc).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dist = ndi.distance_transform_edt(fg)
    peaks = (dist == ndi.maximum_filter(dist, size=7)) & (dist >= 2.0)
    markers, n = ndi.label(peaks)
    if n == 0:
        return np.zeros(len(SEG_D)), 0.0
    lab = cv2.watershed(cv2.cvtColor(np.clip(gs, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                        np.where(fg > 0, markers, 0).astype(np.int32) + (fg == 0) * (n + 1))
    lab[(lab == n + 1) | (lab < 0)] = 0
    area = np.bincount(lab.ravel(), minlength=n + 2)[1:n + 1].astype(float)
    area = area[area > 0]
    deq = 2 * np.sqrt(area / np.pi) / P                     # mm
    tot = area.sum()
    cum = np.array([area[deq <= d].sum() / tot for d in SEG_D])
    return cum, float(tot / g.size)


def process(args):
    split, fname = args
    cam, sid, ppm = meta(fname, split)
    d = TRAIN_DIR if split == 'train' else TEST_DIR
    img = cv2.imdecode(np.fromfile(os.path.join(d, fname), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, None, fx=P / ppm, fy=P / ppm, interpolation=cv2.INTER_AREA)
    g = crop_interior(g, cam)
    flat = cv2.GaussianBlur(g, (0, 0), 15 * P)
    g = 128.0 * g / (flat + 1e-3)
    spec = np.array([sum(removed_octa(g, r)) for r in R])
    cum, cov = stones(g)
    row = dict(split=split, file=fname, sample_id=sid, camera=cam, h=g.shape[0], w=g.shape[1], coverage=cov)
    for r, v in zip(R, spec / spec[-1]):
        row[f'spec_{(2 * r + 1) / P:.1f}'] = v
    for dd, v in zip(SEG_D, cum):
        row[f'seg_{dd:g}'] = v
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [('train', f) for f in sorted(os.listdir(TRAIN_DIR))] + [('test', f) for f in sorted(os.listdir(TEST_DIR))]
    with Pool(6) as p:
        rows = p.map(process, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'features.csv'), index=False)
    print(df.groupby(['split', 'camera']).size())
    print('->', os.path.join(OUT, 'features.csv'))


if __name__ == '__main__':
    main()
