"""
EXP032 - binary granulometry (stone thickness) at 4 px/mm.
Foreground = pixels brighter than a 20 mm local mean (stones vs shadow gaps / matrix).
Opening with octagons of radius r keeps stone area thicker than d = (2r+1)/4 mm.
Feature: share of foreground area removed by the opening = "stone area thinner than d".
Run on all photos; per-sample means saved to cache/binary_gran.csv
"""
import os, sys
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import meta, crop_interior, TRAIN_DIR, TEST_DIR, OUT, P  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'EXP030_native_granulometry'))
from measure import octa  # noqa

RB = [4, 8, 12, 16, 22, 32, 45, 63, 90, 126]          # d = 2.25 .. 63.25 mm

def process(args):
    split, fname = args
    cam, sid, ppm = meta(fname, split)
    d = TRAIN_DIR if split == 'train' else TEST_DIR
    img = cv2.imdecode(np.fromfile(os.path.join(d, fname), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = crop_interior(cv2.resize(g, None, fx=P / ppm, fy=P / ppm, interpolation=cv2.INTER_AREA), cam)
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    fg = (gs > cv2.GaussianBlur(gs, (0, 0), 20 * P)).astype(np.uint8)
    a0 = fg.sum()
    row = dict(split=split, file=fname, sample_id=sid, camera=cam, fg=a0 / fg.size)
    for r in RB:
        o = octa(octa(fg, r, 'erode'), r, 'dilate')
        row[f'thin_{(2 * r + 1) / P:.1f}'] = 1 - o.sum() / a0
    return row

if __name__ == '__main__':
    jobs = [('train', f) for f in sorted(os.listdir(TRAIN_DIR))] + [('test', f) for f in sorted(os.listdir(TEST_DIR))]
    with Pool(6) as p:
        rows = p.map(process, jobs)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'binary_gran.csv'), index=False)
    print('done', len(rows))
