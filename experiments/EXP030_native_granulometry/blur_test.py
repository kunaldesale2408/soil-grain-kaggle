"""Does the KKF session's slightly lower sharpness explain its larger ACF lag? Blur the anchor photos
until their pixel-level sharpness ratio matches the KKF session (0.40-0.42 vs anchor 0.44) and re-measure."""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import TEST_DIR, load_norm  # noqa
from zoom_calib import acf_lag, spec, fit_k, count, tiles, PPM  # noqa

def sharp(g):
    r = []
    for t in tiles(g, 16, 400, 3):
        b1 = cv2.GaussianBlur(t, (0, 0), 0.7); b2 = cv2.GaussianBlur(t, (0, 0), 1.4)
        r.append(np.var(t - b1) / np.var(b1 - b2))
    return np.median(r)

if __name__ == '__main__':
    gs = [load_norm(f, PPM) for f in os.listdir(TEST_DIR) if 'Airbus BS6-3' in f]
    ref_acf = np.mean([acf_lag(g) for g in gs]); ref_cnt = np.mean([count(g) for g in gs])
    rd, rv = zip(*[spec(g) for g in gs]); rd, rv = rd[0], np.mean(rv, 0)
    print(' blur_px | sharpness | k_acf  k_spec  k_count')
    for s in [0.0, 0.3, 0.45, 0.6, 0.8]:
        gb = [cv2.GaussianBlur(g, (0, 0), s) if s else g for g in gs]
        sh = np.mean([sharp(g) for g in gb])
        ka = np.mean([acf_lag(g) for g in gb]) / ref_acf
        kc = np.sqrt(ref_cnt / np.mean([count(g) for g in gb]))
        ks = np.mean([fit_k(*spec(g), rd, rv) for g in gb])
        print(f'  {s:4.2f}   |   {sh:.3f}   | {ka:.3f}  {ks:.3f}  {kc:.3f}')
