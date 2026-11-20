"""
EXP040 - hand-crafted EXP035 features for the extra ETS replicate trays (quartered sub-samples of the
same soil; up to 4 trays per sand-like sample). Uses EXP035's feature code unchanged and only the photos
missing from EXP035's cache, so the EXP035 cache is never touched. Resumable (saves every 20 photos).

    python -I experiments/EXP040_ets_tray_replicates/features_extra.py [--workers 4]
"""
import argparse, os, sys, time
import pandas as pd
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.join(ROOT, 'experiments', 'EXP035_ets_transfer')
sys.path.insert(0, E35)
import features as F35  # EXP035 features.py  # noqa: E402

OUT = os.path.join(HERE, 'cache', 'features_ets_extra.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    have = set(pd.read_csv(os.path.join(E35, 'cache', 'features_ets.csv'))['file'])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
    have |= {r['file'] for r in rows}
    jobs = [(os.path.join(F35.ETS_DIR, f), F35.ETS_PPM, 'ets', int(f[:4]))
            for f in sorted(os.listdir(F35.ETS_DIR)) if f.endswith('.jpg') and f not in have]
    print(f'{len(jobs)} photos to process ({len(rows)} already in {OUT})', flush=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(F35.job, jobs, chunksize=1)):
            rows.append(r)
            if n % 20 == 19:
                pd.DataFrame(rows).to_csv(OUT, index=False)
                print(f'{n + 1}/{len(jobs)} photos, {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print(f'done: {len(df)} rows -> {OUT}; errors: {df["error"].notna().sum() if "error" in df else 0}')


if __name__ == '__main__':
    main()
