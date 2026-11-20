"""
EXP037 - DINOv2-small embeddings of ETS (external) and test photos at common physical scales.

Scales (px/mm -> 224 px tile = field of view):
  f19 : 19.525 -> 11.5 mm  (sand grains; ETS + iPhone 16 only)
  f14 : 13.942 -> 16.1 mm  (sand grains at iPhone-14 resolution; all photos -> blind check on Audorfring)
  c4  :  4.0   -> 56 mm    (gravel)
Preprocessing: greyscale, 15 mm flat-field, replicated to 3 channels, ImageNet normalisation
(colour and lighting differ between the Canon/ETS and iPhone/HPC set-ups).
Per photo and scale: mean CLS token and mean patch token over random tiles (768 dims).
Model weights: local HuggingFace cache (facebook/dinov2-small), loaded offline.

    python -I experiments/EXP037_dinov2_ets/embed.py --what test|ets [--tiles 24]
"""
import argparse, os, re, sys, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, cv2, torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
ETS_DIR = 'D:/Kaggle/external_ets/images_soil'
TEST_DIR = os.path.join(ROOT, 'data', 'Test_All_Photos', 'Test_All_Photos')
SCALES = {'f19': 19.525, 'f14': 13.942, 'c4': 4.0}
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_grey(path, kind):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    if kind == 'ets':
        return g[int(.12 * H):int(.88 * H), int(.10 * W):int(.90 * W)]
    return g[int(.10 * H):int(.90 * H), int(.05 * W):int(.95 * W)] if H > W else \
           g[int(.05 * H):int(.95 * H), int(.10 * W):int(.90 * W)]


def prep(g, ppm_src, ppm):
    s = ppm / ppm_src
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 0.99 else g
    H, W = g.shape
    small = cv2.resize(g, (max(8, W // 4), max(8, H // 4)), interpolation=cv2.INTER_AREA)
    flat = cv2.resize(cv2.GaussianBlur(small, (0, 0), max(1.0, 15 * ppm / 4)), (W, H), interpolation=cv2.INTER_LINEAR)
    g = np.clip(0.5 * g / (flat + 1e-3), 0, 1)                 # mean grey ~0.5
    return g


def tiles(g, n, seed, t=224):
    rng = np.random.default_rng(seed); H, W = g.shape
    out = []
    for _ in range(n):
        y, x = rng.integers(0, H - t), rng.integers(0, W - t)
        out.append(g[y:y + t, x:x + t])
    x = np.stack(out)[..., None].repeat(3, -1)
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def embed(model, x, tta=False):
    """Mean CLS + mean patch token; with tta also flips / 90-degree rotation (soil texture is isotropic)."""
    views = [x, x.flip(-1), x.flip(-2), x.rot90(1, (-2, -1))] if tta else [x]
    cls, pat = [], []
    with torch.no_grad():
        for v in views:
            for b in torch.split(v, 32):
                h = model(pixel_values=b.contiguous()).last_hidden_state
                cls.append(h[:, 0]); pat.append(h[:, 1:].mean(1))
    return np.r_[torch.cat(cls).mean(0).numpy(), torch.cat(pat).mean(0).numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--what', choices=['ets', 'test'], required=True)
    ap.add_argument('--tiles', type=int, default=24)
    ap.add_argument('--scales', default=','.join(SCALES), help='comma list, e.g. f14')
    ap.add_argument('--tta', action='store_true', help='flip/rotate test-time augmentation')
    ap.add_argument('--tag', default='', help='output suffix, e.g. _tta96')
    a = ap.parse_args()
    use = {k: SCALES[k] for k in a.scales.split(',')}
    from transformers import AutoModel
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    model = AutoModel.from_pretrained('facebook/dinov2-small').eval()
    if a.what == 'ets':
        jobs = [(os.path.join(ETS_DIR, f), 1 / 0.0394, 'ets', str(int(f[:4])))
                for f in sorted(os.listdir(ETS_DIR)) if f.endswith('.jpg')]
    else:
        jobs = []
        for f in sorted(os.listdir(TEST_DIR)):
            m = re.match(r'(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?\.JPG$', f)
            sid = 'HPC_' + m.group(2).replace('Münster', 'Muenster').replace(',', '_')
            jobs.append((os.path.join(TEST_DIR, f), 13.942 if m.group(1) == 'iPhone14' else 19.525, 'test', sid))
    os.makedirs(os.path.join(HERE, 'cache'), exist_ok=True)
    out = os.path.join(HERE, 'cache', f'emb_{a.what}{a.tag}.npz')
    done = dict(np.load(out, allow_pickle=True)) if os.path.exists(out) else {}
    rec = {k: list(v) for k, v in done.items()} if done else {'fname': [], 'sample_id': [], 'scale': [], 'emb': []}
    seen = set(zip(rec['fname'], rec['scale']))
    t0 = time.time()
    for n, (path, ppm_src, kind, sid) in enumerate(jobs):
        fname = os.path.basename(path)
        if all((fname, sc) in seen or ppm > ppm_src * 1.01 for sc, ppm in use.items()):
            continue                                    # nothing new for this photo: skip decoding
        try:
            g0 = load_grey(path, kind)
        except Exception as e:
            print('skip', fname, e); continue
        for sc, ppm in use.items():
            if (fname, sc) in seen or ppm > ppm_src * 1.01:
                continue
            g = prep(g0, ppm_src, ppm)
            if min(g.shape) < 240:
                continue
            e = embed(model, tiles(g, a.tiles, seed=n), tta=a.tta)
            rec['fname'].append(fname); rec['sample_id'].append(sid); rec['scale'].append(sc); rec['emb'].append(e)
        if n % 10 == 9:
            np.savez(out, **{k: np.array(v, dtype=object if k != 'emb' else np.float32) for k, v in rec.items()})
            print(f'{n + 1}/{len(jobs)} photos, {time.time() - t0:.0f}s', flush=True)
    np.savez(out, **{k: np.array(v, dtype=object if k != 'emb' else np.float32) for k, v in rec.items()})
    print(f'done: {len(jobs)} photos in {time.time() - t0:.0f}s -> {out}')


if __name__ == '__main__':
    main()
