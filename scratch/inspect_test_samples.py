import os
import numpy as np
import pandas as pd
from PIL import Image

test_dir = 'data/Test_All_Photos/Test_All_Photos'
photos = sorted(os.listdir(test_dir))

samples = {}
for p in photos:
    # parse sample name
    # Format: iPhone14_HPC_Audorfring (1).JPG or iPhone16_HPC_Airbus BS10-4bis7 (2).JPG
    name = p.split('.')[0]
    # remove leading phone prefix
    if 'HPC_' in p:
        sid = 'HPC_' + p.split('HPC_')[1].split(' (')[0].split('.')[0]
    else:
        sid = p.split(' (')[0]
    sid = sid.replace('Münster', 'Muenster')
    samples.setdefault(sid, []).append(p)

print(f"Found {len(samples)} distinct test samples:")
rows = []
for sid, files in samples.items():
    brightness_list = []
    std_list = []
    contrast_list = []
    for f in files:
        img_path = os.path.join(test_dir, f)
        img = Image.open(img_path).convert('L')
        # Center crop 2000x2000
        w, h = img.size
        cx, cy = w // 2, h // 2
        crop = img.crop((cx - 1000, cy - 1000, cx + 1000, cy + 1000))
        arr = np.array(crop, dtype=np.float32)
        brightness_list.append(arr.mean())
        std_list.append(arr.std())
        # compute high frequency energy (Laplacian gradient magnitude)
        dx = np.diff(arr, axis=1)
        dy = np.diff(arr, axis=0)
        grad_mag = np.mean(np.abs(dx)) + np.mean(np.abs(dy))
        contrast_list.append(grad_mag)
        
    rows.append({
        'sample_id': sid,
        'num_photos': len(files),
        'phone': 'iPhone 14' if 'iPhone14' in files[0] else 'iPhone 16',
        'mean_brightness': np.mean(brightness_list),
        'std_contrast': np.mean(std_list),
        'edge_energy': np.mean(contrast_list)
    })

df = pd.DataFrame(rows)
pd.set_option('display.max_columns', 10)
pd.set_option('display.width', 1000)
print(df.to_string(index=False))
