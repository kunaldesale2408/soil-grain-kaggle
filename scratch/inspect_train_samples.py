import os
import numpy as np
import pandas as pd
from PIL import Image

train_dir = 'data/Training-All_Photos_updated/Training-All_Photos_updated'
train_files = sorted(os.listdir(train_dir))

train_samples = {}
for f in train_files:
    # Example format: Motorola_Edge_F827_01.jpg or SM-A525F_H030_01.jpg
    # split by '_' to get sample_id
    parts = f.split('_')
    # find part starting with letter followed by 3 digits (e.g. F827, H030, G190)
    sid = None
    for p in parts:
        if (p.startswith('F') or p.startswith('G') or p.startswith('H')) and len(p) == 4 and p[1:].isdigit():
            sid = p
            break
    if sid:
        train_samples.setdefault(sid, []).append(f)

labels_df = pd.read_csv('data/Training_labels_updated.csv')
labels_map = dict(zip(labels_df['sample_id'], labels_df['2']))

rows = []
for sid, files in sorted(train_samples.items()):
    brightness_list = []
    std_list = []
    contrast_list = []
    for f in files:
        img_path = os.path.join(train_dir, f)
        img = Image.open(img_path).convert('L')
        w, h = img.size
        cx, cy = w // 2, h // 2
        crop_size = min(w, h, 2000) // 2
        crop = img.crop((cx - crop_size, cy - crop_size, cx + crop_size, cy + crop_size))
        arr = np.array(crop, dtype=np.float32)
        brightness_list.append(arr.mean())
        std_list.append(arr.std())
        dx = np.diff(arr, axis=1)
        dy = np.diff(arr, axis=0)
        grad_mag = np.mean(np.abs(dx)) + np.mean(np.abs(dy))
        contrast_list.append(grad_mag)
        
    rows.append({
        'sample_id': sid,
        'f_2mm': labels_map.get(sid, np.nan),
        'mean_brightness': np.mean(brightness_list),
        'std_contrast': np.mean(std_list),
        'edge_energy': np.mean(contrast_list)
    })

df = pd.DataFrame(rows)
pd.set_option('display.max_columns', 10)
pd.set_option('display.width', 1000)
print(df.sort_values('f_2mm').to_string(index=False))
