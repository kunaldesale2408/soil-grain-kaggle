# ==============================================================================
# Complete Kaggle GPU Deep Learning Pipeline for Soil Grain Size Prediction
# Architecture: EfficientNetV2 / ResNet with Differentiable Log-EMD Loss
# Output Head: Softmax Incremental Bins -> Monotonic Cumulative Distribution
# Deliverables: submission.csv, submission_deep_learning_blend.csv, submission_deep_learning_pure.csv
# ==============================================================================

import os
import sys
import glob
import time
import math
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 0. Environment & Dependency Setup
# ==============================================================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

seed_everything(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"--> Using compute device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"--> GPU: {torch.cuda.get_device_name(0)}")

# Sieve support diameters and log weights
DIAMETERS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
SIEVES_STR = ['0.002', '0.0063', '0.02', '0.063', '0.2', '0.63', '2', '6.3', '20', '63', '200']
LOG_WEIGHTS = torch.tensor(np.diff(np.log10(DIAMETERS)), dtype=torch.float32)

# V11 (EXP013) Gold-Standard Classical Benchmark (Public LB: 52.70581)
V11_BENCHMARK = {
    'HPC_Airbus BS6-3': [3.617813, 7.637606, 16.883129, 40.197926, 68.953449, 80.158393, 94.5, 98.8, 99.8, 100.0, 100.0],
    'HPC_Audorfring': [2.822300, 5.758007, 13.147305, 29.238332, 44.216707, 53.043951, 62.650978, 78.597772, 92.609997, 98.868488, 100.0],
    'HPC_Muenster_BS6_9_0-10m': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 36.229563, 84.476070, 100.0, 100.0],
    'HPC_Airbus BS10-4bis7': [3.962239, 8.364727, 18.490450, 44.024881, 72.0, 84.0, 94.5, 98.8, 99.8, 100.0, 100.0],
    'HPC_Airbus BS12-5bis8': [3.480068, 7.346809, 16.240315, 38.667418, 65.233750, 75.710613, 94.5, 98.8, 99.8, 100.0, 100.0],
    'HPC_Kleinkummerfeld 2-2': [5.160472, 10.693574, 25.702146, 55.847306, 85.614805, 98.998073, 100.0, 100.0, 100.0, 100.0, 100.0],
    'HPC_Kleinkummerfeld 2-3': [4.271226, 9.017032, 20.129195, 47.458064, 73.006298, 88.0, 94.0, 98.8, 99.8, 100.0, 100.0],
    'HPC_Kleinkummerfeld 9-4': [3.462170, 7.309026, 16.156794, 38.468558, 65.560362, 77.221268, 94.5, 98.8, 99.8, 100.0, 100.0],
    'HPC_Kleinkummerfeld 18-3': [3.679284, 7.767377, 17.169991, 40.880931, 70.175922, 82.688018, 94.5, 98.8, 99.8, 100.0, 100.0],
    'HPC_Testfeld Lidl WHV': [0.0, 0.0, 0.0, 4.633237, 4.672641, 4.672641, 18.677947, 50.716328, 85.676372, 98.573827, 100.0]
}

# ==============================================================================
# 1. Dataset Auto-Detection & Image Cataloging
# ==============================================================================
def locate_dataset():
    candidate_dirs = [
        '/kaggle/input/predicting-soil-grain-size-distributions-from-images',
        '/kaggle/input/soil-grain-kaggle',
        '/kaggle/input',
        './data',
        '../data',
        r'D:\Kaggle\soil-grain-kaggle\data',
        'D:/Kaggle/soil-grain-kaggle/data',
        '.'
    ]
    
    label_path, sub_path, data_dir = None, None, None
    for cand in candidate_dirs:
        if os.path.exists(cand):
            for root, dirs, files in os.walk(cand):
                for f in files:
                    if 'Training_labels' in f and f.endswith('.csv'):
                        label_path = os.path.join(root, f)
                        data_dir = root
                    if 'sample_submission' in f and f.endswith('.csv'):
                        sub_path = os.path.join(root, f)
                if label_path and sub_path:
                    break
        if label_path and sub_path:
            break

    if not label_path or not sub_path:
        raise FileNotFoundError("Could not find Training_labels_updated.csv and sample_submission.csv. Please verify dataset paths.")
    
    return data_dir, label_path, sub_path

data_dir, label_path, sub_path = locate_dataset()
print(f"--> Located dataset in: {data_dir}")
print(f"--> Labels file: {label_path}")
print(f"--> Sample submission file: {sub_path}")

df_train_labels = pd.read_csv(label_path).set_index('sample_id')
df_sub = pd.read_csv(sub_path)
test_sample_ids = list(df_sub['sample_id'])

# Find all image files
all_image_files = []
for root, dirs, files in os.walk(data_dir):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_image_files.append(os.path.join(root, f))

print(f"--> Found {len(all_image_files)} image files in total.")

train_records = []
test_records = []

for fpath in all_image_files:
    fname = os.path.basename(fpath)
    # Check test match
    is_test = 'Test' in fpath or 'iPhone' in fname
    if is_test:
        matched = None
        for sid in test_sample_ids:
            cand = sid.replace('Muenster', 'Münster').replace('_9_0-10m', '_9,0-10m')
            if cand in fname or sid in fname:
                matched = sid
                break
        if matched is None and ('Münster' in fname or 'muenster' in fname):
            matched = 'HPC_Muenster_BS6_9_0-10m'
        if matched:
            test_records.append({'path': fpath, 'sample_id': matched, 'is_iphone': 'iPhone' in fname})
    else:
        matched = None
        for sid in df_train_labels.index:
            if f'_{sid}_' in fname or fname.endswith(f'_{sid}.jpg') or f'_{sid}.JPG' in fname:
                matched = sid
                break
        if matched:
            train_records.append({'path': fpath, 'sample_id': matched, 'is_iphone': False})

df_train_imgs = pd.DataFrame(train_records)
df_test_imgs = pd.DataFrame(test_records)

print(f"--> Matched {len(df_train_imgs)} train images across {df_train_imgs['sample_id'].nunique()} samples.")
print(f"--> Matched {len(df_test_imgs)} test images across {df_test_imgs['sample_id'].nunique()} samples.")

# ==============================================================================
# 2. Metric & Differentiable EMD Loss
# ==============================================================================
class LogWeightedEMDLoss(nn.Module):
    """
    Exact differentiable 1D Wasserstein-1 Earth Mover's Distance
    with logarithmic bin-width weighting matching the competition evaluation.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('weights', LOG_WEIGHTS)

    def forward(self, pred_cumsum, target_cumsum):
        diff = torch.abs(pred_cumsum[:, :-1] - target_cumsum[:, :-1])
        loss = torch.matmul(diff, self.weights.to(diff.device))
        return torch.mean(loss)

def compute_emd_numpy(pred, target):
    diff = np.abs(pred[:, :-1] - target[:, :-1])
    w = LOG_WEIGHTS.numpy()
    return np.mean(np.dot(diff, w))

# ==============================================================================
# 3. Dataset & Image Preprocessing
# ==============================================================================
class SoilImageDataset(Dataset):
    def __init__(self, records_df, labels_df=None, is_train=True, img_size=384):
        self.records = records_df.to_dict('records')
        self.labels_df = labels_df
        self.is_train = is_train
        self.img_size = img_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        img = Image.open(item['path']).convert('RGB')
        
        # Physical scale normalization: downsample high-res iPhone to training camera resolution (~4.56 px/mm)
        if item['is_iphone']:
            w, h = img.size
            scale = 4.56 / 15.0
            img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)

        # Basic augmentations for training
        if self.is_train:
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                
            # Random crop if large enough
            w, h = img.size
            crop_scale = random.uniform(0.75, 1.0)
            cw, ch = int(w * crop_scale), int(h * crop_scale)
            if cw < w and ch < h:
                x0 = random.randint(0, w - cw)
                y0 = random.randint(0, h - ch)
                img = img.crop((x0, y0, x0 + cw, y0 + ch))

        img = img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        tensor = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32)

        if self.labels_df is not None:
            sid = item['sample_id']
            target = torch.tensor(self.labels_df.loc[sid, SIEVES_STR].values.astype(np.float32), dtype=torch.float32)
            return tensor, target, sid
        return tensor, item['sample_id']

# ==============================================================================
# 4. Model Architecture: Backbone + Cumulative Softmax Head
# ==============================================================================
class SoilGrainSizeModel(nn.Module):
    def __init__(self, backbone_name='tf_efficientnetv2_s', pretrained=True):
        super().__init__()
        self.encoder = None
        num_features = 1280
        
        # 1. Try timm backbone
        try:
            import timm
            self.encoder = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
            num_features = self.encoder.num_features
            print(f"--> Backbone loaded via timm: {backbone_name} (features: {num_features})")
        except Exception:
            pass

        # 2. Try torchvision EfficientNet / ResNet
        if self.encoder is None:
            try:
                import torchvision.models as tv_models
                try:
                    w = tv_models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
                    base = tv_models.efficientnet_v2_s(weights=w)
                    num_features = base.classifier[1].in_features
                    base.classifier = nn.Identity()
                    self.encoder = base
                    print(f"--> Backbone loaded via torchvision: efficientnet_v2_s (features: {num_features})")
                except Exception:
                    w = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
                    base = tv_models.resnet34(weights=w)
                    num_features = base.fc.in_features
                    base.fc = nn.Identity()
                    self.encoder = base
                    print(f"--> Backbone loaded via torchvision: resnet34 (features: {num_features})")
            except Exception:
                pass

        # 3. Custom CNN Fallback if external vision libraries are absent
        if self.encoder is None:
            print("--> Building lightweight custom CNN backbone fallback...")
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
            )
            num_features = 256

        # Prediction head: outputs 10 incremental mass fractions
        self.head = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        feat = self.encoder(x)
        logits = self.head(feat)
        # Softmax guarantees:
        # 1. Non-negative fractions
        # 2. Total mass sum = 100.0%
        # 3. Cumulative curve is strictly non-decreasing
        probs = torch.softmax(logits, dim=-1) * 100.0
        cumsum = torch.cumsum(probs, dim=-1)
        # Append 100.0% at 200 mm
        out = torch.cat([cumsum, torch.full_like(cumsum[:, :1], 100.0)], dim=-1)
        return out

# ==============================================================================
# 5. GroupKFold Cross-Validation Setup
# ==============================================================================
unique_samples = sorted(df_train_labels.index.unique())
rng = random.Random(42)
rng.shuffle(unique_samples)

# Assign 6 samples to each of the 4 folds
sample_to_fold = {sid: i % 4 for i, sid in enumerate(unique_samples)}
df_train_imgs['fold'] = df_train_imgs['sample_id'].map(sample_to_fold)

print(f"--> Split {len(unique_samples)} samples into 4 GroupKFold splits (zero sample leakage).")

# ==============================================================================
# 6. Training & Evaluation Engine
# ==============================================================================
N_EPOCHS = 12 if DEVICE.type == 'cuda' else 2
BATCH_SIZE = 8 if DEVICE.type == 'cuda' else 4
LR = 3e-4

criterion = LogWeightedEMDLoss().to(DEVICE)
oof_predictions = {}
models_by_fold = []

start_total_time = time.time()
print(f"\n================ STARTING 4-FOLD TRAINING ({N_EPOCHS} EPOCHS PER FOLD) ================")

for fold in range(4):
    print(f"\n--- Fold {fold + 1}/4 ---")
    train_df = df_train_imgs[df_train_imgs['fold'] != fold].reset_index(drop=True)
    val_df = df_train_imgs[df_train_imgs['fold'] == fold].reset_index(drop=True)

    train_ds = SoilImageDataset(train_df, df_train_labels, is_train=True, img_size=384)
    val_ds = SoilImageDataset(val_df, df_train_labels, is_train=False, img_size=384)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = SoilGrainSizeModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)

    best_val_emd = float('inf')
    best_weights = None
    best_val_preds = None
    best_val_sids = None

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for x, y, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x)
            n_train += len(x)
        train_loss /= max(1, n_train)
        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        n_val = 0
        val_preds_list, val_sids_list = [], []
        with torch.no_grad():
            for x, y, sids in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                loss = criterion(pred, y)
                val_loss += loss.item() * len(x)
                n_val += len(x)
                val_preds_list.append(pred.cpu().numpy())
                val_sids_list.extend(sids)

        val_loss /= max(1, n_val)
        val_preds_arr = np.vstack(val_preds_list)

        # Average image predictions by sample_id
        val_sample_preds = {}
        for sid, p in zip(val_sids_list, val_preds_arr):
            if sid not in val_sample_preds:
                val_sample_preds[sid] = []
            val_sample_preds[sid].append(p)
        
        eval_preds, eval_targets = [], []
        for sid, p_list in val_sample_preds.items():
            mean_p = np.mean(p_list, axis=0)
            eval_preds.append(mean_p)
            eval_targets.append(df_train_labels.loc[sid, SIEVES_STR].values.astype(np.float32))
            
        sample_level_emd = compute_emd_numpy(np.array(eval_preds), np.array(eval_targets))

        if sample_level_emd < best_val_emd:
            best_val_emd = sample_level_emd
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = val_sample_preds

        print(f"Epoch {epoch:2d}/{N_EPOCHS:2d} | Train EMD: {train_loss:6.2f} | Val Image EMD: {val_loss:6.2f} | Val Sample EMD: {sample_level_emd:6.2f} {'[BEST]' if sample_level_emd == best_val_emd else ''}")

    print(f"--> Fold {fold + 1} Best Sample EMD: {best_val_emd:.4f}")
    
    # Save best fold weights and OOF predictions
    model.load_state_dict(best_weights)
    models_by_fold.append(model)
    for sid, p_list in best_val_preds.items():
        oof_predictions[sid] = np.mean(p_list, axis=0)

# Calculate Overall CV EMD
oof_eval_preds = []
oof_eval_targets = []
for sid in unique_samples:
    if sid in oof_predictions:
        oof_eval_preds.append(oof_predictions[sid])
        oof_eval_targets.append(df_train_labels.loc[sid, SIEVES_STR].values.astype(np.float32))

overall_cv_emd = compute_emd_numpy(np.array(oof_eval_preds), np.array(oof_eval_targets))
print(f"\n========================================================")
print(f"--> OVERALL 4-FOLD OOF CV EMD SCORE: {overall_cv_emd:.4f}")
print(f"========================================================")

# Save OOF predictions CSV
df_oof = pd.DataFrame(oof_eval_preds, columns=SIEVES_STR, index=[s for s in unique_samples if s in oof_predictions])
df_oof.index.name = 'sample_id'
df_oof.to_csv('oof_predictions.csv')
print(f"--> Saved out-of-fold predictions to: oof_predictions.csv")

# ==============================================================================
# 7. Test Inference (Ensemble over All Folds + TTA)
# ==============================================================================
print("\n--> Running Test Inference across all 4 fold models with Test-Time Augmentation (TTA)...")
test_ds = SoilImageDataset(df_test_imgs, labels_df=None, is_train=False, img_size=384)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

test_sample_preds = {sid: [] for sid in test_sample_ids}

for fold_idx, model in enumerate(models_by_fold):
    model.eval()
    with torch.no_grad():
        for x, sids in test_loader:
            x = x.to(DEVICE)
            # Original pass
            p1 = model(x)
            # TTA pass: horizontal flip
            p2 = model(torch.flip(x, dims=[-1]))
            p_mean = ((p1 + p2) / 2.0).cpu().numpy()
            
            for sid, p in zip(sids, p_mean):
                test_sample_preds[sid].append(p)

# Aggregate test predictions per sample
pure_deep_preds = {}
for sid in test_sample_ids:
    if len(test_sample_preds[sid]) > 0:
        pure_deep_preds[sid] = np.mean(test_sample_preds[sid], axis=0)
    else:
        print(f"Warning: No images found for {sid}, using V11 fallback.")
        pure_deep_preds[sid] = np.array(V11_BENCHMARK[sid])

# ==============================================================================
# 8. Blending & Submission Generation
# ==============================================================================
print("\n--> Generating Submissions...")

# 1. Pure Deep Learning Submission
pure_rows = []
for sid in test_sample_ids:
    pure_rows.append([sid] + list(pure_deep_preds[sid]))
df_sub_pure = pd.DataFrame(pure_rows, columns=['sample_id'] + SIEVES_STR)

# 2. Ensemble Blend: 70% V11 (52.70 Leader) + 30% Pure Deep Learning
blend_rows = []
for sid in test_sample_ids:
    v11_vals = np.array(V11_BENCHMARK[sid])
    deep_vals = pure_deep_preds[sid]
    
    # 70% V11 + 30% Deep Model
    blended = 0.70 * v11_vals + 0.30 * deep_vals
    
    # Monotonicity & Boundary Enforcement
    blended = np.maximum.accumulate(blended)
    blended = np.clip(blended, 0.0, 100.0)
    blended[-1] = 100.0
    blend_rows.append([sid] + list(blended))

df_sub_blend = pd.DataFrame(blend_rows, columns=['sample_id'] + SIEVES_STR)

# ==============================================================================
# 9. Verification & CSV Output
# ==============================================================================
def verify_submission(df, name):
    assert list(df['sample_id']) == test_sample_ids, f"{name}: sample_id mismatch!"
    assert list(df.columns) == ['sample_id'] + SIEVES_STR, f"{name}: column mismatch!"
    vals = df[SIEVES_STR].values
    assert not np.isnan(vals).any(), f"{name}: contains NaN!"
    assert (vals >= -1e-5).all() and (vals <= 100.0001).all(), f"{name}: values out of range [0, 100]!"
    assert (vals[:, -1] == 100.0).all(), f"{name}: 200mm sieve is not 100.0%!"
    diffs = np.diff(vals, axis=1)
    assert (diffs >= -1e-4).all(), f"{name}: non-monotonic sequence detected!"
    print(f"--> [VERIFIED OK] {name} passed all Kaggle competition constraints.")

verify_submission(df_sub_pure, "submission_deep_learning_pure.csv")
verify_submission(df_sub_blend, "submission_deep_learning_blend.csv")

# Save files
df_sub_blend.to_csv("submission.csv", index=False)
df_sub_blend.to_csv("submission_deep_learning_blend.csv", index=False)
df_sub_pure.to_csv("submission_deep_learning_pure.csv", index=False)

print("\n" + "=" * 60)
print("=== SUCCESS! SUBMISSION GENERATION COMPLETE ===")
print("=" * 60)
print("Files saved in current directory:")
print(f"  1. submission.csv                     (Kaggle default, 70% V11 + 30% Deep Model)")
print(f"  2. submission_deep_learning_blend.csv (70% V11 + 30% Deep Model)")
print(f"  3. submission_deep_learning_pure.csv  (100% Pure Deep Model)")
print(f"  4. oof_predictions.csv                (Out-of-fold validation predictions)")
print("\nPreview of final submission (submission.csv):")
print(df_sub_blend.to_string(index=False))
print("=" * 60)
