import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyment.models import BinarySFCN
from explainability import LRP, LRPStrategy
import pandas as pd

# --- Paths ---
data_dir = 'mri_data'
output_dir = os.path.join(data_dir, 'lrp_outputs')
cn_dir = os.path.join(output_dir, 'CN')
ad_dir = os.path.join(output_dir, 'AD')
os.makedirs(cn_dir, exist_ok=True)
os.makedirs(ad_dir, exist_ok=True)

meta_path = os.path.join(data_dir, 'brainlat_mri_metadata.csv')
data = pd.read_csv(meta_path)
data['MRI_ID'] = data['MRI_ID'].str.lower()

# --- Select Samples ---
cn_samples = data[data['diagnosis'] == 'CN']
ad_samples = data[data['diagnosis'] == 'AD']

# --- Model and LRP Setup ---
model = BinarySFCN(weights='dementia-2024')
lrp_strategy = LRPStrategy(
    layers=[
        {'flat': True},
        {'flat': True},
        {'alpha': 1, 'beta': 0},
        {'alpha': 1, 'beta': 0},
        {'alpha': 1, 'beta': 0},
        {'alpha': 1, 'beta': 0},
        {'epsilon': 0.25},
    ]
)
explainer = LRP(model, layer=-1, idx=0, strategy=lrp_strategy)

# --- Utilities ---
def normalize_volume(vol):
    return vol / 255.

def load_and_prepare(mri_id):
    filepath = os.path.join(data_dir, f'{mri_id}_t1w.nii.gz')
    vol = nib.load(filepath).get_fdata(dtype=np.float32)
    vol_norm = normalize_volume(vol)
    batch = np.expand_dims(vol_norm, axis=(0, -1))  # (1, 167, 212, 160, 1)
    return vol, batch

def plot_and_save(volume, explanation, title, save_path):
    slice_idx = volume.shape[2] // 2
    vol_slice = volume[:, :, slice_idx]
    expl_slice = explanation[:, :, slice_idx]

    plt.figure(figsize=(6, 6))
    plt.imshow(vol_slice.T, cmap='gray', origin='lower')
    plt.imshow(expl_slice.T, cmap='seismic', alpha=0.5, clim=(-1, 1))
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# --- CN Images ---
print("Processing CN samples...")
for idx, row in tqdm(cn_samples.iterrows(), total=cn_samples.shape[0]):
    mri_id = row['MRI_ID']
    vol, batch = load_and_prepare(mri_id)

    pred = float(model.predict(batch)[0])
    explanation = explainer.predict(batch)[0, ..., 0]
    explanation[vol == 0] = 0

    max_val = np.max(np.abs(explanation))
    if max_val != 0:
        explanation /= max_val
    else:
        print(f"[Warning] Zero explanation for {mri_id}")

    out_path = os.path.join(cn_dir, f"{mri_id}_CN_pred{pred:.3f}.png")
    plot_and_save(vol, explanation, title=f"{mri_id} CN - Pred: {pred:.3f}", save_path=out_path)

# --- AD Images ---
print("Processing AD samples...")
for idx, row in tqdm(ad_samples.iterrows(), total=ad_samples.shape[0]):
    mri_id = row['MRI_ID']
    vol, batch = load_and_prepare(mri_id)

    pred = float(model.predict(batch)[0])
    explanation = explainer.predict(batch)[0, ..., 0]
    explanation[vol == 0] = 0

    max_val = np.max(np.abs(explanation))
    if max_val != 0:
        explanation /= max_val
    else:
        print(f"[Warning] Zero explanation for {mri_id}")

    out_path = os.path.join(ad_dir, f"{mri_id}_AD_pred{pred:.3f}.png")
    plot_and_save(vol, explanation, title=f"{mri_id} AD - Pred: {pred:.3f}", save_path=out_path)

print(f"\nAll CN explanations saved to: {cn_dir}")
print(f"All AD explanations saved to: {ad_dir}")
