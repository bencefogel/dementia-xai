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
    vol = nib.load(filepath).get_fdata()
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


# --- AD Images ---
print("Processing AD samples...")
correct_ad_explanations = []
example_volume = None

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
        continue

    # Save individual explanation PNG
    out_path = os.path.join(ad_dir, f"{mri_id}_AD_pred{pred:.3f}.png")
    # plot_and_save(vol, explanation, title=f"{mri_id} AD - Pred: {pred:.3f}", save_path=out_path)

    # Store explanation if prediction is correct (AD = 1)
    if pred > 0.5:
        correct_ad_explanations.append(explanation)
        if example_volume is None:
            example_volume = vol

print(f"\nAll CN explanations saved to: {cn_dir}")
print(f"All AD explanations saved to: {ad_dir}")

# --- Average Explanation Map ---
print("\nComputing average explanation map for correctly classified AD cases...")

# --- Average Explanation Map ---
print("\nComputing average explanation map for correctly classified AD cases...")

if correct_ad_explanations:
    mean_explanation = np.mean(correct_ad_explanations, axis=0)

    # Normalize example volume for better contrast
    example_volume = np.clip(example_volume, np.percentile(example_volume, 1), np.percentile(example_volume, 99))
    example_volume -= example_volume.min()
    example_volume /= example_volume.max()

    # --- 4x4 Grid of Axial Slices with masked overlay ---
    print("Saving 4x4 grid of average saliency slices...")
    fig, axs = plt.subplots(4, 4, figsize=(12, 12))
    slices = np.linspace(40, 120, 16, dtype=int)
    threshold = 0.2  # only show relevance above this

    for ax, slice_idx in zip(axs.flat, slices):
        base_slice = example_volume[:, :, slice_idx].T
        overlay = mean_explanation[:, :, slice_idx].T

        # Create mask for strong relevance (positive or negative)
        mask = np.abs(overlay) > threshold
        masked_overlay = np.ma.masked_where(~mask, overlay)

        ax.imshow(base_slice, cmap='gray', origin='lower')
        ax.imshow(masked_overlay, cmap='seismic', origin='lower', vmin=-1, vmax=1, alpha=0.8)
        ax.set_title(f"Slice {slice_idx}")
        ax.axis('off')

    plt.tight_layout()
    grid_path = os.path.join(output_dir, "avg_AD_explanation_grid.png")
    plt.savefig(grid_path, dpi=200)
    plt.close()
    print(f"Saved 4x4 grid to: {grid_path}")
else:
    print("No correctly classified AD examples found.")

