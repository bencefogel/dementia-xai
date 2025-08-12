import os
import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm
from pyment.models import BinarySFCN

# --- Paths ---
data_dir = 'mri_data'
meta_path = os.path.join(data_dir, 'brainlat_mri_metadata.csv')
output_path = os.path.join(data_dir, 'metadata_with_predictions.csv')

# --- Load metadata ---
data = pd.read_csv(meta_path)
data['MRI_ID'] = data['MRI_ID'].str.lower()

# --- Load model ---
model = BinarySFCN(weights='dementia-2024')

# --- Prediction function ---
def predict_dementia(mri_id):
    file_path = os.path.join(data_dir, f'{mri_id}_t1w.nii.gz')
    try:
        vol = nib.load(file_path).get_fdata()
        vol_norm = vol / 255.
        batch = np.expand_dims(vol_norm, axis=(0, -1))  # Shape: (1, 167, 212, 160, 1)
        score = float(model.predict(batch)[0])
        return score
    except Exception as e:
        print(f"[ERROR] {mri_id}: {e}")
        return np.nan

# --- Run prediction for each MRI_ID ---
tqdm.pandas()
data['prediction'] = data['MRI_ID'].progress_apply(predict_dementia)

# --- Save updated DataFrame ---
data.to_csv(output_path, index=False)
print(f"Predictions saved to: {output_path}")
