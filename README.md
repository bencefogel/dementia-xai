
# Dementia Prediction and Explainability on Brainlat MRI Dataset

## Overview

This repository provides code to run dementia prediction on MRI scans from the Brainlat dataset using the `pyment` repository, along with Layer-wise Relevance Propagation (LRP) explainability for the model's predictions.

---

## Prerequisites

- **Python 3.12** and **Git** installed on your system.
- Preprocessed and filtered Brainlat MRI dataset placed under the `mri_data` folder.

---

## Installation

To install the `pyment` package from the public GitHub repository, run:

```bash
pip install git+https://github.com/estenhl/pyment-public
```

---

## Folder Structure

- `mri_data/` : Contains the preprocessed Brainlat MRI volumes and metadata CSV.
- `lrp_outputs/` : Stores generated LRP explanation images.

---

## Running the Code

### 1. Dementia Prediction

Run the script `brainlat_prediction.py` to generate dementia prediction probabilities for each MRI scan.  
This will create a new CSV file with an additional `prediction` column appended to `brainlat_mri_metadata.csv`.

### 2. Generating LRP Explainability Maps

Run `brainlat_lrp.py` to generate and save example explanation maps for cognitively normal (CN) and Alzheimer's disease (AD) samples.  
Outputs are saved in the folders:  
- `lrp_outputs/CN`  
- `lrp_outputs/AD`

### 3. Average LRP Explanation for Correctly Classified AD Patients

Run `brainlat_lrp_average.py` to compute and save an average LRP explanation map for correctly classified AD patients.  
It outputs a 4x4 grid image visualizing axial slices with relevance overlays.

---

## Important Notes

- The `explainability` module used for LRP was cloned from the [keras-explainability repository](https://github.com/estenhl/keras-explainability).
- MRI volumes are normalized by dividing voxel intensities by 255 before model input.
- The prediction threshold for AD classification is 0.5 (predictions > 0.5 are AD).

---

## Prediction Analysis Notebook

This Jupyter notebook (`prediction_analysis.ipynb`) provides analysis and visualization for dementia prediction results.

### Description

- Loads prediction results from `metadata_with_predictions.csv` in the `mri_data` folder.
- Filters samples to include only 'CN' and 'AD' diagnoses.
- Converts diagnosis to binary labels: 1 for AD, 0 for CN.
- Applies threshold (default 0.5) to convert prediction probabilities into binary predictions.
- Visualizes the distribution of prediction probabilities.
- Computes evaluation metrics: accuracy, precision, recall, F1 score.
- Displays confusion matrix.
- Plots ROC curve and computes AUC.

### How to use

1. Ensure you have run the prediction script to generate `metadata_with_predictions.csv`.
2. Run the notebook `prediction_analysis.ipynb` to generate visualizations and metrics.

---

