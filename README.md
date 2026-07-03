# ecg-heartbeat-classification
# ECG Heartbeat Classification — MIT-BIH Arrhythmia Database

A neural network (MLP) classifying ECG heartbeats into 6 clinical classes, trained on the **MIT-BIH Arrhythmia Database**.

| Symbol | Description |
|--------|-------------|
| **N** | Normal beat |
| **L** | Left bundle branch block |
| **R** | Right bundle branch block |
| **A** | Atrial premature beat |
| **V** | Premature ventricular contraction (PVC) |
| **/** | Paced beat |

## The interesting part: catching a data leakage bug

The first version of this model scored **~98% accuracy** — suspiciously high for a 6-class medical classification problem. Digging into it revealed the cause: a random train/test split let beats from the **same patient** appear in both sets, so the model was partly memorizing individual patients rather than learning to recognize arrhythmias.

| Step | Method | Accuracy | What it tells you |
|------|--------|----------|--------------------|
| 1 | Random split | ~98% | Inflated — data leakage between patients |
| 2 | Patient-wise stratified split | ~72% | Honest generalization estimate |
| 3 | + Class weights | ~74%, more balanced recall | Corrects the bias toward the dominant "N" class |

## Class imbalance

The "N" (normal) class makes up ~70% of the data. Class weights (`sklearn.utils.class_weight`) were used to rebalance the loss during training — no data was duplicated or discarded. Minority classes (especially "A") saw a large recall improvement, at a small cost to "N" recall.

## Stack

- Python, TensorFlow / Keras
- scikit-learn (preprocessing, metrics, class weights)
- pandas, NumPy, Matplotlib

## Notebook

See [`ecg_heartbeat_classification.ipynb`](./ecg_heartbeat_classification.ipynb) for the full walkthrough: data exploration → baseline model → leakage diagnosis → patient-wise split → class weight correction.
