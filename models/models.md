# Saved Model Checkpoints

Trained TensorFlow/Keras `.weights.h5` checkpoints are excluded from Git tracking to keep the repository lightweight. Running `GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb` automatically recreates all three checkpoints:

- `models/sgea_efficientnetb0_best.weights.h5` — Two-stage Baseline `SGEA-EfficientNetB0` (`4,379,563` parameters)
- `models/class_weighted/sgea_class_weighted_best.weights.h5` — Class-weighted fine-tuned `SGEA-EfficientNetB0`
- `models/sgea_cbm/sgea_cbm_joint_best.weights.h5` — Proposed `SGEA-CBM` (`4,379,826` parameters; 7-concept bottleneck)

> **Note:** Pre-computed validation and held-out test predictions plus concept activations are already cached in `outputs/cached_predictions.npz` and `reports/training_histories.json`, so all metrics and visualizations can be reproduced without retraining.
