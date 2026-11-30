# SGEA-CBM: Edge-Guided Concept Bottleneck Modeling with Test-Time Clinical Intervention and Entropy-Masked Dual Explainability for Gastrointestinal Endoscopy

[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://gisegacbmrupam.streamlit.app)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%20%7C%202.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **Live Interactive Web Application:** **[https://gisegacbmrupam.streamlit.app](https://gisegacbmrupam.streamlit.app)**  
> Supports real-time image diagnosis with live Test-Time Concept Intervention (TTI) sliders, fast batch video timeline analysis, and live frame-by-frame superimposed Grad-CAM++ (+LFEM) XAI video streaming with downloadable `.csv` and `.mp4` exports.

---

## Executive Summary

| Metric / Capability | Outcome | Technical & Clinical Significance |
| :--- | :--- | :--- |
| **Autonomous Test Performance ($k = 0$)** | **89.39% Acc / 89.50% Macro-F1** | Surpasses black-box Baseline SGEA (`88.82%` Acc / `88.86%` F1) with zero accuracy penalty for interpretability |
| **Parameter Overhead** | **+263 Parameters (+0.006%)** | `4,379,826` (`SGEA-CBM`) vs. `4,379,563` (Baseline) — negligible computational overhead |
| **Esophagitis Recall ($+\text{TTI}\; k = 3$)** | **71.34% $\rightarrow$ 100.00%** | All `157 / 157` held-out test esophagitis frames recovered without retraining |
| **Esophagitis $\rightarrow$ Z-Line Errors ($+\text{TTI}\; k = 3$)** | **42 $\rightarrow$ 0 Errors** (vs. `46` Baseline) | Completely eliminates the primary anatomical confusion pair on held-out test data |
| **Normal Z-Line Recall ($+\text{TTI}\; k = 3$)** | **80.61% $\rightarrow$ 98.79%** | Eliminates the static recall trade-off observed in class-weighted fine-tuning (`79.39%`) |
| **Concept Bottleneck Fidelity** | **0.1026 Val / 0.1041 Test MAE** | Strongest alignment on `z_line_junction_anatomy` (`0.0416` Test MAE) |
| **Interactive Deployment** | **[Live Streamlit App](https://gisegacbmrupam.streamlit.app)** | End-to-end image TTI, batch video timelines, and live superimposed XAI video streaming |

---

## Internship Profile

| Field | Details |
| :--- | :--- |
| **Programme** | 10-Week Advanced Autumn Internship Programme on Data Science (Section-2) |
| **Host Institution** | **IDEAS** — Institute of Data Engineering, Analytics and Science Foundation, **Technology Innovation Hub (TIH) at Indian Statistical Institute (ISI), Kolkata** |
| **Intern** | **Rupam Nag** (`IDEAS-TIH/INTERN/2026/2389`) |
| **Academic Affiliation** | M.Tech. in Computer Science and Engineering, Aliah University, Kolkata |
| **Project Mentor** | Aditya Shankar Pal |
| **Period of Internship** | 21st September 2026 – 30th November 2026 |
| **Live Web Application** | [https://gisegacbmrupam.streamlit.app](https://gisegacbmrupam.streamlit.app) |
| **Author LinkedIn** | [https://www.linkedin.com/in/rupamnag](https://www.linkedin.com/in/rupamnag) |
| **Foundational Baseline Repository** | [rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag) |

---

## 1. Project Overview & Motivation

Automated gastrointestinal (GI) endoscopic image classification supports clinicians in identifying mucosal pathologies such as esophagitis, polyps, and ulcerative colitis on benchmarks like **Kvasir-v2** (`8` classes, `8,000` frames). However, standard convolutional neural networks (CNNs) map pixels directly to class probabilities as opaque black boxes. Diagnostic auditing of our foundational [SGEA-EfficientNetB0 baseline](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag) exposed two clinically critical failure modes:

1. **High-Confidence Anatomical Confusion:** Mild or early-stage **`esophagitis`** frames were frequently misclassified as **`normal-z-line`** (`49` validation errors; `46` held-out test errors) due to overlapping mucosal erythema and gastroesophageal junction geometry.
2. **Static Re-Weighting Trade-Offs:** Class-weighted fine-tuning ($1.5\times$ penalty on `esophagitis`, weight `1.5173`) reduced `esophagitis` $\rightarrow$ `normal-z-line` test errors (`46` $\rightarrow$ `34`), but degraded `normal-z-line` recall (`83.03%` $\rightarrow$ `79.39%`) and still offered no mechanism for clinicians to inspect or edit intermediate reasoning at inference time.

Following mentor guidance to integrate **Concept Bottleneck Models (CBMs)** (*Koh et al., ICML 2020*), this project restructures the classifier into **SGEA-CBM**, combining **edge-guided feature modulation (`SGEA`)**, **ante-hoc clinical concept reasoning (`7` GI concepts)**, **clinician-editable Test-Time Concept Intervention (`TTI`)**, and **entropy-masked post-hoc spatial localization (`Grad-CAM++` + `LFEM`)**.

---

## 2. Core Novelty & Contributions

1. **Edge-Guided Strict Concept Bottleneck (`SGEA-CBM`) with Zero Accuracy Penalty:** Couples a parameter-free residual Sobel-Guided Edge Attention (`SGEA`) module with a strict 7-concept bottleneck ($\hat{\mathbf{p}} = f_\psi(g_\phi(\mathbf{V}))$, zero skip connections), adding only `+263` parameters (`4,379,826` vs. `4,379,563`) while improving autonomous ($k = 0$) held-out test accuracy (`89.39%` vs. `88.82%`) and Macro-F1 (`89.50%` vs. `88.86%`) over the black-box baseline.
2. **Tissue-Masked Weak Concept Supervision:** Overcomes the lack of manual per-image concept annotations in Kvasir-v2 by masking dark endoscopic borders and UI text overlays ($\Omega(r, s) = \mathbb{I}[\max(R, G, B) > 0.12]$) and blending per-image visual cues (`Blue Dye Presence`, `Mucosal Erythema Redness`, `Mucosal Edge Irregularity`) 50/50 with clinical priors across 7 GI concepts.
3. **Clinician-in-the-Loop Disambiguation Without Retraining:** Border-artifact auditing (`161` validation esophagitis frames) confirmed nearly identical dark-border fractions (`51.17%` correct vs. `51.43%` incorrect), proving errors stem from genuine mucosal ambiguity. Test-Time Concept Intervention at $k = 3$ eliminates all `42` autonomous `esophagitis` $\rightarrow$ `normal-z-line` test errors (`42` $\rightarrow$ `0`), lifting both `esophagitis` recall (`100.00%`) and `normal-z-line` recall (`98.79%`) simultaneously.
4. **Dual-Level Explainability & End-to-End Video Deployment:** Unites ante-hoc clinical concept scores with post-hoc `Grad-CAM++` + adaptive Shannon-entropy `LFEM` overlays inside a publicly deployed Streamlit app, while empirically characterizing cross-organ drift (`101` `normal-cecum` frames shifting to `normal-pylorus` under global $k = 3$ TTI) to guide future organ-gated CBMs.

### Positioning Against Existing GI Classification Paradigms

| Research Paradigm | Spatial Edge Focus | Ante-Hoc Clinical Concepts | Post-Hoc Spatial XAI | Inference-Time Intervention | Handling of `esophagitis` vs. `normal-z-line` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard Transfer-Learned CNNs** | No | No | Optional | No | High-confidence black-box confusion |
| **SGEA-EfficientNetB0 (Baseline)** | Yes (`SGEA`) | No | Yes | No | `46` test errors (`70.70%` recall); uneditable |
| **Class-Weighted SGEA-EfficientNetB0** | Yes (`SGEA`) | No | Yes | No | Reduces errors (`34`), but degrades Z-line recall (`79.39%`) |
| **Proposed `SGEA-CBM` (Ours)** | **Yes (`SGEA`)** | **Yes (7 GI Concepts)** | **Yes (`Grad-CAM++` + `LFEM`)** | **Yes (`TTI`)** | **`0` test errors (`100.00%` esoph & `98.79%` Z-line recall at $k = 3$)** |

---

## 3. System Architecture & Mathematical Formulation

`SGEA-CBM` enforces a **strict information bottleneck** ($\hat{\mathbf{p}} = f_\psi(g_\phi(\mathbf{V}))$) with **zero skip connections** from visual feature maps to the final 8-class softmax head.

```mermaid
flowchart LR
    A["Input Frame\n224x224x3 RGB"] --> B["Online Augmentation\nFlip / Rot / Zoom / Contrast"]
    B --> C["EfficientNetB0\n7x7x1280 Feature Maps (U)"]
    B -.-> D
    C --> D["SGEA Layer\nSobel Edge + Sigmoid Gate (V)"]
    D --> E["GAP + Dense(256)\nDropout(0.4 / 0.3)"]
    E --> F["Concept Bottleneck g(V)\n7 Clinical Concepts in [0, 1]"]
    F --> G["Strict Task Head f(c_hat)\nDense(32) -> 8-Class Softmax"]
    H["Clinician TTI\nEdit k Concepts"] -.-> F
    C -.-> I["Grad-CAM++ & LFEM\nSpatial Heatmap & Box"]
```

### Key Mathematical Formulations

1. **Sobel-Guided Edge Attention (`SGEA`):** Computes channel-averaged Sobel edge magnitude $\mathbf{G}$, resizes and max-normalizes to $7 \times 7$ ($\bar{\mathbf{G}}$), and modulates EfficientNetB0 feature maps $\mathbf{U}$ via parameter-free residual sigmoid gating ($\beta = 5.0$, $\tau = 0.5$):
   $$\mathbf{\Gamma} = \sigma\!\left(\beta(\bar{\mathbf{G}} - \tau)\right), \qquad \mathbf{V} = \mathbf{U} \odot (\mathbf{1} + \mathbf{\Gamma})$$

2. **Strict Concept Bottleneck & Joint Loss:** Routes pooled edge-modulated features through $g_\phi(\mathbf{V}) \in [0,1]^7$ and predicts class probabilities exclusively via $f_\psi(\hat{\mathbf{c}})$, optimized with $\lambda_c = 1.0$ and $L_2$ weight decay $\gamma = 10^{-4}$:
   $$\hat{\mathbf{c}} = g_\phi(\mathbf{V}) \in [0, 1]^7, \qquad \hat{\mathbf{p}} = f_\psi(\hat{\mathbf{c}})$$
   $$\mathcal{J} = \mathcal{L}_{\mathrm{CE}}(y, \hat{\mathbf{p}}) + \lambda_c\,\mathcal{L}_{\mathrm{BCE}}(\mathbf{c}, \hat{\mathbf{c}}) + \gamma\Vert{}\mathbf{W}\Vert{}_F^2$$

3. **Tissue-Masked Weak Concept Supervision:** Excludes black endoscopic framing ($\Omega(r,s) = \mathbb{I}[\max_{c\in\{R,G,B\}} I_c(r,s) > 0.12]$) before computing visual cues and blending ($\alpha = 0.5$) with clinical priors $\pi_{y,j}$:
   $$c_j = \alpha\,s_j + (1 - \alpha)\,\pi_{y,j} \;\;(j \le 2), \qquad c_j = \pi_{y,j} \;\;(j \ge 3)$$

4. **Test-Time Concept Intervention (`TTI`) & `LFEM` Entropy Masking:** Clinician overrides on index set $\mathcal{I}_k$ immediately recompute $\hat{\mathbf{p}}^{(k)} = f_\psi(\tilde{\mathbf{c}}^{(k)})$ without retraining, while post-hoc `Grad-CAM++` heatmaps $\mathbf{S}$ are refined via $9 \times 9$ patch 32-bin Shannon entropy thresholding ($\theta_{\mathrm{ent}} = \mathrm{clip}(\bar{\mu}_{\mathcal{H}} + 0.5\bar{\sigma}_{\mathcal{H}}, 0.60, 0.95)$):
   $$\mathbf{B} = \mathbb{I}[\bar{\mathcal{H}} > \theta_{\mathrm{ent}}], \qquad \mathbf{S}_{\mathrm{final}} = \frac{\mathbf{S} \odot \mathbf{B}}{\max(\mathbf{S} \odot \mathbf{B}) + \varepsilon}$$

### Clinical Concepts & Weak Supervision Strategy

| # | Clinical Concept | Supervision Signal | Clinical Role in GI Endoscopy |
| :---: | :--- | :--- | :--- |
| 1 | `blue_dye_presence` | Tissue Blue Excess + Prior | Detects indigo carmine / methylene blue chromoendoscopy dye |
| 2 | `mucosal_erythema_redness` | Tissue Red Ratio + Prior | Quantifies mucosal redness and active inflammation |
| 3 | `mucosal_edge_irregularity` | Tissue Sobel Energy + Prior | Captures boundary roughness, folds, and lesion contours |
| 4 | `polypoid_elevation` | Clinical Prior | Distinguishes raised/lifted polyps from flat resection margins |
| 5 | `ulceration_or_bleeding` | Clinical Prior | Indicates mucosal breaks, friability, and severe inflammation |
| 6 | `z_line_junction_anatomy` | Clinical Prior | Shared anatomical landmark for `esophagitis` and `normal-z-line` |
| 7 | `normal_mucosa_appearance` | Clinical Prior | Differentiates healthy landmarks from pathological mucosa |

---

## 4. Dataset, Environment & Training Protocol

* **Dataset:** [Kvasir-v2](https://datasets.simula.no/kvasir/) — `8,000` RGB endoscopic frames evenly balanced across `8` classes (`1,000` frames per class): 5 pathological categories (`dyed-lifted-polyps`, `dyed-resection-margins`, `esophagitis`, `polyps`, `ulcerative-colitis`) and 3 normal landmarks (`normal-cecum`, `normal-pylorus`, `normal-z-line`).
* **Deterministic Split (`SEED = 42`, `BATCH_SIZE = 32`, `224 × 224` RGB):**
  * **Training:** `5,600` frames (`175` batches)
  * **Validation:** `1,184` frames (`37` batches) — checkpoint selection, error auditing, and TTI tuning
  * **Held-Out Test:** `1,216` frames (`38` batches) — strictly isolated final evaluation
* **Two-Stage Training:** Stage 1 freezes `EfficientNetB0` (`20` epochs, Adam $\text{lr} = 10^{-4}$); Stage 2 unfreezes the last `30` non-`BatchNormalization` layers (`20` epochs, Adam $\text{lr} = 10^{-5}$) with `EarlyStopping(patience=5)` and `ReduceLROnPlateau(factor=0.5, patience=2)`.

| Environment | Component | Specification / Version |
| :--- | :--- | :--- |
| **Local Training** | OS / CPU / RAM | Windows 10 (64-bit) / 8-Core Intel CPU / 15.91 GB RAM |
| **Local Training** | GPU Acceleration | NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA Enabled) |
| **Local Training** | ML & Vision Stack | Python `3.10.11`, TensorFlow `2.10.1`, OpenCV `4.10.0`, Scikit-learn `1.7.2` |
| **Cloud Deployment** | Web Runtime | Python `3.11`, TensorFlow-CPU `2.15.1`, Streamlit Community Cloud |

---

## 5. Quantitative Results & Benchmarks

### 5.1 Held-Out Test Comparison Across All 4 Methods ($N = 1,216$)

| Model Variant | Val Acc (%) | Test Acc (%) | Test Macro-F1 (%) | Esophagitis Recall (%) | Normal Z-Line Recall (%) | Esoph $\rightarrow$ Z-Line Errors | Clinician Editable |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SGEA-EfficientNetB0 (Baseline)** | 90.46 | 88.82 | 88.86 | 70.70 | 83.03 | 46 | No |
| **SGEA-EfficientNetB0 (Class-Weighted)** | 90.37 | 89.39 | 89.47 | 78.34 | 79.39 | 34 | No |
| **SGEA-CBM (Proposed, $k = 0$ Autonomous)** | **90.88** | **89.39** | **89.50** | 71.34 | 80.61 | 42 | Yes |
| **SGEA-CBM (Proposed + TTI $k = 3$)** | 88.43 | 88.90 | 88.01 | **100.00** | **98.79** | **0** | Yes |

### 5.2 Per-Class Held-Out Test Report — Autonomous `SGEA-CBM` ($k = 0$, $N = 1,216$)

| GI Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `dyed-lifted-polyps` | 0.9098 | 0.8705 | 0.8897 | 139 |
| `dyed-resection-margins` | 0.8947 | 0.9315 | 0.9128 | 146 |
| `esophagitis` | 0.7887 | 0.7134 | 0.7492 | 157 |
| `normal-cecum` | 0.9427 | 0.9548 | 0.9487 | 155 |
| `normal-pylorus` | 0.9874 | 0.9937 | 0.9905 | 158 |
| `normal-z-line` | 0.7557 | 0.8061 | 0.7801 | 165 |
| `polyps` | 0.9552 | 0.9343 | 0.9446 | 137 |
| `ulcerative-colitis` | 0.9325 | 0.9560 | 0.9441 | 159 |
| **Macro Average** | **0.8958** | **0.8950** | **0.8950** | **1,216** |
| **Weighted Average** | **0.8938** | **0.8939** | **0.8934** | **1,216** |

### 5.3 Test-Time Concept Intervention (TTI) Sweep ($k = 0 \rightarrow 5$)

| Intervened ($k$) | Last Added Clinical Concept | Val Acc (%) | Val Esoph Recall (%) | Val Errors | Test Acc (%) | Test Macro-F1 (%) | Test Esoph Recall (%) | Test Errors |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | None (Autonomous) | 90.88 | 72.05 | 44 | 89.39 | 89.50 | 71.34 | 42 |
| **1** | `mucosal_erythema_redness` | 85.64 | 81.99 | 29 | 83.47 | 82.71 | 77.07 | 34 |
| **2** | `ulceration_or_bleeding` | 88.77 | 99.38 | 1 | 88.98 | 88.24 | 99.36 | 1 |
| **3** | `normal_mucosa_appearance` | 88.43 | **100.00** | **0** | 88.90 | 88.01 | **100.00** | **0** |
| **4** | `blue_dye_presence` | 87.33 | **100.00** | **0** | 86.92 | 85.06 | **100.00** | **0** |
| **5** | `polypoid_elevation` | 89.27 | **100.00** | **0** | 88.98 | 87.13 | **100.00** | **0** |

> **Observed Limitation & Future Work (Cross-Organ Drift under Global TTI):** Global intervention at $k = 3$ resolves `esophagitis` (`157/157`) and `normal-z-line` (`163/165`) cleanly, while shifting `101` `normal-cecum` frames into `normal-pylorus` because both healthy landmarks share identical prior entries across the 3 intervened concepts ($\text{red} = 0.15$, $\text{ulcer} = 0.05$, $\text{norm} = 0.95$). Future work will add **region-gated intervention** and organ-specific anatomical concepts (e.g., `pyloric_sphincter_orifice` vs. `cecal_appendiceal_folds`).

### 5.4 Concept Prediction Fidelity (Held-Out Test MAE)

| Clinical Concept | Held-Out Test MAE ($[0, 1]$) | Diagnostic Interpretation |
| :--- | :---: | :--- |
| `z_line_junction_anatomy` | **0.0416** | Strongest alignment; reliably identifies gastroesophageal junction frames |
| `mucosal_edge_irregularity` | **0.0803** | Directly reflects Sobel-Guided Edge Attention (`SGEA`) features |
| `blue_dye_presence` | **0.0953** | Cleanly isolates chromoendoscopy-dyed classes |
| `ulceration_or_bleeding` | **0.1015** | Reliable estimation of mucosal breaks and friability |
| `normal_mucosa_appearance` | **0.1209** | Well-calibrated healthy mucosa baseline |
| `polypoid_elevation` | **0.1226** | Separates lifted polyps from flat resection margins |
| `mucosal_erythema_redness` | **0.1668** | Highest MAE due to endoscopic illumination and redness variance across organs |
| **Mean Across 7 Concepts** | **0.1041** ($\text{std} = 0.0390$) | Consistent weak-supervision alignment across all concepts (`0.1026` Val MAE) |

---

## 6. Interactive Streamlit Web Application & Dual-XAI

Launch the deployed prototype directly at **[https://gisegacbmrupam.streamlit.app](https://gisegacbmrupam.streamlit.app)**.

| Application Tab | Primary Capability | Key Technical Mechanism |
| :--- | :--- | :--- |
| **Tab 1: Image Diagnosis + Live TTI** | Single-frame GI classification & live 7-concept sliders | Real-time $f_\psi(\tilde{\mathbf{c}}^{(k)})$ recomputation + superimposed `Grad-CAM++` / `LFEM` |
| **Tab 2: Fast Batch Video Analysis** | Clip-level anomaly probability timeline & peak keyframe XAI | Batched inference + moving-average temporal smoothing + direct `.csv` export |
| **Tab 3: Live Video Detection + Superimposed XAI** | Frame-by-frame live heatmap, bounding box label & concept bars | Sliding `deque` temporal smoothing + inline base64 JPEG rendering & `.csv` / `.mp4` download |
| **Tab 4: About Project & Benchmarks** | Author profile, contributions & Kvasir-v2 benchmark tables | Reproducible held-out test metrics ($N = 1,216$) |

* **Automatic Weight Retrieval:** On first startup, `app.py` automatically downloads `sgea_cbm_joint_best.h5` from Google Drive via `gdown` if not already present locally.
* **Disclaimer:** This software is a research prototype evaluated on Kvasir-v2 and is not intended for standalone clinical diagnosis.

---

## 7. Repository Structure

```text
Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag/
├── app.py                                      # Interactive Streamlit web app (Image TTI + Batch/Live Video XAI)
├── GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb         # Complete reproducible training, benchmarking & Dual-XAI notebook
├── README.md                                   # Project documentation & experimental summary
├── requirements.txt                            # Pinned Python / TensorFlow / Streamlit dependencies
├── LICENSE                                     # MIT License
├── dataset/
│   └── README.md                               # Kvasir-v2 download & folder placement instructions
├── models/
│   └── sgea_cbm/                               # Auto-downloaded sgea_cbm_joint_best.h5 checkpoint directory
├── test_images/                                # Built-in sample endoscopic frames for one-click image demos
├── sample_videos/                              # Built-in sample endoscopy clips for one-click video demos
├── outputs/
│   ├── cached_predictions.npz                  # Cached val/test predictions & concept scores (zero re-run)
│   └── sgea_cbm_gradcam_overlay.png            # Final Grad-CAM++ + LFEM spatial overlay
├── reports/
│   ├── baseline_esophagitis_border_diagnostics.csv
│   ├── baseline_val_confusions.csv
│   ├── final_test_model_comparison.csv
│   ├── project_metadata.json
│   ├── sgea_cbm_test_concept_mae.csv
│   ├── sgea_cbm_test_tti_results.csv
│   ├── sgea_cbm_val_tti_results.csv
│   └── training_histories.json
└── figures/
    ├── 01_class_distribution.png
    ├── 02_sample_frames.png
    ├── 03_3d_method_comparison.png
    ├── 04_method_comparison_and_errors.png
    ├── 05_sgea_cbm_tti_curve.png
    ├── 06_confusion_matrices_comparison.png
    ├── 07_training_convergence.png
    ├── 08_3d_gradcam_surface.png
    ├── 09_full_pipeline_dual_xai.png
    └── 10_3d_sgea_cbm_architecture.png
```

---

## 8. Quick Start & Reproducibility

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag.git](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag.git)
cd Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag
pip install -r requirements.txt
```

### 2. Run the Interactive Streamlit App Locally

```bash
streamlit run app.py
```

*(Weights download automatically on the first run; built-in samples in `test_images/` and `sample_videos/` work out of the box.)*

### 3. Prepare Kvasir-v2 & Run the Training Notebook

Download the official **Kvasir-v2** dataset (`8,000` frames across `8` classes) from [Simula Datasets](https://datasets.simula.no/kvasir/), extract the `8` class folders into `dataset/kvasir-dataset-v2/`, and launch:

```bash
jupyter notebook GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb
```

> **Zero-Re-Run Inspection:** All validation/test predictions, concept activations, and epoch-by-epoch training histories are cached in `outputs/cached_predictions.npz` and `reports/training_histories.json` for instant metric and plot reproduction.

---

## 9. References

1. **Pogorelov, K., et al. (2017).** *KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection.* Proc. 8th ACM MMSys, pp. 164–169. [DOI:10.1145/3083187.3083212](https://doi.org/10.1145/3083187.3083212)
2. **van der Velden, B. H. M., Kuijf, H. J., Gilhuijs, K. G. A., & Viergever, M. A. (2022).** *Explainable Artificial Intelligence (XAI) in Deep Learning-Based Medical Image Analysis.* Medical Image Analysis, 79, 102470. [DOI:10.1016/j.media.2022.102470](https://doi.org/10.1016/j.media.2022.102470)
3. **Tan, M., & Le, Q. V. (2019).** *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* Proc. 36th ICML, PMLR 97, pp. 6105–6114. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
4. **Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020).** *Concept Bottleneck Models.* Proc. 37th ICML, PMLR 119, pp. 5338–5348. [arXiv:2007.04612](https://arxiv.org/abs/2007.04612)
5. **Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018).** *Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks.* IEEE WACV, pp. 839–847. [DOI:10.1109/WACV.2018.00097](https://doi.org/10.1109/WACV.2018.00097)
6. **Selvaraju, R. R., et al. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* Proc. IEEE ICCV, pp. 618–626. [DOI:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74)
7. **Sobel, I., & Feldman, G. (1968).** *A $3 \times 3$ Isotropic Gradient Operator for Image Processing.* Stanford Artificial Intelligence Project (SAIL).
8. **Shannon, C. E. (1948).** *A Mathematical Theory of Communication.* Bell System Technical Journal, 27(3), pp. 379–423.

---

## Citation

```bibtex
@misc{nag2026sgeacbm,
  author       = {Rupam Nag},
  title        = {SGEA-CBM: Edge-Guided Concept Bottleneck Modeling with Test-Time Clinical Intervention and Entropy-Masked Dual Explainability for Gastrointestinal Endoscopy},
  year         = {2026},
  howpublished = {Autumn Internship Project, IDEAS -- Technology Innovation Hub (TIH) at Indian Statistical Institute (ISI), Kolkata},
  url          = {[https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag)},
  note         = {Live Demo: [https://gisegacbmrupam.streamlit.app](https://gisegacbmrupam.streamlit.app)}
}
```

## Acknowledgements & License

This work was carried out during the **10-Week Autumn Internship Programme on Data Science** at **IDEAS — Technology Innovation Hub (TIH) at ISI Kolkata**. Sincere thanks to **Aditya Shankar Pal** for suggesting the Concept Bottleneck Model methodology and providing research guidance, and to the **IDEAS-TIH Programme Office** for hosting the internship. Released under the [MIT License](LICENSE).
