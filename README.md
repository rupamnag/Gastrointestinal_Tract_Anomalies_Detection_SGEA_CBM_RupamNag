# SGEA-CBM: Sobel-Guided Edge Attention Concept Bottleneck Models for Intervenable and Dual-Explainable Gastrointestinal Endoscopy Classification

## Executive Summary

| Metric / Capability | Outcome | Technical & Clinical Significance | 
| ----- | ----- | ----- | 
| **Autonomous Test Performance (**$k = 0$**)** | **89.39% Acc / 89.50% Macro-F1** | Surpasses black-box Baseline SGEA (`88.82%` Acc / `88.86%` F1) with zero accuracy penalty for interpretability | 
| **Parameter Overhead** | **+263 Parameters** | `4,379,826` (`SGEA-CBM`) vs. `4,379,563` (Baseline) — negligible computational overhead | 
| **Esophagitis Recall (**$+\text{TTI}\; k = 3$**)** | **71.34%** $\rightarrow$ **100.00%** | All `157 / 157` held-out test esophagitis frames recovered without retraining | 
| **Esophagitis** $\rightarrow$ **Z-Line Errors (**$+\text{TTI}\; k = 3$**)** | **46** $\rightarrow$ **0 Errors** | Completely eliminates the primary anatomical confusion pair on held-out test data | 
| **Normal Z-Line Recall (**$+\text{TTI}\; k = 3$**)** | **80.61%** $\rightarrow$ **98.79%** | Eliminates the static recall trade-off observed in class-weighted fine-tuning (`79.39%`) | 
| **Concept Bottleneck Fidelity** | **0.1026 Val MAE** | Strongest alignment on `z_line_junction_anatomy` (`0.0416` Test MAE) | 

## Internship Profile

| Field | Details | 
| ----- | ----- | 
| **Programme** | 10-Week Autumn Internship Programme on Data Science | 
| **Host Institution** | **IDEAS** — Institute of Data Engineering, Analytics and Science Foundation, **Technology Innovation Hub (TIH) at Indian Statistical Institute (ISI), Kolkata** | 
| **Intern** | **Rupam Nag** (`IDEAS-TIH/INTERN/2026/2389`) | 
| **Academic Affiliation** | M.Tech. in Computer Science and Engineering, Aliah University | 
| **Project Guide** | Aditya Shankar Pal | 
| **Duration** | 21 September 2026 – 30 November 2026 | 
| **Foundational Baseline Repository** | [rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag) | 

## 1. Project Overview & Motivation

Deep convolutional models achieve strong aggregate accuracy on gastrointestinal (GI) endoscopic benchmarks such as **Kvasir-v2** (`8` classes, `8,000` frames), yet conventional end-to-end classifiers operate as opaque black boxes. Diagnostic auditing of our foundational [SGEA-EfficientNetB0 baseline](https://github.com/rupamnag/Gastrointestinal_Tract_Anomalies_Detection_RupamNag) identified two clinically critical failure modes:

1. **High-Confidence Anatomical Confusion:** Mild or early-stage **`esophagitis`** frames were frequently misclassified as **`normal-z-line`** (`49` validation errors; `46` held-out test errors) because both occur at the gastroesophageal junction.

2. **Static Re-Weighting Trade-Offs:** Applying class-weighted fine-tuning ($1.5\times$ penalty on `esophagitis`) lowered `esophagitis` $\rightarrow$ `normal-z-line` test errors (`46` $\rightarrow$ `34`), but degraded `normal-z-line` recall (`83.03%` $\rightarrow$ `79.39%`) and still offered no mechanism for clinicians to inspect or correct reasoning at inference time.

Following supervisor guidance to adopt **Concept Bottleneck Models (CBM)** (*Koh et al., ICML 2020*), this project restructures the classifier into **SGEA-CBM**, integrating **ante-hoc clinical concept reasoning**, **Test-Time Concept Intervention (TTI)**, and **post-hoc spatial localization (`Grad-CAM++` + `LFEM`)**.

## 2. Core Novelty & Contributions

This work advances interpretable endoscopic classification through four methodological and empirical contributions:

1. **Edge-Guided Strict Concept Bottleneck (`SGEA-CBM`) with Zero Accuracy Penalty:** Couples a parameter-free residual Sobel-Guided Edge Attention (`SGEA`) module with a strict 7-concept bottleneck ($\hat{y} = f(g(x))$, zero skip connections), adding only `+263` parameters (`4,379,826` vs. `4,379,563`) while improving autonomous ($k = 0$) held-out test accuracy (`89.39%` vs. `88.82%`) and Macro-F1 (`89.50%` vs. `88.86%`) over the black-box baseline.

2. **Border-Masked Image-Grounded Weak Concept Supervision:** Overcomes the lack of manual per-image concept labels in Kvasir-v2 by masking dark endoscopic frames and corner text overlays ($\max(R, G, B) > 0.12$) and blending per-image visual cues (`blue_dye_presence`, `mucosal_erythema_redness`, `mucosal_edge_irregularity`) with domain-prior clinical semantics across 7 GI concepts.

3. **Clinician-in-the-Loop Disambiguation Without Static Recall Trade-Offs:** Demonstrates via border-artifact auditing that `esophagitis` $\rightarrow$ `normal-z-line` errors stem from mucosal ambiguity rather than dark borders (`51.17%` vs. `51.43%` dark border ratio), and shows that Test-Time Concept Intervention ($k = 3$) eliminates 100% of these test errors (`42` $\rightarrow$ `0`) while raising both `esophagitis` (`100.00%`) and `normal-z-line` (`98.79%`) recall simultaneously.

4. **Dual-Level XAI & Characterization of Cross-Organ Drift under Global TTI:** Pairs ante-hoc clinical concepts with post-hoc `Grad-CAM++` + `LFEM` heatmaps to audit uncertain predictions, and empirically characterizes cross-organ drift (`101` `normal-cecum` frames shifting to `normal-pylorus` under global $k = 3$ TTI due to shared healthy-mucosa priors), motivating region-gated intervention for multi-organ CBMs.

### Positioning Against Existing GI Classification Paradigms

| Research Paradigm | Spatial Edge Focus | Ante-Hoc Clinical Concepts | Post-Hoc Spatial XAI | Inference-Time Intervention | Handling of `esophagitis` vs. `normal-z-line` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Standard Transfer-Learned CNNs** | No | No | Optional | No | High-confidence black-box confusion | 
| **SGEA-EfficientNetB0 (Baseline)** | Yes (`SGEA`) | No | Yes | No | `46` test errors (`70.70%` recall); uneditable | 
| **Class-Weighted SGEA-EfficientNetB0** | Yes (`SGEA`) | No | Yes | No | Reduces errors (`34`), but degrades Z-line recall (`79.39%`) | 
| **Proposed `SGEA-CBM` (Ours)** | **Yes (`SGEA`)** | **Yes (7 GI Concepts)** | **Yes (`Grad-CAM++` + `LFEM`)** | **Yes (`TTI`)** | **`0` test errors (`100.00%` esoph & `98.79%` Z-line recall at** $k = 3$**)** | 

## 3. System Architecture (`SGEA-CBM`)

`SGEA-CBM` enforces a **strict information bottleneck** ($\hat{y} = f(g(x))$) with **zero skip connections** from visual feature maps to the final classification layer.

```
flowchart LR
    A["Input Frame\n224x224x3 RGB"] --> B["Online Augmentation\nFlip / Rot / Zoom / Contrast"]
    B --> C["EfficientNetB0\n7x7x1280 Feature Maps"]
    B -.-> D
    C --> D["SGEA Layer\nSobel Edge + Sigmoid Gate"]
    D --> E["GAP + Dense(256)\nDropout(0.4 / 0.3)"]
    E --> F["Concept Bottleneck g(x)\n7 Clinical Concepts in [0, 1]"]
    F --> G["Strict Task Head f(c_hat)\nDense(32) -> 8-Class Softmax"]
    H["Clinician TTI\nEdit k Concepts"] -.-> F
    C -.-> I["Grad-CAM++ & LFEM\nSpatial Heatmap"]

```

### Architectural Components & Optimization

1. **Input & Online Augmentation (**$224 \times 224 \times 3$**):** EfficientNet preprocessing combined with `RandomFlip("horizontal")`, `RandomRotation(0.1)`, `RandomZoom(0.1)`, and `RandomContrast(0.1)`.

2. **Transfer Learning Backbone (`EfficientNetB0`):** ImageNet-pretrained feature extractor producing $7 \times 7 \times 1280$ spatial semantic maps (`4,049,571` parameters).

   * **Stage 1 (Frozen Backbone Transfer Learning):** `20` epochs, Adam ($\text{lr} = 10^{-4}$), `ReduceLROnPlateau`, and `EarlyStopping`.

   * **Stage 2 (Fine-Tuning):** Unfreezes the top `30` non-BatchNormalization layers for `20` epochs, Adam ($\text{lr} = 10^{-5}$).

3. **Sobel-Guided Edge Attention (`SGEA`):** Parameter-free residual edge-attention layer spatially aligned with the augmented input image to emphasize mucosal contours, polyps, and ulceration margins:
   

   $$
   \mathbf{F}_{\text{SGEA}} = \mathbf{F} \odot \left(1 + \sigma\big(5.0 \cdot (\hat{\mathbf{E}}_{\text{Sobel}} - 0.5)\big)\right)
   $$

4. **Concept Predictor** $g(x) \rightarrow \hat{c} \in [0, 1]^7$**:** `GlobalAveragePooling2D` (`1,280`) $\rightarrow$ `Dropout(0.4)` $\rightarrow$ `Dense(256, ReLU, L2 = 1e-4)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(7, Sigmoid)`.

5. **Strict Task Predictor** $f(\hat{c}) \rightarrow \hat{y} \in \Delta^8$**:** `Dense(32, ReLU)` $\rightarrow$ `Dense(8, Softmax)` consuming **exclusively** the `7` concept probabilities (`+263` parameters total over baseline).

6. **Joint Training Objective:**
   

   $$
   \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}\big(y, f(g(x))\big) + \lambda \, \mathcal{L}_{\text{BCE}}\big(c, g(x)\big), \quad \lambda = 1.0
   $$

### Clinical Concepts & Weak Supervision Strategy

> **Methodological Transparency:** Because **Kvasir-v2** provides image-level class labels rather than manual per-image concept annotations from gastroenterologists, intermediate concept targets are generated via **image-grounded weak concept supervision**. Dark endoscopic borders and corner text overlays are masked out ($\max(R, G, B) > 0.12$), and per-image tissue measurements are blended (`50% / 50%`) with class-level clinical priors (`CLASS_CONCEPT_PRIOR`).

| \# | Clinical Concept | Supervision Signal | Clinical Role in GI Endoscopy | 
| ----- | ----- | ----- | ----- | 
| 1 | `blue_dye_presence` | Tissue Blue Excess + Prior | Detects indigo carmine / methylene blue chromoendoscopy dye | 
| 2 | `mucosal_erythema_redness` | Tissue Red Ratio + Prior | Quantifies mucosal redness and active inflammation | 
| 3 | `mucosal_edge_irregularity` | Tissue Sobel Energy + Prior | Captures boundary roughness, folds, and lesion contours | 
| 4 | `polypoid_elevation` | Clinical Prior | Distinguishes raised/lifted polyps from flat resection margins | 
| 5 | `ulceration_or_bleeding` | Clinical Prior | Indicates mucosal breaks, friability, and severe inflammation | 
| 6 | `z_line_junction_anatomy` | Clinical Prior | Shared anatomical landmark for `esophagitis` and `normal-z-line` | 
| 7 | `normal_mucosa_appearance` | Clinical Prior | Differentiates healthy landmarks from pathological mucosa | 

## 4. Dataset & Diagnostic Analysis

* **Dataset:** [Kvasir-v2](https://datasets.simula.no/kvasir/) — `8,000` RGB endoscopic frames evenly balanced across `8` gastrointestinal classes (`1,000` frames per class).

* **Deterministic Split (`SEED = 42`):**

  * **Training:** `5,600` frames (`175` batches)

  * **Validation:** `1,184` frames (`37` batches) — used for checkpointing, error auditing, and TTI tuning

  * **Held-Out Test:** `1,216` frames (`38` batches) — strictly isolated for final evaluation

* **Baseline Error & Border Artifact Audit (`161` Validation `esophagitis` Frames):**

  * Top baseline validation confusions: `esophagitis` $\rightarrow$ `normal-z-line` (`49`), `dyed-lifted-polyps` $\rightarrow$ `dyed-resection-margins` (`19`), and `normal-z-line` $\rightarrow$ `esophagitis` (`12`).

  * Border diagnostics confirmed virtually identical dark-border fractions between correctly classified (`51.17%`, $N = 111$, mean brightness `0.4711`) and misclassified (`51.43%`, $N = 50$, mean brightness `0.4727`) `esophagitis` frames, establishing that errors arise from genuine mucosal ambiguity rather than endoscopic framing shortcuts.

## 5. Quantitative Results & Benchmarks

### 5.1 Held-Out Test Comparison Across All 4 Methods ($N = 1,216$)

| Model Variant | Val Acc (%) | Test Acc (%) | Test Macro-F1 (%) | Esophagitis Recall (%) | Normal Z-Line Recall (%) | Esoph $\rightarrow$ Z-Line Errors | Clinician Editable | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **SGEA-EfficientNetB0 (Baseline)** | 90.46 | 88.82 | 88.86 | 70.70 | 83.03 | 46 | No | 
| **SGEA-EfficientNetB0 (Class-Weighted)** | 90.37 | 89.39 | 89.47 | 78.34 | 79.39 | 34 | No | 
| **SGEA-CBM (Proposed,** $k = 0$ **Autonomous)** | **90.88** | **89.39** | **89.50** | 71.34 | 80.61 | 42 | Yes | 
| **SGEA-CBM (Proposed + TTI** $k = 3$**)** | 88.43 | 88.90 | 88.01 | **100.00** | **98.79** | **0** | Yes | 

| GI Class | Precision | Recall | F1-Score | Support | 
| ----- | ----- | ----- | ----- | ----- | 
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

### 5.2 Test-Time Concept Intervention (TTI) Sweep ($k = 0 \rightarrow 5$)

Evaluating the standalone task head $f(\tilde{c})$ as clinician-verified concepts are progressively substituted demonstrates consistent generalization across validation and held-out test splits:

| Intervened ($k$) | Last Added Clinical Concept | Val Acc (%) | Val Esoph Recall (%) | Val Errors | Test Acc (%) | Test Esoph Recall (%) | Test Errors | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **0** | None (Autonomous) | 90.88 | 72.05 | 44 | 89.39 | 71.34 | 42 | 
| **1** | `mucosal_erythema_redness` | 85.64 | 81.99 | 29 | 83.47 | 77.07 | 34 | 
| **2** | `ulceration_or_bleeding` | 88.77 | 99.38 | 1 | 88.98 | 99.36 | 1 | 
| **3** | `normal_mucosa_appearance` | 88.43 | **100.00** | **0** | 88.90 | **100.00** | **0** | 
| **4** | `blue_dye_presence` | 87.33 | **100.00** | **0** | 86.92 | **100.00** | **0** | 
| **5** | `polypoid_elevation` | 89.27 | **100.00** | **0** | 88.98 | **100.00** | **0** | 

> **Observed Limitation & Future Work (Cross-Organ Drift under Global TTI):**
> In Figure 5 (right), global intervention at $k = 3$ resolves `esophagitis` (`157/157`) and `normal-z-line` (`163/165`) cleanly, while shifting `101` `normal-cecum` frames into `normal-pylorus`. Both healthy organs share identical prior entries across the 3 intervened concepts ($\text{red} = 0.15$, $\text{ulcer} = 0.05$, $\text{norm} = 0.95$), so global overwriting erases subtle continuous activations learned by $g(x)$. Future work will incorporate **anatomical-region-gated intervention** (restricting overrides to ambiguous/flagged Z-line cases) and organ-specific anatomical concepts (e.g., `pyloric_sphincter_orifice` vs. `cecal_appendiceal_folds`).

### 5.3 Concept Prediction Fidelity & Training Convergence

| Clinical Concept | Held-Out Test MAE ($[0, 1]$) | Diagnostic Interpretation | 
| ----- | ----- | ----- | 
| `z_line_junction_anatomy` | **0.0416** | Strongest alignment; reliably identifies gastroesophageal junction frames | 
| `mucosal_edge_irregularity` | **0.0803** | Directly reflects Sobel-Guided Edge Attention (`SGEA`) features | 
| `blue_dye_presence` | **0.0953** | Cleanly isolates chromoendoscopy-dyed classes | 
| `ulceration_or_bleeding` | **0.1015** | Reliable estimation of mucosal breaks and friability | 
| `normal_mucosa_appearance` | **0.1209** | Well-calibrated healthy mucosa baseline | 
| `polypoid_elevation` | **0.1226** | Separates lifted polyps from flat resection margins | 
| `mucosal_erythema_redness` | **0.1668** | Highest MAE due to endoscopic illumination and redness variance across organs | 

## 6. Dual-Level Explainability (XAI)

On any endoscopic frame, `SGEA-CBM` simultaneously delivers **where** the model looks and **what** clinical evidence drives its output:

1. **Post-Hoc Spatial Attribution (`Grad-CAM++` + `LFEM`):** Computes first-order approximate Grad-CAM++ activations over the final $7 \times 7$ convolutional feature grid, suppresses low-information background regions via adaptive Shannon entropy thresholding (`LFEM`), and renders both a mucosal overlay (`outputs/sgea_cbm_gradcam_overlay.png`) and a 3D surface topography (`figures/08_3d_gradcam_surface.png`).

2. **Ante-Hoc Clinical Concept Audit:** On `test_images/esophagitis.jpg`, `SGEA-CBM` outputs a low-confidence `ulcerative-colitis` prediction (`43.93%`) driven by high `Ulceration Or Bleeding` (`0.92`) and `Mucosal Erythema Redness` (`0.81`). Crucially, its concept bottleneck simultaneously flags `Z Line Junction Anatomy = 0.73` — an esophageal landmark rather than the colon — enabling immediate clinical audit and correction.

## 7. Repository Structure

```
IDEAS TIH Project/
├── GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb         # Complete reproducible training, benchmarking & Dual-XAI notebook
├── README.md                                    # Project documentation & experimental summary
├── requirements.txt                             # Pinned Python / TensorFlow 2.10.1 dependencies
├── .gitignore                                   # Excludes heavy Kvasir-v2 raw images & .h5 weight binaries
├── LICENSE                                      # MIT License
├── dataset/
│   └── README.md                                # Kvasir-v2 download & folder placement instructions
├── models/
│   └── README.md                                # Checkpoint layout & weight-loading documentation
├── test_images/
│   └── esophagitis.jpg                          # Sample endoscopic frame for single-image XAI demo
├── outputs/
│   ├── cached_predictions.npz                   # Cached val/test predictions & concept scores (zero re-run)
│   └── sgea_cbm_gradcam_overlay.png             # Final Grad-CAM++ + LFEM spatial overlay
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

## 8. Quick Start & Reproducibility

### 1. Clone & Install Dependencies

```
git clone https://github.com/rupamnag/IDEAS-TIH-GI-Anomaly-SGEA-CBM.git
cd IDEAS-TIH-GI-Anomaly-SGEA-CBM
pip install -r requirements.txt

```

### 2. Prepare Kvasir-v2 Dataset

Download the official **Kvasir-v2** dataset (`8,000` frames across `8` classes) from [Simula Datasets](https://datasets.simula.no/kvasir/) and extract the `8` class folders under `dataset/kvasir-dataset-v2/` (see [`dataset/README.md`](dataset/README.md)).

### 3. Run or Inspect the Notebook

```
jupyter notebook GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb

```

> **Zero-Re-Run Inspection:** All validation/test predictions, concept activations, and epoch-by-epoch training histories are cached in `outputs/cached_predictions.npz` and `reports/training_histories.json`, allowing immediate regeneration of metrics, confusion matrices, and plots without retraining.

## 9. References

1. **Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020).** *Concept Bottleneck Models.* Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, pp. 5338–5348. [arXiv:2007.04612](https://arxiv.org/abs/2007.04612)

2. **Pogorelov, K., Randel, K. R., Griwodz, C., Eskeland, S. L., de Lange, T., Johansen, D., Spampinato, C., Dang-Nguyen, D. T., Lux, M., Schmidt, P. T., Riegler, M., & Halvorsen, P. (2017).** *Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection.* Proceedings of the 8th ACM Multimedia Systems Conference (MMSys), pp. 164–169. [DOI:10.1145/3083187.3083212](https://doi.org/10.1145/3083187.3083212)

3. **Tan, M., & Le, Q. V. (2019).** *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97, pp. 6105–6114. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)

4. **Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018).** *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks.* IEEE Winter Conference on Applications of Computer Vision (WACV), pp. 839–847. [arXiv:1710.11063](https://arxiv.org/abs/1710.11063)

5. **Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* Proceedings of the IEEE International Conference on Computer Vision (ICCV), pp. 618–626. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)

6. **Sobel, I., & Feldman, G. (1968).** *A* $3 \times 3$ *Isotropic Gradient Operator for Image Processing.* Stanford Artificial Intelligence Project (SAIL).

7. **Shannon, C. E. (1948).** *A Mathematical Theory of Communication.* Bell System Technical Journal, 27(3), pp. 379–423.

## Citation

```
@misc{nag2026sgeacbm,
  author       = {Rupam Nag},
  title        = {SGEA-CBM: Sobel-Guided Edge Attention Concept Bottleneck Models for Intervenable and Dual-Explainable Gastrointestinal Endoscopy Classification},
  year         = {2026},
  howpublished = {Autumn Internship Project, IDEAS -- Technology Innovation Hub (TIH) at Indian Statistical Institute (ISI), Kolkata},
  url          = {https://github.com/rupamnag/IDEAS-TIH-GI-Anomaly-SGEA-CBM}
}

```

## Acknowledgements & License

This work was carried out during the **10-Week Autumn Internship Programme on Data Science** at **IDEAS — Technology Innovation Hub (TIH) at ISI Kolkata**. Sincere thanks to **Aditya Shankar Pal** for suggesting the Concept Bottleneck Model methodology and providing research guidance, and to the **IDEAS-TIH Programme Office** for hosting the internship. Released under the [MIT License](LICENSE).