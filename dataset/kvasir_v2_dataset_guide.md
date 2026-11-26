<div align="center">

# Kvasir-v2 Endoscopic Dataset Guide

### *Dataset Taxonomy, Deterministic Splits, Border Diagnostics, and Weak Concept Supervision for SGEA-CBM*

<p align="center">
  <a href="https://datasets.simula.no/kvasir/"><img src="https://img.shields.io/badge/Source-Simula%20Kvasir--v2-16a34a?style=flat-square" alt="Kvasir-v2 Source" /></a>
  <img src="https://img.shields.io/badge/Total%20Frames-8%2C000%20RGB-1d4ed8?style=flat-square" alt="8,000 Frames" />
  <img src="https://img.shields.io/badge/Classes-8%20Balanced%20Categories-0f4c81?style=flat-square" alt="8 Classes" />
  <img src="https://img.shields.io/badge/Input%20Resolution-224x224x3-6d28d9?style=flat-square" alt="224x224x3" />
</p>

</div>

---

> **Repository Size Notice:** Raw endoscopic images (~2.3 GB) are excluded from Git tracking via `.gitignore` to keep the repository lightweight. Follow the [Setup Instructions](#4-download--directory-setup) below to place Kvasir-v2 locally before running `GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb`.

---

## 1. Dataset Overview & Visual Inspection

The **Kvasir-v2** dataset (*Pogorelov et al., ACM MMSys 2017*) consists of **8,000 clinically verified gastrointestinal (GI) endoscopic frames** captured inside the human GI tract at Vestre Viken Health Trust (Norway). The dataset is perfectly balanced across **8 diagnostic categories** (**1,000 images per class**), spanning normal anatomical landmarks, active pathologies, and polyp removal procedures.

<p align="center">
  <img src="../figures/01_class_distribution.png" alt="Kvasir-v2 Balanced Class Distribution" width="90%" />
  <br />
  <em>Figure 1: Perfectly balanced class distribution across all 8 Kvasir-v2 categories (1,000 endoscopic frames per class).</em>
</p>

<p align="center">
  <img src="../figures/02_sample_frames.png" alt="Representative Kvasir-v2 Endoscopic Frames" width="72%" />
  <br />
  <em>Figure 2: Representative endoscopic frames showing chromoendoscopy blue dye, polypoid elevation, mucosal erythema/ulceration, black endoscopic borders, and green scope-tracker overlays.</em>
</p>

---

## 2. Clinical Class Taxonomy (8 Classes)

| Class Index | Folder Name | Clinical Group | Frames | Key Endoscopic Visual Characteristics |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `dyed-lifted-polyps` | Polyp Removal | 1,000 | Raised polypoid lesion lifted via submucosal blue dye injection |
| `1` | `dyed-resection-margins` | Polyp Removal | 1,000 | Flat blue-dyed post-resection mucosal site assessed for residual tissue |
| `2` | `esophagitis` | Pathological Finding | 1,000 | Mucosal breaks, erythema, and inflammation at the gastroesophageal Z-line |
| `3` | `normal-cecum` | Anatomical Landmark | 1,000 | Healthy proximal large bowel showing appendiceal orifice and folds |
| `4` | `normal-pylorus` | Anatomical Landmark | 1,000 | Healthy circular muscular sphincter opening between stomach and duodenum |
| `5` | `normal-z-line` | Anatomical Landmark | 1,000 | Healthy squamocolumnar junction separating esophagus and stomach |
| `6` | `polyps` | Pathological Finding | 1,000 | Protruding mucosal growths (pedunculated or sessile) without dye |
| `7` | `ulcerative-colitis` | Pathological Finding | 1,000 | Diffuse mucosal redness, friability, bleeding, and ulceration in the colon |

---

## 3. Data Splitting & Concept Supervision Pipeline

All experiments use a fixed random seed (`SEED = 42`), batch size `32`, and `$224 \times 224 \times 3$` RGB resizing with EfficientNet preprocessing. The initial `70% / 30%` split is followed by a deterministic `50% / 50%` batch partition of the held-out subset into **Validation** (`37` batches) and **Held-Out Test** (`38` batches).

```mermaid
flowchart TD
    A["Kvasir-v2 Raw Dataset\n8,000 RGB Frames (8 x 1,000)"] --> B["Resize 224x224x3 +\nEfficientNet preprocess_input"]
    B --> C["Deterministic Split (SEED = 42)"]
    C --> D["Train Split\n5,600 Frames (175 Batches)"]
    C --> E["Validation Split\n1,184 Frames (37 Batches)"]
    C --> F["Held-Out Test Split\n1,216 Frames (38 Batches)"]
    D --> G["Tissue Masking\nmax(R, G, B) > 0.12"]
    E --> G
    F --> G
    G --> H["Image-Grounded Weak Concepts\n50% Pixel Cues + 50% Clinical Priors\n7 Concepts in [0, 1]"]
```

### Exact Partition Summary

| Split | Batch Count (`batch_size = 32`) | Exact Image Count | Share of Dataset | Role in Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| **Training (`train_ds`)** | 175 | **5,600** | 70.00% | Stage 1 transfer learning & Stage 2 fine-tuning with online augmentation |
| **Validation (`val_ds`)** | 37 | **1,184** | 14.80% | Checkpointing, baseline error auditing, border diagnostics & TTI tuning |
| **Held-Out Test (`test_ds`)** | 38 | **1,216** | 15.20% | Strictly isolated final evaluation, confusion matrices & concept MAE |
| **Total** | **250** | **8,000** | **100.00%** | — |

### Border Artifact Audit & Tissue Masking

Endoscopic frames in Kvasir-v2 contain black circular/octagonal framing and occasional green scope-tracker overlays in the lower-left corner (visible in Figure 2).
* **Border Audit (`161` Validation `esophagitis` Frames):** Correctly classified frames ($N = 111$) had a mean dark-border fraction of **`51.17%`** (overall brightness `0.4711`), while misclassified frames ($N = 50$) had **`51.43%`** (overall brightness `0.4727`), confirming that `esophagitis` $\rightarrow$ `normal-z-line` errors arise from mucosal ambiguity rather than dark border shortcuts.
* **Tissue-Masked Concept Extraction:** Before computing visual concept scores (`blue_dye_presence`, `mucosal_erythema_redness`, `mucosal_edge_irregularity`), dark border pixels are excluded via $\max(R, G, B) > 0.12$, and per-image visual cues are blended (`50% / 50%`) with class-level clinical priors (`CLASS_CONCEPT_PRIOR`) to construct the 7-concept weak supervision vector.

---

## 4. Download & Directory Setup

1. **Download the official dataset** from Simula Datasets:
   * Portal: [https://datasets.simula.no/kvasir/](https://datasets.simula.no/kvasir/)
   * Package: **Kvasir-v2** (`kvasir-dataset-v2.zip`, ~2.3 GB)
2. **Extract into `dataset/kvasir-dataset-v2/`** so the directory structure matches the exact layout expected by `GI_Anomaly_SGEA_CBM_IDEAS_TIH.ipynb`:

```text
dataset/
├── README.md
└── kvasir-dataset-v2/
    ├── dyed-lifted-polyps/         (1,000 .jpg images)
    ├── dyed-resection-margins/     (1,000 .jpg images)
    ├── esophagitis/                (1,000 .jpg images)
    ├── normal-cecum/               (1,000 .jpg images)
    ├── normal-pylorus/             (1,000 .jpg images)
    ├── normal-z-line/              (1,000 .jpg images)
    ├── polyps/                     (1,000 .jpg images)
    └── ulcerative-colitis/         (1,000 .jpg images)
```

3. **Verify locally (optional):** When Section 1–2 of the notebook runs, it automatically validates `dataset/kvasir-dataset-v2/` and prints:
   ```text
   Exact Image Counts -> Train: 5600 | Val: 1184 | Test: 1216 | Total: 8000
   ```

---

## 5. Dataset Citation

If you use the Kvasir-v2 dataset, please cite the original authors:

```bibtex
@inproceedings{pogorelov2017kvasir,
  title     = {Kvasir: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection},
  author    = {Pogorelov, Konstantin and Randel, Kristin Ranheim and Griwodz, Carsten and Eskeland, Sigrun Losada and de Lange, Thomas and Johansen, Dag and Spampinato, Concetto and Dang-Nguyen, Duc-Tien and Lux, Mathias and Schmidt, Peter Thelin and Riegler, Michael and Halvorsen, P{\aa}l},
  booktitle = {Proceedings of the 8th ACM Multimedia Systems Conference (MMSys)},
  pages     = {164--169},
  year      = {2017},
  doi       = {10.1145/3083187.3083212}
}
```