# PathVista

**Integrating Cellular Foundation Models with Multiscale Histopathology for Colorectal Cancer Prognosis and Molecular Stratification**

PathVista is a multiscale computational pathology framework that integrates **cell-level representations** with **tissue-level histopathology features** for outcome prediction, molecular characterization, and tumor classification from routine hematoxylin and eosin (H&E) whole-slide images (WSIs).

At the core of PathVista is **CellSwAV**, a cellular foundation model pretrained using self-supervised learning on more than **160 million H&E-derived cells**. PathVista combines CellSwAV-derived cellular representations with broader tissue-context features to capture both fine-grained cellular morphology and tissue architecture.

---

## Overview

Conventional pathology foundation models primarily represent histology at the patch level. While these representations effectively capture tissue architecture, patch-level aggregation may obscure fine-grained cellular morphology and local spatial interactions within the tumor microenvironment.

PathVista addresses this limitation through a dual-stream framework:

- **Cellular stream:** CellSwAV extracts representations from individual detected cells.
- **Tissue stream:** A pretrained pathology foundation model extracts patch-level tissue representations.
- **Spatial cellular aggregation:** Cell embeddings within each tissue patch are aggregated using a spatially aware transformer.
- **Multiscale fusion:** Cellular and tissue features are combined into a unified patch representation.
- **Slide-level prediction:** Fused patch representations are aggregated using attention-based multiple instance learning (MIL).

The resulting representation can be adapted to multiple prognostic and molecular prediction tasks.

---

## CellSwAV

**CellSwAV** is a self-supervised cellular foundation model designed to learn a morphological representation of individual cells directly from H&E images without requiring manual cell-type annotations.

### Pretraining

- More than **160 million cells**
- Individual cell-centered H&E image crops
- Self-supervised **SwAV** training
- ResNet-50 backbone
- Prototype-based representation learning
- No manual cell-type labels required during pretraining

The pretrained CellSwAV encoder is subsequently used to generate cell-level embeddings for downstream PathVista tasks.

---

## PathVista Architecture

The overall PathVista workflow consists of:

```text
Whole-Slide Image
       │
       ├───────────────┐
       │               │
       ▼               ▼
 Cell Detection    Tissue Patches
       │               │
       ▼               ▼
 CellSwAV         Pathology Foundation
 Embeddings       Model Features
       │               │
       ▼               │
Spatially Aware        │
Cell Aggregation       │
       │               │
       └───────┬───────┘
               ▼
        Multiscale Fusion
               │
               ▼
       Attention-based MIL
               │
               ▼
        Slide-level Output
               │
     ┌─────────┼──────────┐
     ▼         ▼          ▼
  Survival   Molecular   Tumor
 Prediction  Prediction  Subtyping
```

---

## Evaluated Tasks

PathVista was evaluated across multiple clinically relevant histopathology tasks.

### Colorectal Cancer Prognosis

- Overall Survival (**OS**)
- Disease-Free Survival (**DFS**)
- Recurrence-Free Survival (**RFS**)

External survival evaluation was performed using independent **TCGA-COAD** and **SURGEN** cohorts with locked models trained on the Alliance cohort.

### Molecular Prediction

PathVista was evaluated for prediction of:

- **Microsatellite instability (MSI)**
- **BRAF mutation**
- **KRAS mutation**

directly from routine H&E WSIs.

### Cross-Organ Evaluation

Transferability of CRC-pretrained cellular representations was additionally evaluated on:

- Lung cancer recurrence prediction
- NSCLC tumor subtyping
- Breast cancer tumor subtyping

---

## Study Scale

The complete study included:

- **4,667 patients**
- **6 clinical cohorts**
- **3 organ systems**
- More than **160 million cells** for CellSwAV pretraining

The clinical evaluation included colorectal, lung, and breast cancer cohorts.

An additional subset of the **HEST-1K spatial transcriptomics dataset** was used for biological interpretation of the cellular representations.

---

## Key Results

PathVista demonstrated strong performance across prognostic and molecular tasks.

### Colorectal Cancer Survival

The PathVista risk score remained independently associated with clinical outcomes after adjustment for evaluated clinicopathologic variables:

| Endpoint | Hazard Ratio | 95% CI |
|---|---:|---:|
| Overall Survival | **6.65** | 3.53–12.51 |
| Disease-Free Survival | **3.15** | 1.82–5.45 |
| Recurrence-Free Survival | **3.04** | 1.76–5.26 |

External validation demonstrated prognostic stratification without retraining:

| Cohort | Endpoint | Hazard Ratio |
|---|---|---:|
| TCGA-COAD | OS | **5.25** |
| SURGEN | OS | **2.89** |

### Molecular Prediction

PathVista achieved strong performance for molecular prediction from routine H&E images, including:

- **MSI:** AUC ≈ **0.91**
- **BRAF:** strong balanced classification performance
- **KRAS:** modest but balanced predictive performance

---

## Biological Interpretation

PathVista was also investigated for biological interpretability through cellular attention patterns and spatial transcriptomics.

CellSwAV prototypes were associated with pathway-level transcriptional programs using paired H&E and spatial transcriptomics data from **HEST-1K**.

PathVista-derived risk groups demonstrated associations with several tumor and microenvironmental programs, including:

- TGF-β response
- IFN-γ response
- Activated dendritic cells
- Macrophage regulation
- Wound healing
- Proliferation
- Homologous recombination defects
- Stemness
- CD8 T-cell signatures
- Wnt/β-catenin signaling

Attention-based analyses were additionally used to investigate cellular phenotypes associated with model predictions.

---

## Baseline Models

PathVista was compared against established WSI-based deep-learning and multiple-instance-learning approaches, including:

- ABMIL
- TransMIL
- CLAM-SB
- CLAM-MB
- RRT-MIL
- FR-MIL
- MHIM-MIL

Baseline models used the same tissue-level foundation-model representations to enable comparison with the additional cellular information introduced by PathVista.

---

## Repository Structure

The final repository will include components for:

```text
PathVista/
│
├── cell_detection/           # Cell extraction and coordinate processing
├── cellswav/                 # CellSwAV feature extraction
├── feature_extraction/       # Tissue and cellular feature extraction
├── models/                   # PathVista and baseline models
├── survival/                 # Survival prediction experiments
├── molecular_prediction/     # MSI, BRAF, and KRAS experiments
├── interpretation/           # Attention and biological analyses
├── configs/                  # Experiment configurations
├── scripts/                  # Training and evaluation scripts
└── README.md
```

The exact structure may change with the public code release.

---

## Data Availability

Several datasets used in this study are publicly available or can be requested from the respective data providers.

Public datasets include data from:

- The Cancer Genome Atlas (**TCGA**)
- **SURGEN**
- **HEST-1K**

Data from the Alliance/CALGB clinical trial are subject to the data-sharing policies of the Alliance for Clinical Trials in Oncology.

Due to patient privacy, licensing requirements, and institutional data-use agreements, some clinical data cannot be redistributed directly through this repository.

---

## Citation

If you use PathVista or CellSwAV in your work, please cite our manuscript.

```bibtex
@article{pathvista2026,
  title   = {PathVista Integrates Cellular Foundation Models with Multiscale Histopathology for Colorectal Cancer Prognosis and Molecular Stratification},
  author  = {Sajjad, Usama and Akbar, Abdul Rehman and Wang, Tianyang and Frankel, Wendy L. and Gurcan, Metin N. and Chen, Wei and Niazi, Muhammad Khalid Khan},
  year    = {2026},
  note    = {Manuscript}
}
```

The citation information will be updated following publication.

---

## Contact

For questions regarding this work, please contact:

**Usama Sajjad**  
Department of Pathology  
The Ohio State University Wexner Medical Center  
Columbus, Ohio, USA  

**Email:** Usama.Sajjad@osumc.edu

---

## Code Availability
> **The PathVista source code is currently being prepared for public release. The complete code, configuration files, and instructions for reproducing the experiments will be made available in this repository following publication of the manuscript.**
> 
## License

PathVista is licensed under the Creative Commons
Attribution-NonCommercial 4.0 International
(CC BY-NC 4.0) license.

For commercial use, please contact the copyright holder
to obtain separate permission.

See the LICENSE file for details.



Please **watch or star this repository** for updates.
