# PathVista

**PathVista Integrates Cellular Foundation Models with Multiscale Histopathology for Colorectal Cancer Prognosis and Molecular Stratification**

PathVista is a multiscale computational pathology framework that combines **cell-level** and **tissue-level** features from routine hematoxylin and eosin (H&E) whole-slide images (WSIs) for prognosis, molecular prediction, and tumor subtyping.

It includes **CellSwAV**, a self-supervised cellular foundation model pretrained on more than **160 million cells** from colon cancer slides.

> For research use only. Not for clinical decisions.

## Contents

- [What is in this repository](#what-is-in-this-repository)
- [Quick start](#quick-start)
- [Method](#method)
- [Study cohorts](#study-cohorts)
- [Results](#results)
- [Data availability](#data-availability)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## What is in this repository

This release contains the inference code and the pretrained weights for CellSwAV and the PathVista slide-level model.

```text
PathVista/
├── README.md
├── LICENSE
└── inference/
    ├── README.md            # detailed input formats and options
    ├── requirements.txt
    ├── create_dict.py       # step 1: build one input file per slide
    ├── inference.py         # step 2: score slides
    ├── models/
    │   ├── pathvista.py     # PathVista slide-level model
    │   └── resnet50.py      # CellSwAV encoder
    └── weights/             # stored with Git LFS
        ├── cellswav.pth
        └── pathvista.pth
```

## Quick start

Requirements: Python 3.10, the OpenSlide library, and preferably a CUDA GPU (CPU works but is slow).

```bash
git lfs install
git clone https://github.com/AI4Path-Lab/PathVista.git
cd PathVista/inference
pip install -r requirements.txt
```

You need three inputs per slide:

| Input | Made with |
|---|---|
| H&E slide scanned at 40× | Any scanner format that OpenSlide can read |
| Cell detections | CellViT or CellViT++ |
| Patch features | TRIDENT with the `uni_v2` encoder, 20×, 256 px, no overlap |

Then run:

```bash
# Step 1: embed cells with CellSwAV and build one input file per slide
python create_dict.py --slides slides/ --cells cellvit/ \
    --patch-features trident/20x_256px_0px_overlap/features_uni_v2/ \
    --weights weights/cellswav.pth --out dicts/

# Step 2: score slides with PathVista
python inference.py --dicts dicts/ --weights weights/pathvista.pth --out predictions.csv
```

`predictions.csv` contains one row per slide with the columns `slide`, `patches`, `probability`, and `prediction` (threshold 0.5). See [`inference/README.md`](inference/README.md) for file naming, patient-level averaging, and attention maps.

## Method

**CellSwAV**

- Nuclei are detected with CellViT++ at 40× (0.25 µm/pixel).
- A fixed 64 × 64-pixel window (16 × 16 µm) is centered on each nucleus, without masking or tight cropping.
- A ResNet-50 is trained from random initialization with SwAV, using 2 global and 6 local views per cell.
- The encoder is truncated after `layer3` (8.5 million parameters) and gives a 1,024-dimensional embedding per cell.
- Pretraining used 160,234,871 unlabeled cells from 250 slides of the CALGB 89803 trial. These patients were excluded from downstream model development and evaluation.

**PathVista**

1. **Cell stream:** CellSwAV embeddings are aggregated by a transformer whose attention is biased by the distance between cells.
2. **Tissue stream:** frozen UNI2-h (`uni_v2`) features are extracted from tissue patches.
3. **Fusion:** the two streams are combined with bilinear outer-product fusion.
4. **Slide-level prediction:** attention-based multiple instance learning pools the fused patches into one prediction per slide.

Both encoders stay frozen. The downstream components are trained separately for each task.

## Study cohorts

The study included **4,112 patients**: 2,013 with colorectal, 1,147 with lung, and 952 with breast cancer. Of these, 212 patients (250 slides) were used only for CellSwAV pretraining, and the remaining 3,900 were used for downstream model development and evaluation. The number analyzed depends on the task, as shown in the second table.

| Cohort | Patients |
|---|---:|
| Alliance (CALGB 89803; 212 pretraining + 422 downstream) | 634 |
| SURGEN (422 SR386 + 398 SR1482) | 820 |
| TCGA-CRC (413 COAD + 146 READ) | 559 |
| Wake Forest invasive lung adenocarcinoma (ILA) | 189 |
| TCGA-NSCLC | 958 |
| TCGA-BRCA | 952 |

| Cohort | Task | Patients analyzed | Evaluation |
|---|---|---:|---|
| Alliance | Five-year OS, DFS, RFS | 422 | Development, five-fold cross-validation |
| TCGA-CRC | OS and DSS | 559 | External validation |
| TCGA-COAD | OS and DSS | 413 | External validation |
| TCGA-COAD, stage III | OS and DSS | 124 | External subgroup validation |
| SURGEN (SR386) | OS and DSS | 422 | External validation |
| TCGA-CRC | Five-year cancer-specific survival (binary) | 112 | External validation |
| TCGA-COAD | Five-year cancer-specific survival (binary) | 86 | External validation |
| SURGEN (SR386) | Five-year cancer-specific survival (binary) | 357 | External validation |
| TCGA-CRC | MSI status | 454 | Five-fold cross-validation |
| SURGEN (SR1482) | *BRAF* mutation | 334 | Five-fold cross-validation |
| SURGEN (SR1482) | *KRAS* mutation | 398 | Five-fold cross-validation |
| ILA | Five-year recurrence | 189 | Five-fold cross-validation |
| TCGA-NSCLC | LUAD vs. LUSC | 958 | Five-fold cross-validation |
| TCGA-BRCA | IDC vs. ILC | 952 | Five-fold cross-validation |

OS, overall survival; DFS, disease-free survival; RFS, recurrence-free survival; DSS, disease-specific survival. A separate set of 689 HEST-1K samples was used only for biological interpretation.

## Results

### Colorectal cancer survival

Hazard ratios are from multivariable Cox models using the continuous PathVista score, per one-unit increase in predicted probability.

| Cohort | Endpoint | Hazard ratio | 95% CI |
|---|---|---:|---:|
| Alliance | OS | 6.65 | 3.53–12.51 |
| Alliance | DFS | 3.15 | 1.82–5.45 |
| Alliance | RFS | 3.04 | 1.76–5.26 |
| TCGA-CRC (external) | OS | 2.95 | 1.59–5.49 |
| SURGEN (external) | OS | 5.02 | 2.84–8.90 |

Alliance models were adjusted for 12 clinicopathologic variables. External models were adjusted for age, sex, and stage.

| Cohort | C-index, OS (95% CI) | C-index, DSS (95% CI) |
|---|---:|---:|
| Alliance (cross-validation) | 0.667 (0.612–0.717) | – |
| TCGA-CRC (external) | 0.619 (0.559–0.675) | 0.677 (0.610–0.744) |
| TCGA-COAD (external) | 0.649 (0.585–0.711) | 0.695 (0.623–0.760) |
| TCGA-COAD, stage III (external) | 0.679 (0.556–0.784) | 0.709 (0.587–0.821) |
| SURGEN (external) | 0.628 (0.580–0.672) | 0.683 (0.627–0.739) |

The external cohorts were scored with the locked Alliance-trained model, without retraining or fine-tuning.

### Molecular prediction

Mean ± SD over five folds.

| Task | AUC | Balanced accuracy (%) |
|---|---:|---:|
| MSI | 0.914 ± 0.032 | 80.70 ± 4.97 |
| *BRAF* | 0.826 ± 0.059 | 77.83 ± 7.12 |
| *KRAS* | 0.609 ± 0.026 | 59.10 ± 3.77 |

### Lung and breast cancer

CellSwAV was used as a frozen encoder, without lung- or breast-specific pretraining. Values are five-fold means.

| Task | AUC | Balanced accuracy |
|---|---:|---:|
| ILA five-year recurrence | 0.710 | 0.643 |
| NSCLC subtyping | 0.983 | 0.941 |
| BRCA subtyping | 0.956 | 0.931 |

### CellSwAV benchmarks

Linear classifiers on frozen features. Each cell shows weighted F1 / AUROC for cell-type datasets and F1 / AUROC for mitosis datasets.

| Dataset | CellSwAV (8.5M) | ResNet50, ImageNet (8.5M) | CytoFormer (681M) |
|---|---:|---:|---:|
| CoNSeP | 0.823 / 0.951 | 0.765 / 0.923 | 0.826 / 0.953 |
| MoNuSAC | 0.942 / 0.979 | 0.921 / 0.963 | 0.946 / 0.991 |
| PanNuke | 0.746 / 0.932 | 0.713 / 0.917 | 0.754 / 0.937 |
| OMG-Octo | 0.749 / 0.743 | 0.693 / 0.682 | 0.738 / 0.721 |
| AMi-Br | 0.781 / 0.828 | 0.747 / 0.772 | 0.783 / 0.815 |
| TCGA mitosis | 0.805 / 0.836 | 0.781 / 0.826 | 0.800 / 0.826 |
| MIDOG25 | 0.818 / 0.839 | 0.798 / 0.783 | 0.819 / 0.820 |

Results for all baselines, including CTransPath, Virchow, UNI2-h, and the slide-level methods, are in the manuscript and its supplementary tables.

### Biological interpretation

CellSwAV prototypes were annotated with pathway programs using paired H&E and spatial transcriptomics from HEST-1K. In TCGA-COAD, eight of ten pathway signatures had the same direction of association with outcome and with the PathVista score, but no individual association was significant after multiple-testing correction. These analyses are exploratory.

## Data availability

- **TCGA:** [GDC Data Portal](https://portal.gdc.cancer.gov/)
- **SURGEN:** [BioImage Archive, S-BIAD1285](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1285)
- **TCGA molecular labels:** [DeepHistology](https://github.com/jnkather/DeepHistology)
- **CALGB 89803:** available on request from the Alliance for Clinical Trials in Oncology (Datasharing@alliancenctn.org)

Clinical trial data cannot be redistributed through this repository.

## Citation

```bibtex
@article{pathvista2026,
  title  = {PathVista Integrates Cellular Foundation Models with Multiscale Histopathology for Colorectal Cancer Prognosis and Molecular Stratification},
  author = {Sajjad, Usama and Akbar, Abdul Rehman and Wang, Tianyang and Frankel, Wendy L. and Gurcan, Metin N. and Chen, Wei and Niazi, Muhammad Khalid Khan},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

PathVista is released under the [Creative Commons Attribution-NonCommercial 4.0 International license](LICENSE) (CC BY-NC 4.0). For commercial use, please contact the copyright holder. `inference/models/resnet50.py` is adapted from [SwAV](https://github.com/facebookresearch/swav) and stays under the SwAV license.

## Contact

**Usama Sajjad**, Department of Pathology, The Ohio State University Wexner Medical Center, Columbus, Ohio, USA
Usama.Sajjad@osumc.edu
