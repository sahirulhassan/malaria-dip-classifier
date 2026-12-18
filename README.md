# Automated Malaria Parasite Detection & Classification in Blood Smear Microscopy

**CS457 — Digital Image Processing (Fall 2026) | Usman Institute of Technology**  
**Team:** Sahir Ul Hassan (`23FA-021-CS`), Javaria Owais (`23FA-017-CS`), Kainat Iqbal (`23FA-023-CS`), Zunaira Manzoor (`23FA-030-CS`)

---

## Overview

This project implements and benchmarks two complementary paradigms for detecting *Plasmodium* malaria parasites in Giemsa-stained thin blood-smear microscopy images (`Dataset2.zip`, $N = 1{,}000$: 500 *Parasitized*, 500 *Uninfected*, stratified 80/20 split):

1. **Stain-Invariant Classical DIP + Classical ML:**
   - **Preprocessing:** Foreground cell masking (`rgb > 5`), hole filling, 3 px disk erosion (to strip dark boundary halos), $3 \times 3$ median denoising, and CLAHE on the CIE $L^*$ channel.
   - **Segmentation:** Green-channel Morphological Black-Hat (`closing(G) - G`) combined with relative CIE $L^*a^*b^*$ $a^*$ magenta shift and robust per-cell MAD thresholding.
   - **Feature Extraction:** 22 handcrafted morphological, color, Black-Hat contrast, GLCM, and LBP texture features validated via Pydantic v2 (`CellFeatures`).
   - **Classifiers:** Pure Rule-Based DIP, k-NN ($k=5$), Random Forest, and SVM (RBF).
2. **Fine-Tuned CNN Benchmark (`MobileNetV2` + `Grad-CAM`):**
   - Pretrained `MobileNetV2` fine-tuned at $128 \times 128$ resolution on the exact same 800/200 split, paired with `Grad-CAM` visual explanations on the final convolutional block.

---

## System Architecture

```mermaid
flowchart LR
    A["Dataset2.zip\n(1,000 RGB Cells)"] --> B["Stratified 80/20 Split\n(seed = 42)"]
    B --> C["Classical DIP Branch\nMask + CLAHE + Black-Hat"]
    C --> D["22 Handcrafted Features\nMorphology · Color · GLCM · LBP"]
    D --> E["Classical Classifiers\nRule-Based · k-NN · RF · SVM"]
    B --> F["Deep Learning Branch\nResize 128x128 + Augment"]
    F --> G["MobileNetV2 Fine-Tuned\n+ Grad-CAM"]
    E --> H["Benchmark Report &\nStreamlit Workbench"]
    G --> H
```

### Stain-Invariant DIP Segmentation Pipeline

```mermaid
flowchart TD
    I["Input Cell RGB"] --> M["Foreground Mask (rgb > 5)\n+ Fill Holes + 3px Disk Erosion"]
    I --> MED["3x3 Median Filter"]
    MED --> G["Green Channel (G)\n(Purple Stain Absorbs Green)"]
    MED --> LAB["CIE L*a*b* (a* Channel)\n(Green-to-Magenta Axis)"]
    G --> BH["Morphological Black-Hat\nclosing(G, 15x15) - G"]
    BH --> SCORE["Combined Spot Score\n0.65*BH + 0.35*G_drop + 0.50*a_shift"]
    LAB --> SCORE
    M --> SCORE
    SCORE --> TH["Per-Cell Adaptive MAD Threshold\n+ Opening + Remove Blobs < 12 px"]
    TH --> OUT["Parasite Mask + Crimson Contour\n& 22 Quantitative Features"]
```

---

## Benchmark Results (Holdout Test Set, $N = 200$)

| Method | Paradigm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based DIP (Black-Hat + Area)** | Pure DIP | 95.0% | 93.3% | **97.0%** | 95.1% | 0.967 | — |
| **Classical DIP + k-NN ($k=5$)** | Classical ML | **97.5%** | 98.0% | **97.0%** | **97.5%** | 0.978 | **98.0%** |
| **Classical DIP + Random Forest** | Classical ML | 96.5% | 96.0% | **97.0%** | 96.5% | 0.994 | 97.1% |
| **Classical DIP + SVM (RBF)** | Classical ML | **97.5%** | 98.0% | **97.0%** | **97.5%** | **0.995** | 97.8% |
| **MobileNetV2 (Fine-Tuned)** | Deep Learning | **98.0%** | **100.0%** | 96.0% | **98.0%** | **0.999** | — |

### Visual Results

![6-Stage DIP and Grad-CAM Pipeline Montage](results/figures/pipeline_montage.png)

| Confusion Matrices (DIP+SVM vs. MobileNetV2) | ROC Curve Comparison |
| :---: | :---: |
| ![Confusion Matrices](results/figures/confusion_matrices.png) | ![ROC Curves](results/figures/roc_curves.png) |

![Top Handcrafted DIP Features](results/figures/feature_importance.png)

---

## Viva & Study Resources (`learning/`)

A complete study kit is included in [`learning/`](learning/) to help every team member understand, explain, and defend the project during the viva:
- [`01_dip_pipeline_explained.md`](learning/01_dip_pipeline_explained.md) — Plain-English + math intuition for every DIP step (Black-Hat, CLAHE, L\*a\*b\*, MAD, GLCM, LBP).
- [`02_ml_and_mobilenetv2_explained.md`](learning/02_ml_and_mobilenetv2_explained.md) — Classical ML vs. MobileNetV2 + Grad-CAM and clinical recall/precision trade-offs.
- [`03_viva_qa_cheatsheet.md`](learning/03_viva_qa_cheatsheet.md) — 20 likely instructor questions with crisp answers and exact file pointers.
- [`04_team_presentation_script.md`](learning/04_team_presentation_script.md) — 4-person demo & presentation script.

---

## Quickstart (`uv`)

```bash
# 1. Install dependencies
uv sync

# 2. Launch the interactive Streamlit workstation
uv run streamlit run app.py
```

### Reproduce Training, Benchmarks & 300 DPI Poster Figures

```bash
uv run python -m malaria_dip.train_classical
uv run python -m malaria_dip.train_cnn
uv run python -m malaria_dip.generate_plots
```

### Code Quality & Tests

```bash
uv run ruff check .
uv run ty check
uv run pytest
```
