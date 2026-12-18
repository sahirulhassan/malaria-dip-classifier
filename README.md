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

## Benchmark Results (Holdout Test Set, $N = 200$)

| Method | Paradigm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based DIP (Black-Hat + Area)** | Pure DIP | 96.0% | 95.1% | 97.0% | 96.0% | 0.971 | — |
| **Classical DIP + k-NN ($k=5$)** | Classical ML | 96.5% | 96.0% | 97.0% | 96.5% | 0.983 | 97.5% |
| **Classical DIP + Random Forest** | Classical ML | **97.0%** | 97.0% | 97.0% | **97.0%** | **0.996** | 97.4% |
| **Classical DIP + SVM (RBF)** | Classical ML | 96.5% | 95.1% | **98.0%** | 96.6% | 0.995 | **97.6%** |
| **MobileNetV2 (Fine-Tuned)** | Deep Learning | **98.0%** | **100.0%** | 96.0% | **98.0%** | **0.999** | — |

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

---

## Repository Structure

```text
Project/
├── Dataset/Dataset2.zip                      # 1,000 labeled RBC images
├── Proposal/                                 # Official UIT course project proposal
├── Templates/                                # Official UIT proposal & poster templates
├── design/                                   # Stitch UI mockups (HTML + PNG)
├── models/                                   # Trained classical bundle & MobileNetV2 weights
├── results/
│   ├── benchmark_report.json                 # Unified Pydantic benchmark report
│   ├── features.csv                          # Extracted 22-feature dataset table
│   └── figures/                              # 300 DPI figures for report & poster
├── src/malaria_dip/                          # Modular DIP, feature, ML, and Grad-CAM package
├── tests/                                    # Pytest suite
├── app.py                                    # Streamlit Microscopy Workbench
└── pyproject.toml
```
