# ADR-001: Architecture for Automated Malaria Parasite Detection & Classification

**Status:** Accepted  
**Date:** 2026-12-18  
**Project:** CS457 Digital Image Processing — Fall 2026  
**Team:** Sahir Ul Hassan (`23FA-021-CS`), Javaria Owais (`23FA-017-CS`), Kainat Iqbal (`23FA-023-CS`), Zunaira Manzoor (`23FA-030-CS`)

---

## 1. Context
We are building an automated malaria parasite detection and classification system using `Dataset2.zip` (1,000 RGB thin blood-smear cell images: 500 *Parasitized*, 500 *Uninfected*, ~135×135 px on a `(0,0,0)` background) with finals approaching. The instructor approved **Python** and **ML**. Visual inspection of the dataset showed varying stain tint across slides, meaning naive global color thresholds cause false positives on darker uninfected cells.

---

## 2. Architectural Decisions

### Decision 1: Hybrid Classification & Benchmarking Strategy
- **Choice:** Implement **Classical DIP + Classical ML** (`SVM-RBF`, `Random Forest`, `k-NN`) as the primary interpretable pipeline, **benchmarked against** a lightweight **Transfer Learning CNN (`MobileNetV2` + `Grad-CAM`)**.
- **Rationale:**
  - Directly satisfies DIP course objectives (color-space transforms, morphological Black-Hat, connected-component analysis, GLCM/LBP texture).
  - Provides a quantitative comparison table (`DIP + Classical ML` vs. `MobileNetV2`) that is strong for both the viva and resume.

### Decision 2: Stain-Invariant Parasite Segmentation Pipeline
- **Choice:** Isolate the cell foreground mask (`rgb > 0`, eroded 3 px to strip edge halos) $\to$ Median filter + CLAHE $\to$ Green channel + CIE `L*a*b*` (`a*`) + **Morphological Black-Hat** (`closing - original`) $\to$ per-cell adaptive z-score thresholding $\to$ `bwareaopen`-style small-blob removal.
- **Rationale:** Cancels out slide-to-slide stain variations and isolates localized dark-purple chromatin dots reliably.

### Decision 3: Compute Strategy (Device-Agnostic CPU/GPU)
- **Choice:** Auto-detect CUDA GPU (`torch.device('cuda' if torch.cuda.is_available() else 'cpu')`) with **MobileNetV2** (`128×128` input, frozen-backbone feature extraction + lightweight fine-tuning).
- **Rationale:** With only 800 training images at `128×128`, classical DIP + ML finishes in **< 5 seconds on CPU**, and MobileNetV2 fine-tuning takes **~2–4 minutes on CPU** (or **~15 seconds on GPU**). No dedicated GPU is required, though CUDA is used automatically if present.

### Decision 4: Interactive Demo & Deliverables
- **Choice:** Modular Python repository (`src/`, `app.py`, `results/`) with a **Streamlit** web app (live DIP stage visualization + parasite contour overlay + Grad-CAM + model prediction) and auto-generated 300 DPI charts/montages for `Students Poster-UITU.docx`.
- **Rationale:** Easy to demo live during evaluation and directly feeds high-resolution figures into the UIT poster template.

---

## 3. Repository Structure
```text
Project/
├── Dataset/Dataset2.zip
├── Proposal/DIP_Project_Proposal_Malaria_Detection.{md,docx}
├── ADR-001-Malaria-Detection-Architecture.md
├── src/
│   ├── data_loader.py       # Load Dataset2.zip + stratified 80/20 split
│   ├── preprocess.py        # Cell masking, median filter, CLAHE
│   ├── segment.py           # Green/L*a*b* + Black-Hat parasite segmentation & overlays
│   ├── features.py          # Morphological, color, GLCM & LBP feature extraction
│   ├── train_classical.py   # 5-fold CV & test eval (SVM, Random Forest, k-NN)
│   ├── train_cnn.py         # MobileNetV2 fine-tuning + Grad-CAM (auto CUDA/CPU)
│   └── generate_plots.py    # 300 DPI confusion matrices, ROC, montages for poster
├── models/                  # Saved scalers, SVM/RF (.joblib), MobileNetV2 (.pt)
├── results/                 # Metrics JSON + high-res poster figures
├── app.py                   # Streamlit interactive demo
└── requirements.txt
```
