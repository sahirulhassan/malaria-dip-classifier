# COURSE PROJECT PROPOSAL

**Course:** Digital Image Processing (CS457) — 3+1 Credit Hours  
**Project Title:** AUTOMATED MALARIA PARASITE DETECTION AND CLASSIFICATION IN BLOOD SMEAR MICROSCOPY IMAGES  
**Course Instructor:** Dr. Muhammad Wasim  
**Institution:** Department of Computer Science, Usman Institute of Technology, Karachi (Fall 2026)

**Submitted By:**
- **SAHIR UL HASSAN** — `23FA-021-CS`
- **JAVARIA OWAIS** — `23FA-017-CS`
- **KAINAT IQBAL** — `23FA-023-CS`
- **ZUNAIRA MANZOOR** — `23FA-030-CS`

---

### 1. Introduction
Malaria remains a life-threatening infectious disease where accurate and timely diagnosis is critical for effective treatment. Manual microscopic examination of Giemsa-stained thin blood smears is the clinical gold standard, yet it is labor-intensive, slow, and prone to human fatigue and inter-observer variability. This project proposes an automated Digital Image Processing (DIP) and Machine Learning (ML) pipeline to detect and classify malaria-infected red blood cells from microscopy images.

The system will use the provided `Dataset2.zip` (NIH Malaria Cell Images dataset), which consists of 1,000 labeled thin blood-smear cell images evenly balanced between 500 Parasitized and 500 Uninfected samples (evaluated using an 80/20 train-test split and 5-fold cross-validation).

Our proposed pipeline comprises five stages:
1. **Preprocessing:** Resolution standardization, median/Gaussian denoising, and local contrast enhancement (CLAHE) within the cell foreground mask.
2. **Color-Space Segmentation:** Converting RGB images to Green, HSV, and CIE L\*a\*b\* channels paired with a Morphological Black-Hat transform to isolate dark purple-stained parasite chromatin regardless of slide tint.
3. **Morphological Processing:** Applying opening/closing, hole filling, and connected-component filtering to remove staining noise.
4. **Feature Extraction:** Computing parasite-to-cell area ratio, blob count, shape descriptors, and color/texture (GLCM/LBP) statistics.
5. **Classification & Evaluation:** Training classical ML models (SVM, Random Forest, k-NN) alongside an optional lightweight CNN benchmark, reported with Confusion Matrices, Accuracy, Precision, Recall, and F1-Score.

The project will be implemented in **Python** (`OpenCV`, `scikit-image`, `NumPy`, `scikit-learn`, `Matplotlib`) with a lightweight `Streamlit` interactive demo interface, and will deliver visual parasite overlays, quantitative evaluation metrics, and the final report.

---

### 2. Sample Images
*Embedded in the DOCX submission (`2 Parasitized` and `2 Uninfected` cell samples extracted from `Dataset2.zip`).*
