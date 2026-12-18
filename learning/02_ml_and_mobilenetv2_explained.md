# 02. Classical ML vs. Fine-Tuned MobileNetV2 & Grad-CAM

This guide explains **how classification works** in [`train_classical.py`](../src/malaria_dip/train_classical.py), [`train_cnn.py`](../src/malaria_dip/train_cnn.py), and [`gradcam.py`](../src/malaria_dip/gradcam.py), and how to interpret our benchmark results.

---

## 1. The 5 Benchmarked Approaches

| Method | How It Decides | Holdout Accuracy | Strengths |
| :--- | :--- | :---: | :--- |
| **Rule-Based DIP** | `total_parasite_area > T_area` AND `blackhat_max > T_bh` (calibrated on train set only) | **95.0%** | Zero ML, 100% transparent math |
| **DIP + k-NN ($k=5$)** | Standardizes 22 features; votes using the 5 nearest training cells | **97.5%** | Non-parametric, intuitive |
| **DIP + Random Forest** | 300 decision trees voting on the 22 features | **96.5%** | Gives feature importance rankings |
| **DIP + SVM (RBF)** | Finds maximum-margin curved boundary in 22D standardized space | **97.5%** (**97.0% Recall**) | Matches MobileNetV2 within 0.5% using pure DIP features |
| **MobileNetV2 (CNN)** | End-to-end deep neural network on $128 \times 128$ RGB images | **98.0%** (**100.0% Precision**) | Highest overall accuracy, 0 false positives |

---

## 2. Why Classical DIP + ML Performed So Well (96.5%–97.0%)
Normally, classical DIP pipelines on raw malaria images score ~85–92%. Ours hit **97.5%** because:
1. **Cell masking + 3 px erosion** removed background border noise before any measurement.
2. **CLAHE + Morphological Black-Hat + MAD thresholding** normalized away slide-to-slide color variation.
3. The top 5 Random Forest features were all **domain-specific morphological & contrast signals** (`Infected Area Ratio`, `Largest Blob Area`, `Green Channel Max Drop`, `Total Parasite Area`, `Black-Hat Peak Contrast`).

---

## 3. What is MobileNetV2 & Why Did We Choose It?
- **MobileNetV2** is a compact Convolutional Neural Network (**2.23M total parameters**, **1.68M trainable** after replacing the classification head, compared to ~25.6M in ResNet50 and ~138M in VGG16).
- **Key Architectural Ideas:**
  1. **Depthwise Separable Convolutions:** Splits a heavy $3 \times 3$ convolution into a spatial filter per channel (*depthwise*) + a $1 \times 1$ channel mixer (*pointwise*), cutting compute ~8–9×.
  2. **Inverted Residuals & Linear Bottlenecks:** Expands channels internally for rich feature learning, then compresses back down with skip connections.
- **Why it fits this project:** With only 800 training images (median `130 × 127` px, spanning `46×52` to `217×229`), massive models like VGG16 overfit fast and crawl on CPU. MobileNetV2 generalizes cleanly, trains in ~3 minutes on CPU, and runs in milliseconds.
- **Transfer Learning Setup (`train_cnn.py`):**
  - Loaded ImageNet-pretrained weights (`MobileNet_V2_Weights.DEFAULT`).
  - Froze early generic edge/texture layers (`features[:14]`).
  - Fine-tuned the final semantic blocks (`features[14:]`) + a custom `Dropout(0.2) -> Linear(1280, 2)` head for 8 epochs using `AdamW` + cosine learning rate decay.

---

## 4. What is Grad-CAM? (`gradcam.py`)
Deep networks are often criticized as "black boxes." **Grad-CAM (Gradient-weighted Class Activation Mapping)** fixes that:
1. During a forward pass, we capture the spatial feature maps from MobileNetV2's last convolutional block (`features[-1]`).
2. We backpropagate the score for the **Parasitized** class (`logits[0, 1].backward()`) to see which feature channels pushed the prediction toward *Parasitized*.
3. Global-average-pooling those gradients gives channel weights $\alpha_k$; taking $\text{ReLU}(\sum_k \alpha_k A_k)$ produces a heatmap highlighting **the exact pixels inside the cell that triggered the diagnosis**.

---

## 5. Key Clinical Insight for Your Viva
Look at the two 2×2 Confusion Matrices (`results/figures/confusion_matrices.png`):
- **Classical DIP + SVM (RBF):** `TN=98, FP=2, FN=3, TP=97` $\rightarrow$ **97.0% Recall** and **98.0% Precision** (only 3 missed infections and 2 false positives).
- **MobileNetV2 (Fine-Tuned):** `TN=100, FP=0, FN=4, TP=96` $\rightarrow$ **100.0% Precision**. Zero false alarms on healthy cells.
- **Takeaway:** Classical DIP + SVM excels at **high-sensitivity screening**, while MobileNetV2 excels at **high-specificity confirmation**.
