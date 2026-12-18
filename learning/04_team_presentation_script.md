# 04. Team Presentation & Live Demo Script (4 Members)

**Total Time:** ~6–8 minutes (including live Streamlit demo)  
**App Command:** `uv run streamlit run app.py`

---

### Part 1: Problem, Dataset & Architecture — **Sahir Ul Hassan (`23FA-021-CS`)** (~1.5 min)
- **What to say:**
  - *"Manual microscopy for malaria is slow and error-prone. Using the provided `Dataset2.zip`—1,000 balanced thin blood-smear cells (500 Parasitized, 500 Uninfected)—we built an automated diagnostic workstation comparing Classical DIP + ML against a Fine-Tuned CNN."*
  - *"A key challenge we found in the dataset is slide-to-slide stain variation: some healthy cells are naturally darker purple-pink, so a simple global color threshold fails."*
  - Show the **Methodology** tab in Streamlit (`pipeline_montage.png`) to preview the end-to-end flow.

---

### Part 2: Classical DIP Segmentation & Feature Engineering — **Javaria Owais (`23FA-017-CS`)** (~2 min)
- **What to say:**
  - Switch to the **Cell Inspector** tab and click **Load Random Test Cell** (keep `Classical DIP + SVM (RBF)` selected).
  - Walk left-to-right across the **5-Stage DIP Pipeline Filmstrip**:
    1. **Original RGB:** Raw cell image.
    2. **Eroded Cell Mask:** Thresholded foreground eroded by 3 px to strip dark border halos.
    3. **Green / L\*a\*b\* Black-Hat:** *"Purple Giemsa stain absorbs green light, and Morphological Black-Hat (`closing - original`) cancels out uniform cell tint so only localized parasite spots light up."*
    4. **Binary Parasite Mask:** Per-cell adaptive MAD thresholding + small-object removal (`< 12 px`).
    5. **Parasite Contour Overlay:** Crimson outline drawn over detected parasites, with live **Blob Count**, **Infected Area Ratio**, and the **Quantitative Feature Readout** (Morphological, Color, GLCM/LBP Texture).

---

### Part 3: Deep Learning Benchmark (`MobileNetV2` + `Grad-CAM`) — **Kainat Iqbal (`23FA-023-CS`)** (~1.5 min)
- **What to say:**
  - On the same cell in **Cell Inspector**, switch the sidebar radio to **MobileNetV2 (Fine-Tuned) + Grad-CAM**.
  - *"To benchmark our classical DIP pipeline fairly on the exact same 80/20 split, we fine-tuned a lightweight MobileNetV2 (2.23M parameters) at 128×128 resolution."*
  - Point to Stage 5 (**MobileNetV2 Grad-CAM**): *"Grad-CAM hooks the final 4×4 convolutional block to show coarse cell-level regions driving the CNN's prediction, complementing our pixel-accurate classical DIP contours."*

---

### Part 4: Quantitative Benchmarks & Clinical Takeaway — **Zunaira Manzoor (`23FA-030-CS`)** (~1.5 min)
- **What to say:**
  - Switch to the **Model Benchmarks** tab.
  - Read the **Head-to-Head Table**:
    - Pure Rule-Based DIP: **95.0%**
    - DIP + k-NN: **97.5%** | DIP + SVM (RBF): **97.5%** | DIP + Random Forest: **96.5%**
    - MobileNetV2 (Fine-Tuned): **98.0%** (`AUC = 0.999`)
  - Point to the **Confusion Matrices & Feature Importance**:
    - *"Notice how close our interpretable DIP features get to a deep neural network: Classical DIP + SVM reaches **97.5% accuracy (97.0% recall)**, just 0.5% behind MobileNetV2's **98.0% accuracy (100.0% precision)**. And Random Forest confirms our DIP area and Green-drop features are doing the heavy lifting."*
