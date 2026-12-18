# 03. Viva Q&A Cheatsheet (20 Likely Questions)

Use this cheatsheet to prepare for Dr. Muhammad Wasim's viva/demonstration. Each answer includes the exact file where the logic lives.

---

### Classical DIP & Segmentation
1. **Why did you use the Green channel instead of grayscale or Red?**  
   Giemsa stain colors malaria parasites dark purple/magenta (high Red + Blue, very low Green). Because purple absorbs green light strongly, parasites appear as sharp dark pits in the Green channel while the pinkish RBC body stays bright (`src/malaria_dip/segment.py`).

2. **What is the CIE `L*a*b*` color space and why did you use `a*`?**  
   `L*a*b*` separates brightness (`L*`) from color (`a*`: green-to-magenta, `b*`: blue-to-yellow). Using `a*` makes magenta parasite spots stand out even when slide illumination varies (`src/malaria_dip/segment.py`).

3. **Why did you erode the cell mask by 3 pixels?**  
   Pre-cropped RBC images often have a dark, jagged pixel halo along their outer boundary. Eroding inward by a 3 px disk strips that border artifact so it isn't miscounted as a parasite (`src/malaria_dip/preprocess.py`).

4. **Why use a Median filter instead of a Gaussian or Mean filter?**  
   Mean/Gaussian filters blur sharp edges, which smears out tiny ring-stage parasites. A $3 \times 3$ median filter removes single-pixel salt-and-pepper noise while keeping parasite edges crisp (`src/malaria_dip/preprocess.py`).

5. **How is CLAHE different from regular Histogram Equalization (`histeq`)?**  
   Regular `histeq` stretches contrast globally across the whole image, which can over-amplify background noise. CLAHE operates on small local tiles (`4×4`) and clips the histogram (`clipLimit=2.0`) to prevent noise explosion (`src/malaria_dip/preprocess.py`).

6. **Explain the Morphological Black-Hat transform in one sentence.**  
   Black-Hat computes `Closing(image) - image`: morphological closing fills in small dark spots to estimate the smooth cell background, so subtracting the original leaves **only** the small dark parasite spots glowing bright regardless of overall slide tint (`src/malaria_dip/segment.py`).

7. **Why did you use Median + MAD instead of Mean + Standard Deviation for thresholding?**  
   Real parasite pixels are extreme outliers that skew the mean and inflate standard deviation. Median and MAD (Median Absolute Deviation) robustly measure the healthy cell's background noise floor (`src/malaria_dip/segment.py`).

8. **What do `opening` and `remove_small_objects` do after thresholding?**  
   Morphological opening (`disk(1)`) breaks thin noise bridges and removes 1 px speckles, and `remove_small_objects(max_size=11)` discards any fragment under 12 pixels so only genuine parasite blobs are measured (`src/malaria_dip/segment.py`).

9. **What morphological features do you extract with `regionprops`?**  
   `total_parasite_area`, `infected_area_ratio` (parasite area / cell area), `blob_count`, `max_blob_area`, and `max_eccentricity` (`src/malaria_dip/segment.py`).

10. **What is GLCM and what features did you compute from it?**  
    Gray-Level Co-occurrence Matrix counts how often pixel gray level $i$ occurs adjacent to gray level $j$ at distance 1–2 across 4 angles ($0^\circ, 45^\circ, 90^\circ, 135^\circ$), strictly masked to the cell interior (background pixels excluded via sentinel level 32). We extract **contrast**, **homogeneity**, and **energy** on the 32-level quantized Green channel (`src/malaria_dip/features.py`).

11. **What is LBP Entropy?**  
    Local Binary Patterns (`P=8, R=1`) compare each pixel to its 8 neighbors to encode local micro-texture; Shannon entropy of the LBP histogram measures textural complexity inside the cell (`src/malaria_dip/features.py`).

---

### Machine Learning, CNN & Evaluation
12. **How did you split the dataset, and what is the patient-leakage caveat?**  
    `get_train_test_split(seed=42)` creates one deterministic stratified 800/20 image-level split shared across all models (`src/malaria_dip/data_loader.py`), with all DIP rule thresholds and `StandardScaler` fitted strictly on the 800 training images. **Honest caveat:** In `Dataset2.zip`, 91% of Parasitized cells come from a single patient (`C39P4thinF_original`) and there is 0% patient overlap between classes, so an image-level split shares slides across train/test—if asked, note that real clinical deployment requires patient-grouped splitting (`StratifiedGroupKFold`) on a larger multi-patient cohort.

13. **Which feature mattered most to Random Forest?**  
    `Infected Area Ratio` (0.188), followed by `Largest Blob Area` (0.157) and `Green Channel Max Drop` (0.125)—proving that our DIP segmentation actually drives the classifier's decisions (`results/figures/feature_importance.png`).

14. **How does SVM (RBF) work here?**  
    After standardizing the 22 features to zero mean and unit variance, SVM with a Radial Basis Function (RBF) kernel maps them into a higher-dimensional space to find the maximum-margin separating hyperplane (`src/malaria_dip/train_classical.py`).

15. **What is MobileNetV2 and why not VGG16 or ResNet50?**  
    MobileNetV2 uses depthwise separable convolutions and inverted residual blocks (**2.23M total parameters**, **1.68M trainable**). With 800 small (median `130 × 127`) training images, heavier networks like VGG16 (138M params) overfit easily and are slow on CPU; MobileNetV2 trains in ~3 minutes on CPU and hit **98.0%** accuracy (`src/malaria_dip/train_cnn.py`).

16. **Which layers of MobileNetV2 did you freeze vs. fine-tune?**  
    We froze `features[:14]` (generic low-level edge/color filters learned on ImageNet) and fine-tuned `features[14:]` plus a new `Dropout(0.2) -> Linear(1280, 2)` classifier head (`src/malaria_dip/train_cnn.py`).

17. **What is Grad-CAM and what is its limitation here?**  
    Grad-CAM uses gradients flowing into MobileNetV2's final convolutional block (`features[-1]`) to produce a spatial heatmap over the image (`src/malaria_dip/gradcam.py`). Because `features[-1]` at `128×128` input has only **`4×4` spatial resolution** before upsampling, Grad-CAM shows coarse cell-level regions rather than pixel-sharp spot outlines—which is why our classical DIP contour overlay gives much finer localization.

18. **Compare DIP+SVM vs. MobileNetV2 on your Confusion Matrix.**  
    DIP+SVM achieved **97.5% accuracy** with **97.0% recall** (`TN=98, FP=2, FN=3, TP=97`), while MobileNetV2 achieved **98.0% accuracy** with **100.0% precision** (`TN=100, FP=0, FN=4, TP=96`, 0 false positives) (`results/figures/confusion_matrices.png`).

19. **What is ROC-AUC and what did your models score?**  
    ROC-AUC measures ranking separability across all classification thresholds (`1.0` = perfect). MobileNetV2 scored **0.999**, SVM **0.995**, Random Forest **0.994**, k-NN **0.978**, and Rule-Based DIP **0.967** (`results/figures/roc_curves.png`).

20. **Why did you use Pydantic v2 in a DIP project?**  
    Pydantic schemas (`CellFeatures`, `DiagnosticResult`, `BenchmarkReport`) enforce strict runtime validation and types on every extracted feature vector and saved benchmark JSON (`src/malaria_dip/schemas.py`).
