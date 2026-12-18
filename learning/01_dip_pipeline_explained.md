# 01. Classical DIP Pipeline Explained

This guide explains **every image processing step** in [`preprocess.py`](../src/malaria_dip/preprocess.py), [`segment.py`](../src/malaria_dip/segment.py), and [`features.py`](../src/malaria_dip/features.py) in plain English—with the exact "why" you'll need for your viva.

---

## Why Naive Color Thresholding Fails
In Giemsa-stained blood smears, malaria parasites appear as dark purple/magenta dots inside pink red blood cells (RBCs). However, **different slides have different overall stain intensity**: some *Uninfected* cells are uniformly dark pink-purple, while some *Parasitized* cells have a light peach body with tiny purple dots.
- A fixed rule like *"flag purple pixels"* fails on dark uninfected cells (false positives).
- **Our solution:** Measure **local contrast relative to each cell's own interior**, rather than relying on absolute brightness alone.

---

## Step-by-Step Pipeline

```mermaid
flowchart LR
    A["RGB Cell"] --> B["1. Cell Mask\n& 3px Erosion"]
    B --> C["2. 3x3 Median\n+ CLAHE on L*"]
    C --> D["3. Green + L*a*b* a*\n+ Black-Hat"]
    D --> E["4. Adaptive MAD\nThresholding"]
    E --> F["5. Opening +\nRemove < 12px"]
    F --> G["6. regionprops\n+ GLCM / LBP"]
```

### 1. Foreground Cell Mask & 3 px Erosion (`preprocess.py`)
- **What:** `rgb > 5` separates the cell from the pure black `(0, 0, 0)` background, `binary_fill_holes` plugs any tiny dark gaps, and `erosion(..., disk(3))` shrinks the mask inward by 3 pixels.
- **Why:** Pre-segmented cells often have a dark, jagged pixel halo along their outer boundary. Without eroding 3 px inward, edge artifacts look dark and get mistaken for parasites.

### 2. 3×3 Median Filter & CLAHE (`preprocess.py`)
- **Median Filter (`cv2.medianBlur`):** Replaces each pixel with the median of its $3 \times 3$ neighborhood. Unlike Gaussian blur, it removes single-pixel salt-and-pepper camera grain **without blurring sharp parasite edges**.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Applied *only* to the CIE $L^*$ luminance channel inside `cell_mask`. Regular `histeq` stretches contrast globally (often blowing up background noise); CLAHE equalizes local $4 \times 4$ tiles and clips extreme amplification (`clipLimit=2.0`).

### 3. Green Channel + CIE L\*a\*b\* + Morphological Black-Hat (`segment.py`)
- **Why Green Channel (`G`):** Purple = Red + Blue (very little Green). Therefore, purple Giemsa stain **absorbs green light most strongly**, making parasite chromatin dots appear as deep dark pits in `G`.
- **Why CIE `L*a*b*` (`a*`):** The `a*` axis runs from Green (low) to Magenta (high). Purple-magenta parasite spots spike upward on `a*`, even under changing illumination.
- **Morphological Black-Hat (`closing(G, disk15) - G`):**
  - *Closing* (dilation followed by erosion with a $15 \times 15$ ellipse) fills in small dark holes/spots while preserving the smooth overall cell tint.
  - Subtracting the original `G` from the closed `G` cancels out the smooth cell background (whether light peach or dark purple!) and leaves **only localized dark parasite spots glowing bright**.
- **Combined Spot Score:**
  $$\text{spot\_score} = 0.65 \cdot \text{BlackHat}(G) + 0.35 \cdot \max(\tilde{G}_{\text{cell}} - G, 0) + 0.50 \cdot \max(a^* - \tilde{a}^*_{\text{cell}}, 0)$$

### 4. Adaptive Per-Cell MAD Thresholding (`segment.py`)
- Instead of a fixed cutoff, we compute the **median** and **MAD (Median Absolute Deviation)** of `spot_score` *inside that specific cell*:
  $$\text{thresh} = \max\left(28.0,\; \text{median} + 2.8 \times 1.4826 \cdot \text{MAD}\right)$$
- **Why MAD instead of standard deviation?** A real parasite creates huge outlier pixels that inflate `std`; `MAD` is robust to outliers so it measures the true background noise floor of the healthy cell body.

### 5. Morphological Cleanup (`segment.py`)
- **Opening (`disk(1)`):** Removes 1-pixel isolated speckles.
- **`remove_small_objects(..., max_size=11)`:** Drops any tiny noise fragment smaller than 12 pixels, leaving only genuine parasite chromatin blobs.
- **`label` & `regionprops`:** Counts `blob_count`, sums `total_parasite_area`, computes `infected_area_ratio`, and measures `max_eccentricity` (how elongated vs. circular the spot is).

### 6. Texture Features: GLCM & LBP (`features.py`)
- **GLCM (Gray-Level Co-occurrence Matrix):** Quantizes the Green channel into 32 levels and measures how often gray level $i$ sits next to gray level $j$ across 4 directions ($0^\circ, 45^\circ, 90^\circ, 135^\circ$):
  - `glcm_contrast`: sharp local intensity jumps (higher in spotted infected cells).
  - `glcm_homogeneity`: smoothness (higher in uniform healthy cells).
  - `glcm_energy`: textural uniformity.
- **LBP Entropy (`local_binary_pattern`):** Compares each pixel against its 8 circular neighbors (`P=8, R=1`, `method='uniform'`) and computes Shannon entropy of the resulting pattern histogram inside `cell_mask`.
