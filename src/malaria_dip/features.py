"""Handcrafted morphological, color, and texture (GLCM/LBP) feature extraction."""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from malaria_dip.schemas import CellFeatures
from malaria_dip.segment import SegmentationResult, segment_parasites

FEATURE_LABELS: dict[str, str] = {
    "total_parasite_area": "Total Parasite Area (px)",
    "infected_area_ratio": "Infected Area Ratio",
    "blob_count": "Parasite Blob Count",
    "max_blob_area": "Largest Blob Area (px)",
    "max_eccentricity": "Max Blob Eccentricity",
    "blackhat_max": "Black-Hat Peak Contrast",
    "blackhat_p95": "Black-Hat 95th Percentile",
    "blackhat_mean": "Black-Hat Mean",
    "green_drop_max": "Green Channel Max Drop",
    "green_min": "Green Channel Min",
    "green_p05": "Green Channel 5th Percentile",
    "green_std": "Green Channel Std Dev",
    "lab_a_max": "L*a*b* a* Peak",
    "lab_a_p95": "L*a*b* a* 95th Percentile",
    "lab_a_std": "L*a*b* a* Std Dev",
    "lab_l_min": "L*a*b* L* Min",
    "hsv_s_mean": "HSV Saturation Mean",
    "hsv_s_p95": "HSV Saturation 95th Percentile",
    "glcm_contrast": "GLCM Contrast",
    "glcm_homogeneity": "GLCM Homogeneity",
    "glcm_energy": "GLCM Energy",
    "lbp_entropy": "LBP Texture Entropy",
}


def extract_features(rgb: np.ndarray) -> tuple[CellFeatures, SegmentationResult]:
    """Run DIP segmentation and compute 22 handcrafted features for a cell image."""
    seg = segment_parasites(rgb)
    mask = seg.cell_mask

    denoised = seg.enhanced_rgb
    green = denoised[:, :, 1].astype(np.float32)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_RGB2HSV).astype(np.float32)

    g_vals = green[mask]
    l_vals = lab[:, :, 0][mask]
    a_vals = lab[:, :, 1][mask]
    s_vals = hsv[:, :, 1][mask] / 255.0

    # Recompute raw blackhat float values inside mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bh_raw = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    bh_vals = bh_raw[mask]

    if g_vals.size > 0:
        med_g = float(np.median(g_vals))
        green_drop_max = float(max(med_g - float(np.percentile(g_vals, 1)), 0.0))
        green_min = float(np.min(g_vals))
        green_p05 = float(np.percentile(g_vals, 5))
        green_std = float(np.std(g_vals))
        lab_a_max = float(np.max(a_vals))
        lab_a_p95 = float(np.percentile(a_vals, 95))
        lab_a_std = float(np.std(a_vals))
        lab_l_min = float(np.min(l_vals))
        hsv_s_mean = float(np.mean(s_vals))
        hsv_s_p95 = float(np.percentile(s_vals, 95))
        blackhat_max = float(np.max(bh_vals))
        blackhat_p95 = float(np.percentile(bh_vals, 95))
        blackhat_mean = float(np.mean(bh_vals))
    else:
        green_drop_max = green_min = green_p05 = green_std = 0.0
        lab_a_max = lab_a_p95 = lab_a_std = lab_l_min = 0.0
        hsv_s_mean = hsv_s_p95 = 0.0
        blackhat_max = blackhat_p95 = blackhat_mean = 0.0

    # GLCM texture strictly inside cell_mask (assign background to sentinel level 32)
    g_quant = np.where(mask, (denoised[:, :, 1] // 8), 32).astype(np.uint8)
    glcm_full = graycomatrix(
        g_quant,
        distances=[1, 2],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=33,
        symmetric=True,
        normed=False,
    )
    glcm = glcm_full[:32, :32, :, :].astype(np.float64)
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = np.divide(glcm, totals, out=np.zeros_like(glcm), where=totals > 0)
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_homogeneity = float(np.clip(np.mean(graycoprops(glcm, "homogeneity")), 0.0, 1.0))
    glcm_energy = float(np.clip(np.mean(graycoprops(glcm, "energy")), 0.0, 1.0))

    # LBP entropy inside cell mask
    lbp = local_binary_pattern(denoised[:, :, 1], P=8, R=1, method="uniform")
    lbp_vals = lbp[mask]
    if lbp_vals.size > 0:
        hist, _ = np.histogram(lbp_vals, bins=10, range=(0, 10), density=False)
        probs = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
        probs = probs[probs > 0]
        lbp_entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        lbp_entropy = 0.0

    features = CellFeatures(
        total_parasite_area=seg.total_parasite_area,
        infected_area_ratio=seg.infected_area_ratio,
        blob_count=seg.blob_count,
        max_blob_area=seg.max_blob_area,
        max_eccentricity=seg.max_eccentricity,
        blackhat_max=blackhat_max,
        blackhat_p95=blackhat_p95,
        blackhat_mean=blackhat_mean,
        green_drop_max=green_drop_max,
        green_min=green_min,
        green_p05=green_p05,
        green_std=green_std,
        lab_a_max=lab_a_max,
        lab_a_p95=lab_a_p95,
        lab_a_std=lab_a_std,
        lab_l_min=lab_l_min,
        hsv_s_mean=hsv_s_mean,
        hsv_s_p95=hsv_s_p95,
        glcm_contrast=glcm_contrast,
        glcm_homogeneity=glcm_homogeneity,
        glcm_energy=glcm_energy,
        lbp_entropy=lbp_entropy,
    )
    return features, seg
