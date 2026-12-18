"""Stain-invariant malaria parasite segmentation via Green/L*a*b* and Morphological Black-Hat."""

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import disk, opening, remove_small_objects

from malaria_dip.preprocess import preprocess_cell


@dataclass
class SegmentationResult:
    """Intermediate images and morphological measurements from DIP segmentation."""

    original_rgb: np.ndarray
    enhanced_rgb: np.ndarray
    cell_mask: np.ndarray
    blackhat_map: np.ndarray
    parasite_mask: np.ndarray
    contour_overlay: np.ndarray
    blob_count: int
    total_parasite_area: float
    max_blob_area: float
    max_eccentricity: float
    infected_area_ratio: float
    spot_score: np.ndarray


def segment_parasites(rgb: np.ndarray) -> SegmentationResult:
    """Segment dark purple-stained parasite spots inside an erythrocyte."""
    enhanced_rgb, cell_mask = preprocess_cell(rgb)

    # Green channel absorbs purple Giemsa stain most strongly
    green = cv2.medianBlur(rgb, 3)[:, :, 1].astype(np.float32)
    lab = cv2.cvtColor(cv2.medianBlur(rgb, 3), cv2.COLOR_RGB2LAB)
    a_ch = lab[:, :, 1].astype(np.float32)

    # Morphological Black-Hat isolates localized dark spots regardless of overall slide tint
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel).astype(
        np.float32
    )
    blackhat *= cell_mask.astype(np.float32)

    cell_pixels_g = green[cell_mask]
    cell_pixels_a = a_ch[cell_mask]

    if cell_pixels_g.size > 0:
        med_g = float(np.median(cell_pixels_g))
        med_a = float(np.median(cell_pixels_a))
    else:
        med_g, med_a = 128.0, 128.0

    g_drop = np.clip(med_g - green, 0.0, None) * cell_mask.astype(np.float32)
    a_shift = np.clip(a_ch - med_a, 0.0, None) * cell_mask.astype(np.float32)

    spot_score = 0.65 * blackhat + 0.35 * g_drop + 0.50 * a_shift

    # Adaptive per-cell robust threshold (median + MAD)
    scores_in_cell = spot_score[cell_mask]
    if scores_in_cell.size > 0:
        med_s = float(np.median(scores_in_cell))
        mad_s = float(np.median(np.abs(scores_in_cell - med_s))) * 1.4826
        thresh = max(28.0, med_s + 2.8 * mad_s)
    else:
        thresh = 28.0

    raw_mask = cell_mask & (spot_score > thresh) & (blackhat > 12.0)
    cleaned = opening(raw_mask, disk(1))
    parasite_mask = remove_small_objects(cleaned, max_size=11)

    labeled = label(parasite_mask)
    props = regionprops(labeled)

    blob_count = len(props)
    total_parasite_area = float(sum(p.area for p in props))
    max_blob_area = float(max((p.area for p in props), default=0.0))
    max_eccentricity = float(max((p.eccentricity for p in props), default=0.0))
    cell_area = max(float(cell_mask.sum()), 1.0)
    infected_area_ratio = min(total_parasite_area / cell_area, 1.0)

    # Display-scaled Black-Hat map
    bh_max = float(blackhat.max())
    if bh_max > 0:
        blackhat_map = np.clip((blackhat / bh_max) * 255.0, 0, 255).astype(np.uint8)
    else:
        blackhat_map = np.zeros_like(blackhat, dtype=np.uint8)

    # Draw crisp crimson (#BA1A1A) contours around detected parasite spots on original RGB
    contour_overlay = rgb.copy()
    contours, _ = cv2.findContours(
        parasite_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(contour_overlay, contours, -1, (186, 26, 26), 2)

    return SegmentationResult(
        original_rgb=rgb,
        enhanced_rgb=enhanced_rgb,
        cell_mask=cell_mask,
        blackhat_map=blackhat_map,
        parasite_mask=parasite_mask,
        contour_overlay=contour_overlay,
        blob_count=blob_count,
        total_parasite_area=total_parasite_area,
        max_blob_area=max_blob_area,
        max_eccentricity=max_eccentricity,
        infected_area_ratio=infected_area_ratio,
        spot_score=spot_score,
    )
