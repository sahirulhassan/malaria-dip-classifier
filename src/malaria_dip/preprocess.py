"""Preprocessing: cell foreground masking, denoising, and local contrast enhancement."""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.morphology import disk, erosion


def extract_cell_mask(rgb: np.ndarray, erode_radius: int = 3) -> np.ndarray:
    """Extract interior boolean mask of a segmented RBC, stripping dark border halos."""
    fg = np.any(rgb > 5, axis=2)
    fg = binary_fill_holes(fg)
    eroded = erosion(fg, disk(erode_radius))
    # Fallback if cell is unusually tiny
    if int(eroded.sum()) < 100:
        return fg
    return eroded.astype(bool)


def preprocess_cell(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Denoise via 3x3 median filter and apply CLAHE on CIE L* channel inside cell mask."""
    cell_mask = extract_cell_mask(rgb)
    denoised = cv2.medianBlur(rgb, 3)

    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    # Keep background strictly black
    l_out = np.where(cell_mask, l_eq, l_ch)

    enhanced_lab = cv2.merge([l_out, a_ch, b_ch])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    enhanced_rgb[~cell_mask] = 0
    return enhanced_rgb, cell_mask
