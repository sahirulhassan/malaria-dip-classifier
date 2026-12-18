"""Unit tests for the malaria DIP preprocessing, segmentation, and feature extraction pipeline."""

from malaria_dip.data_loader import get_train_test_split, load_image_from_zip
from malaria_dip.features import extract_features
from malaria_dip.preprocess import extract_cell_mask, preprocess_cell
from malaria_dip.schemas import CellFeatures
from malaria_dip.segment import segment_parasites


def test_deterministic_stratified_split() -> None:
    train, test = get_train_test_split()
    assert len(train) == 800
    assert len(test) == 200
    assert sum(s.label for s in train) == 400
    assert sum(s.label for s in test) == 100


def test_dip_pipeline_end_to_end() -> None:
    _, test = get_train_test_split()
    parasitized = next(s for s in test if s.label == 1)
    rgb = load_image_from_zip(parasitized.member_path)

    mask = extract_cell_mask(rgb)
    assert mask.shape == rgb.shape[:2]
    assert mask.dtype == bool
    assert mask.sum() > 500

    enhanced, _ = preprocess_cell(rgb)
    assert enhanced.shape == rgb.shape

    seg = segment_parasites(rgb)
    assert seg.contour_overlay.shape == rgb.shape
    assert seg.blackhat_map.shape == rgb.shape[:2]

    feat, _ = extract_features(rgb)
    assert isinstance(feat, CellFeatures)
    vec = feat.to_vector()
    assert len(vec) == 22
