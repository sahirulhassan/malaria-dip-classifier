"""Pydantic v2 schemas for DIP features, diagnostic results, and model benchmarks."""

from typing import Literal

from pydantic import BaseModel, Field


class CellFeatures(BaseModel):
    """Handcrafted morphological, color, and texture features extracted from a cell image."""

    # Morphological (5)
    total_parasite_area: float = Field(..., ge=0.0)
    infected_area_ratio: float = Field(..., ge=0.0, le=1.0)
    blob_count: int = Field(..., ge=0)
    max_blob_area: float = Field(..., ge=0.0)
    max_eccentricity: float = Field(..., ge=0.0, le=1.0)

    # Black-hat & contrast (4)
    blackhat_max: float = Field(..., ge=0.0)
    blackhat_p95: float = Field(..., ge=0.0)
    blackhat_mean: float = Field(..., ge=0.0)
    green_drop_max: float = Field(..., ge=0.0)

    # Color inside cell mask (9)
    green_min: float = Field(..., ge=0.0, le=255.0)
    green_p05: float = Field(..., ge=0.0, le=255.0)
    green_std: float = Field(..., ge=0.0)
    lab_a_max: float = Field(..., ge=0.0, le=255.0)
    lab_a_p95: float = Field(..., ge=0.0, le=255.0)
    lab_a_std: float = Field(..., ge=0.0)
    lab_l_min: float = Field(..., ge=0.0, le=255.0)
    hsv_s_mean: float = Field(..., ge=0.0, le=1.0)
    hsv_s_p95: float = Field(..., ge=0.0, le=1.0)

    # Texture (4)
    glcm_contrast: float = Field(..., ge=0.0)
    glcm_homogeneity: float = Field(..., ge=0.0, le=1.0)
    glcm_energy: float = Field(..., ge=0.0, le=1.0)
    lbp_entropy: float = Field(..., ge=0.0)

    def to_vector(self) -> list[float]:
        """Return ordered feature vector for scikit-learn classifiers."""
        return [float(getattr(self, name)) for name in type(self).model_fields]


class DiagnosticResult(BaseModel):
    """Single-specimen inference result."""

    filename: str
    model_name: str
    predicted_label: Literal["Parasitized", "Uninfected"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    parasite_blobs: int = Field(..., ge=0)
    infected_area_ratio: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0.0)
    features: CellFeatures
    ground_truth: str | None = None


class ModelEvaluation(BaseModel):
    """Evaluation metrics for a single classifier on the holdout test set."""

    model_name: str
    paradigm: Literal["Pure DIP", "Classical ML", "Deep Learning"]
    accuracy: float = Field(..., ge=0.0, le=1.0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1_score: float = Field(..., ge=0.0, le=1.0)
    roc_auc: float = Field(..., ge=0.0, le=1.0)
    cv_accuracy_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_accuracy_std: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0.0)
    confusion_matrix: list[list[int]]
    fpr: list[float]
    tpr: list[float]


class FeatureImportanceItem(BaseModel):
    """Feature importance entry from Random Forest."""

    feature: str
    label: str
    importance: float = Field(..., ge=0.0)


class BenchmarkReport(BaseModel):
    """Complete benchmark report across all evaluated paradigms."""

    dataset_size: int
    n_parasitized: int
    n_uninfected: int
    test_size: int
    models: list[ModelEvaluation]
    feature_importances: list[FeatureImportanceItem]
