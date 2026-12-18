"""Dataset loading and deterministic stratified splitting from Dataset2.zip."""

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

DEFAULT_ZIP_PATH = Path(__file__).resolve().parents[2] / "Dataset" / "Dataset2.zip"


@dataclass(frozen=True)
class SampleRecord:
    """Metadata for one cell image inside Dataset2.zip."""

    member_path: str
    label_name: str
    label: int  # 1 = Parasitized, 0 = Uninfected


def list_samples(zip_path: Path = DEFAULT_ZIP_PATH) -> list[SampleRecord]:
    """List all labeled PNG samples in Dataset2.zip in deterministic sorted order."""
    records: list[SampleRecord] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith(".png"):
                continue
            if "/Parasitized/" in name:
                records.append(SampleRecord(name, "Parasitized", 1))
            elif "/Uninfected/" in name:
                records.append(SampleRecord(name, "Uninfected", 0))
    if not records:
        raise ValueError(f"No labeled PNG samples found in {zip_path}")
    return records


def get_train_test_split(
    zip_path: Path = DEFAULT_ZIP_PATH,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Return deterministic stratified train and test splits."""
    samples = list_samples(zip_path)
    labels = [s.label for s in samples]
    train_idx, test_idx = train_test_split(
        np.arange(len(samples)),
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    train_samples = [samples[int(i)] for i in train_idx]
    test_samples = [samples[int(i)] for i in test_idx]
    return train_samples, test_samples


def load_image_from_zip(member_path: str, zip_path: Path = DEFAULT_ZIP_PATH) -> np.ndarray:
    """Load an RGB uint8 numpy array directly from Dataset2.zip."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw = zf.read(member_path)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
