"""Fine-tune MobileNetV2 on Dataset2.zip and evaluate on the exact same 80/20 split."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from malaria_dip.data_loader import SampleRecord, get_train_test_split, load_image_from_zip
from malaria_dip.schemas import ModelEvaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


class MalariaZipDataset(Dataset[tuple[torch.Tensor, int]]):
    """In-memory dataset loaded from Dataset2.zip for fast training."""

    def __init__(self, samples: list[SampleRecord], transform: transforms.Compose) -> None:
        self.images = [Image.fromarray(load_image_from_zip(s.member_path)) for s in samples]
        self.labels = [s.label for s in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        tensor = self.transform(self.images[index])
        return tensor, self.labels[index]  # type: ignore[return-value]


def build_mobilenet_v2(num_classes: int = 2) -> models.MobileNetV2:
    """Load pretrained MobileNetV2 and adapt classifier head for binary malaria classification."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features[:14].parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MobileNetV2 on device: {device}")

    train_samples, test_samples = get_train_test_split()

    train_tf = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = MalariaZipDataset(train_samples, train_tf)
    test_ds = MalariaZipDataset(test_samples, test_tf)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = build_mobilenet_v2().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4
    )
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y_b)
            correct += int((out.argmax(dim=1) == y_b).sum().item())
            total += len(y_b)
        scheduler.step()
        print(
            f"Epoch {epoch}/{epochs} | Loss={running_loss / total:.4f} | Acc={correct / total:.4f}"
        )

    # Evaluate on holdout test set
    model.eval()
    all_probs: list[float] = []
    all_preds: list[int] = []
    all_labels: list[int] = []

    t_start = time.perf_counter()
    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b = x_b.to(device)
            logits = model(x_b)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(y_b.numpy().tolist())
    lat_ms = (time.perf_counter() - t_start) * 1000.0 / len(test_samples)

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    eval_result = ModelEvaluation(
        model_name="MobileNetV2 (Fine-Tuned)",
        paradigm="Deep Learning",
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        cv_accuracy_mean=None,
        cv_accuracy_std=None,
        latency_ms=lat_ms,
        confusion_matrix=cm.tolist(),
        fpr=[float(x) for x in fpr],
        tpr=[float(x) for x in tpr],
    )

    print(
        f"MobileNetV2 Holdout Test: Acc={eval_result.accuracy:.4f} | "
        f"F1={eval_result.f1_score:.4f} | AUC={eval_result.roc_auc:.4f}"
    )

    torch.save(model.cpu().state_dict(), MODELS_DIR / "mobilenetv2_malaria.pt")
    (RESULTS_DIR / "cnn_metrics.json").write_text(
        json.dumps(eval_result.model_dump(), indent=2), encoding="utf-8"
    )
    print("Saved MobileNetV2 weights and metrics.")


if __name__ == "__main__":
    main()
