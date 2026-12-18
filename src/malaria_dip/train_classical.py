"""Train and evaluate classical DIP + ML classifiers on Dataset2.zip."""

import json
import time
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from malaria_dip.data_loader import get_train_test_split, load_image_from_zip
from malaria_dip.features import FEATURE_LABELS, extract_features
from malaria_dip.schemas import CellFeatures, FeatureImportanceItem, ModelEvaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def _evaluate_predictions(
    name: str,
    paradigm: Literal["Pure DIP", "Classical ML", "Deep Learning"],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    latency_ms: float,
    cv_mean: float | None = None,
    cv_std: float | None = None,
) -> ModelEvaluation:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return ModelEvaluation(
        model_name=name,
        paradigm=paradigm,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        cv_accuracy_mean=cv_mean,
        cv_accuracy_std=cv_std,
        latency_ms=latency_ms,
        confusion_matrix=cm.tolist(),
        fpr=[float(x) for x in fpr],
        tpr=[float(x) for x in tpr],
    )


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_samples, test_samples = get_train_test_split()
    feature_names = list(CellFeatures.model_fields.keys())

    print(f"Extracting DIP features for {len(train_samples)} train + {len(test_samples)} test...")
    rows: list[dict[str, float | int | str]] = []

    def _process(samples: list, split: str) -> tuple[np.ndarray, np.ndarray]:
        x_list: list[list[float]] = []
        y_list: list[int] = []
        for rec in samples:
            rgb = load_image_from_zip(rec.member_path)
            feat, _ = extract_features(rgb)
            vec = feat.to_vector()
            x_list.append(vec)
            y_list.append(rec.label)
            row: dict[str, float | int | str] = {
                "member_path": rec.member_path,
                "split": split,
                "label": rec.label,
                "label_name": rec.label_name,
            }
            for k, v in zip(feature_names, vec, strict=True):
                row[k] = v
            rows.append(row)
        return np.asarray(x_list, dtype=np.float64), np.asarray(y_list, dtype=np.int64)

    x_train, y_train = _process(train_samples, "train")
    x_test, y_test = _process(test_samples, "test")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "features.csv", index=False)

    # 1. Pure Rule-Based DIP (calibrate area & blackhat threshold on train set only)
    idx_area = feature_names.index("total_parasite_area")
    idx_bh = feature_names.index("blackhat_max")
    best_f1 = -1.0
    best_area_th = 15.0
    best_bh_th = 25.0
    for a_th in [0.0, 12.0, 20.0, 30.0, 45.0, 60.0]:
        for b_th in [15.0, 22.0, 28.0, 35.0, 42.0]:
            pred_tr = ((x_train[:, idx_area] > a_th) & (x_train[:, idx_bh] > b_th)).astype(int)
            score = f1_score(y_train, pred_tr, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_area_th = a_th
                best_bh_th = b_th

    t0 = time.perf_counter()
    rule_prob = np.clip(
        0.5 * (x_test[:, idx_area] / max(best_area_th * 2.0, 1.0))
        + 0.5 * (x_test[:, idx_bh] / max(best_bh_th * 2.0, 1.0)),
        0.0,
        1.0,
    )
    rule_pred = ((x_test[:, idx_area] > best_area_th) & (x_test[:, idx_bh] > best_bh_th)).astype(
        int
    )
    rule_ms = (time.perf_counter() - t0) * 1000.0 / len(x_test)

    evaluations: list[ModelEvaluation] = [
        _evaluate_predictions(
            "Rule-Based DIP (Black-Hat + Area)",
            "Pure DIP",
            y_test,
            rule_pred,
            rule_prob,
            latency_ms=max(rule_ms, 0.1),
        )
    ]

    # 2. Classical ML Classifiers
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42)
    models = {
        "Classical DIP + k-NN (k=5)": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]
        ),
        "Classical DIP + Random Forest": rf_clf,
        "Classical DIP + SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=42)),
            ]
        ),
    }

    trained_models: dict[str, object] = {}
    for name, clf in models.items():
        cv_scores = cross_val_score(clf, x_train, y_train, cv=cv, scoring="accuracy")
        clf.fit(x_train, y_train)
        trained_models[name] = clf

        # Measure single-sample inference latency over test set
        t_start = time.perf_counter()
        y_prob = clf.predict_proba(x_test)[:, 1]
        y_pred = clf.predict(x_test)
        lat_ms = (time.perf_counter() - t_start) * 1000.0 / len(x_test)

        evaluations.append(
            _evaluate_predictions(
                name,
                "Classical ML",
                y_test,
                y_pred,
                y_prob,
                latency_ms=lat_ms,
                cv_mean=float(cv_scores.mean()),
                cv_std=float(cv_scores.std()),
            )
        )
        print(
            f"{name}: Test Acc={evaluations[-1].accuracy:.4f} | "
            f"F1={evaluations[-1].f1_score:.4f} | CV={cv_scores.mean():.4f}"
        )

    importances = sorted(
        [
            FeatureImportanceItem(
                feature=fname,
                label=FEATURE_LABELS.get(fname, fname),
                importance=float(imp),
            )
            for fname, imp in zip(feature_names, rf_clf.feature_importances_, strict=True)
        ],
        key=lambda x: x.importance,
        reverse=True,
    )

    joblib.dump(
        {
            "models": trained_models,
            "feature_names": feature_names,
            "rule_thresholds": {"area": best_area_th, "blackhat": best_bh_th},
        },
        MODELS_DIR / "classical_models.joblib",
    )

    payload = {
        "models": [e.model_dump() for e in evaluations],
        "feature_importances": [fi.model_dump() for fi in importances],
    }
    (RESULTS_DIR / "classical_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("Saved classical models and metrics.")


if __name__ == "__main__":
    main()
