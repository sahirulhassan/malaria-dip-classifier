"""Merge classical + CNN metrics and generate 300 DPI publication/poster figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from malaria_dip.data_loader import get_train_test_split, load_image_from_zip
from malaria_dip.gradcam import MobileNetGradCAM
from malaria_dip.schemas import BenchmarkReport, FeatureImportanceItem, ModelEvaluation
from malaria_dip.segment import segment_parasites
from malaria_dip.train_cnn import build_mobilenet_v2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DCE1E7")
    ax.spines["bottom"].set_color("#DCE1E7")
    ax.tick_params(colors="#475569", labelsize=9)


def plot_confusion_matrices(svm_eval: ModelEvaluation, cnn_eval: ModelEvaluation) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, ev in zip(axes, [svm_eval, cnn_eval], strict=True):
        cm = np.asarray(ev.confusion_matrix)
        # Reorder to [[TP, FN], [FP, TN]] visually or keep standard [[TN, FP], [FN, TP]]
        # Standard matrix: rows = Actual (Uninfected, Parasitized), cols = Pred
        ax.imshow(cm, cmap="PuBuGn", aspect="equal")
        ax.set_title(f"{ev.model_name}\n(Acc: {ev.accuracy * 100:.1f}%)", fontsize=10, pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Uninfected", "Pred: Parasitized"], fontsize=8.5)
        ax.set_yticklabels(["True: Uninfected", "True: Parasitized"], fontsize=8.5)
        tags = [["TN", "FP"], ["FN", "TP"]]
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                color = "#FFFFFF" if cm[r, c] > thresh else "#0F172A"
                ax.text(
                    c,
                    r,
                    f"{tags[r][c]}\n{cm[r, c]}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(evaluations: list[ModelEvaluation]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    colors = ["#64748B", "#475569", "#1E293B", "#0F172A", "#006A63"]
    styles = [":", "-.", "--", "-", "-"]

    for ev, col, ls in zip(evaluations, colors, styles, strict=False):
        lw = 2.2 if ev.paradigm == "Deep Learning" or "SVM" in ev.model_name else 1.5
        ax.plot(
            ev.fpr,
            ev.tpr,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{ev.model_name} (AUC = {ev.roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="#CBD5E1", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9.5, color="#0F172A")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9.5, color="#0F172A")
    ax.set_title("ROC Curve Comparison (Holdout N = 200)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    _style_ax(ax)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DCE1E7", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importances: list[FeatureImportanceItem]) -> None:
    top = importances[:8][::-1]
    labels = [x.label for x in top]
    vals = [x.importance for x in top]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    bar_colors = ["#64748B"] * (len(top) - 2) + ["#0F172A", "#006A63"]
    bars = ax.barh(labels, vals, color=bar_colors, height=0.62)

    for bar, val in zip(bars, vals, strict=True):
        ax.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            fontsize=8.5,
            color="#0F172A",
            family="monospace",
        )

    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Mean Decrease in Impurity (Gini)", fontsize=9.5, color="#0F172A")
    ax.set_title("Top Handcrafted DIP Features (Random Forest)", fontsize=11, fontweight="bold")
    _style_ax(ax)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_montage() -> None:
    _, test_samples = get_train_test_split()
    p_samples = [s for s in test_samples if s.label == 1][1:3]
    u_samples = [s for s in test_samples if s.label == 0][:2]
    chosen = p_samples + u_samples

    device = torch.device("cpu")
    cnn_model = build_mobilenet_v2().to(device)
    cnn_model.load_state_dict(
        torch.load(MODELS_DIR / "mobilenetv2_malaria.pt", map_location=device, weights_only=True)
    )
    cam = MobileNetGradCAM(cnn_model, device)

    fig, axes = plt.subplots(4, 6, figsize=(12.0, 8.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    col_titles = [
        "1. Original RGB",
        "2. Eroded Cell Mask",
        "3. Black-Hat Map",
        "4. Parasite Mask",
        "5. DIP Contour",
        "6. MobileNetV2 Grad-CAM",
    ]

    for row_idx, rec in enumerate(chosen):
        rgb = load_image_from_zip(rec.member_path)
        seg = segment_parasites(rgb)
        _, prob_p, cam_overlay = cam.predict_with_cam(rgb, seg.cell_mask)

        frames = [
            seg.original_rgb,
            seg.cell_mask.astype(np.uint8) * 255,
            seg.blackhat_map,
            seg.parasite_mask.astype(np.uint8) * 255,
            seg.contour_overlay,
            cam_overlay,
        ]
        cmaps = [None, "gray", "inferno", "gray", None, None]

        for col_idx, (frame, cmap) in enumerate(zip(frames, cmaps, strict=True)):
            ax = axes[row_idx, col_idx]
            ax.imshow(frame, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#DCE1E7")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{rec.label_name}\n(p={prob_p:.2f})",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#B91C1C" if rec.label == 1 else "#0F766E",
                )

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "pipeline_montage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    classical_raw = json.loads((RESULTS_DIR / "classical_metrics.json").read_text(encoding="utf-8"))
    cnn_raw = json.loads((RESULTS_DIR / "cnn_metrics.json").read_text(encoding="utf-8"))

    models_eval = [ModelEvaluation(**m) for m in classical_raw["models"]]
    cnn_eval = ModelEvaluation(**cnn_raw)
    models_eval.append(cnn_eval)

    importances = [FeatureImportanceItem(**fi) for fi in classical_raw["feature_importances"]]

    report = BenchmarkReport(
        dataset_size=1000,
        n_parasitized=500,
        n_uninfected=500,
        test_size=200,
        models=models_eval,
        feature_importances=importances,
    )
    (RESULTS_DIR / "benchmark_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )

    svm_eval = next(m for m in models_eval if "SVM" in m.model_name)
    plot_confusion_matrices(svm_eval, cnn_eval)
    plot_roc_curves(models_eval)
    plot_feature_importance(importances)
    plot_pipeline_montage()
    print(f"Generated benchmark_report.json and 4 high-res figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
