"""CS457 · Malaria Microscopy Workbench — Stitch-matched academic Streamlit app."""

import html
import random
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from malaria_dip.data_loader import get_train_test_split, load_image_from_zip
from malaria_dip.features import extract_features
from malaria_dip.gradcam import MobileNetGradCAM
from malaria_dip.schemas import BenchmarkReport
from malaria_dip.train_cnn import build_mobilenet_v2

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

st.set_page_config(
    page_title="CS457 · Malaria Microscopy Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Swiss editorial scientific workstation CSS matching Stitch screens
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #F8F9FA;
    color: #191C1D;
}

header[data-testid="stHeader"] {
    background-color: transparent;
    border-bottom: none;
    height: 2.5rem;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #DCE1E7;
}

.block-container {
    padding-top: 2.8rem;
    padding-bottom: 2rem;
    max-width: 1320px;
}

.wb-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid #DCE1E7;
    padding: 0.75rem 1.2rem;
    margin-bottom: 1rem;
    border-radius: 4px;
}

.wb-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.01em;
}

.wb-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: #475569;
    background: #F3F4F5;
    border: 1px solid #DCE1E7;
    padding: 0.2rem 0.6rem;
    border-radius: 3px;
}

.wb-card {
    background: #FFFFFF;
    border: 1px solid #DCE1E7;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}

.wb-verdict-grid {
    display: grid;
    grid-template-columns: 1.7fr repeat(5, minmax(105px, 1fr));
    align-items: center;
    gap: 1rem;
}

.wb-pill-pos {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    color: #BA1A1A;
    background: #FFF5F5;
    border: 1px solid #BA1A1A;
    padding: 0.28rem 0.75rem;
    border-radius: 3px;
    letter-spacing: 0.04em;
    margin-top: 0.15rem;
}

.wb-pill-neg {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    color: #006A63;
    background: #F0FDFB;
    border: 1px solid #006A63;
    padding: 0.28rem 0.75rem;
    border-radius: 3px;
    letter-spacing: 0.04em;
    margin-top: 0.15rem;
}

.wb-metric-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #64748B;
    text-transform: uppercase;
    margin-bottom: 0.15rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.wb-metric-val {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.25rem;
    font-weight: 600;
    color: #0F172A;
    white-space: nowrap;
}

.wb-section-hdr {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 0.6rem;
}

.wb-caption {
    font-size: 0.82rem;
    font-weight: 600;
    color: #0F172A;
    margin-top: 0.35rem;
}

.wb-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_classical_bundle() -> dict | None:
    model_path = MODELS_DIR / "classical_models.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_resource
def load_cnn_gradcam() -> MobileNetGradCAM | None:
    weights_path = MODELS_DIR / "mobilenetv2_malaria.pt"
    if not weights_path.exists():
        return None
    device = torch.device("cpu")
    model = build_mobilenet_v2().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return MobileNetGradCAM(model, device)


@st.cache_data
def load_test_samples():
    _, test_samples = get_train_test_split()
    return test_samples


@st.cache_data
def load_benchmark_report() -> BenchmarkReport | None:
    report_path = RESULTS_DIR / "benchmark_report.json"
    if not report_path.exists():
        return None
    return BenchmarkReport.model_validate_json(report_path.read_text(encoding="utf-8"))


# Top Academic Header Bar
st.markdown(
    """
<div class="wb-topbar">
  <div class="wb-title">CS457 · Malaria Microscopy Workbench</div>
  <div class="wb-badge">NIH Dataset2 · N=1,000 (500 Parasitized / 500 Uninfected)</div>
</div>
""",
    unsafe_allow_html=True,
)

# Sidebar Specimen Controls
with st.sidebar:
    st.markdown('<div class="wb-section-hdr">Specimen Input</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload blood smear PNG",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )
    test_samples = load_test_samples()
    if "sample_idx" not in st.session_state:
        # Start on a clear Parasitized test cell (index 1 is cell_26.png)
        default_idx = next((i for i, s in enumerate(test_samples) if "cell_26" in s.member_path), 0)
        st.session_state.sample_idx = default_idx
    if "last_upload_id" not in st.session_state:
        st.session_state.last_upload_id = None
    if "use_upload" not in st.session_state:
        st.session_state.use_upload = False

    if uploaded is not None and uploaded.file_id != st.session_state.last_upload_id:
        st.session_state.last_upload_id = uploaded.file_id
        st.session_state.use_upload = True
    elif uploaded is None:
        st.session_state.use_upload = False

    if st.button("Load Random Test Cell", width="stretch"):
        st.session_state.sample_idx = random.randrange(len(test_samples))
        st.session_state.use_upload = False

    st.divider()
    st.markdown('<div class="wb-section-hdr">Classifier Engine</div>', unsafe_allow_html=True)
    engine = st.radio(
        "Classifier Engine",
        [
            "Classical DIP + SVM (RBF)",
            "Classical DIP + Random Forest",
            "Classical DIP + k-NN (k=5)",
            "MobileNetV2 (Fine-Tuned) + Grad-CAM",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown('<div class="wb-section-hdr">Display Options</div>', unsafe_allow_html=True)
    show_gt = st.checkbox("Show Ground Truth Label", value=True)

tab_inspector, tab_benchmarks, tab_method = st.tabs(
    ["Cell Inspector", "Model Benchmarks", "Methodology"]
)

# ==============================================================================
# TAB 1: CELL INSPECTOR
# ==============================================================================
with tab_inspector:
    rgb: np.ndarray | None = None
    specimen_name = ""
    ground_truth: str | None = None

    if st.session_state.use_upload and uploaded is not None:
        try:
            with Image.open(uploaded) as img_raw:
                img_rgb = img_raw.convert("RGB")
                if max(img_rgb.size) > 512:
                    img_rgb.thumbnail((512, 512))
                rgb = np.asarray(img_rgb, dtype=np.uint8)
            specimen_name = uploaded.name
        except (UnidentifiedImageError, OSError):
            st.error("Could not decode the uploaded file as a valid PNG/JPG image.")
    else:
        rec = test_samples[st.session_state.sample_idx]
        rgb = load_image_from_zip(rec.member_path)
        specimen_name = Path(rec.member_path).name
        ground_truth = rec.label_name

    if rgb is not None:
        t0 = time.perf_counter()
        features, seg = extract_features(rgb)
        dip_ms = (time.perf_counter() - t0) * 1000.0

        bundle = load_classical_bundle()
        gradcam_engine = load_cnn_gradcam()

        if engine == "MobileNetV2 (Fine-Tuned) + Grad-CAM":
            if gradcam_engine is None:
                st.error("MobileNetV2 weights not found. Run `train_cnn.py` first.")
                st.stop()
            t_inf = time.perf_counter()
            pred_cls, prob_pos, stage5_img = gradcam_engine.predict_with_cam(rgb, seg.cell_mask)
            inf_ms = (time.perf_counter() - t_inf) * 1000.0
            stage5_title = "5. MobileNetV2 Grad-CAM"
            pred_label = "Parasitized" if pred_cls == 1 else "Uninfected"
            confidence = prob_pos if pred_cls == 1 else (1.0 - prob_pos)
        else:
            if bundle is None:
                st.error("Classical model bundle not found. Run `train_classical.py` first.")
                st.stop()
            clf = bundle["models"][engine]
            vec = np.asarray([features.to_vector()], dtype=np.float64)
            t_inf = time.perf_counter()
            prob_pos = float(clf.predict_proba(vec)[0, 1])
            pred_cls = 1 if prob_pos >= 0.5 else 0
            inf_ms = dip_ms + (time.perf_counter() - t_inf) * 1000.0
            stage5_img = seg.contour_overlay
            stage5_title = "5. Parasite Contour Overlay"
            pred_label = "Parasitized" if pred_cls == 1 else "Uninfected"
            confidence = prob_pos if pred_cls == 1 else (1.0 - prob_pos)

        safe_name = html.escape(specimen_name)
        pill_cls = "wb-pill-pos" if pred_label == "Parasitized" else "wb-pill-neg"
        gt_val = html.escape(ground_truth) if (show_gt and ground_truth is not None) else "—"

        st.markdown(
            f"""
<div class="wb-card">
  <div class="wb-verdict-grid">
    <div>
      <div class="wb-metric-label" title="{safe_name}">
        Verdict · <span class="wb-mono">{safe_name}</span>
      </div>
      <span class="{pill_cls}">{pred_label.upper()}</span>
    </div>
    <div>
      <div class="wb-metric-label">Confidence</div>
      <div class="wb-metric-val">{confidence * 100:.1f}%</div>
    </div>
    <div>
      <div class="wb-metric-label">Parasite Blobs</div>
      <div class="wb-metric-val">{seg.blob_count}</div>
    </div>
    <div>
      <div class="wb-metric-label">Infected Area</div>
      <div class="wb-metric-val">{seg.infected_area_ratio * 100:.2f}%</div>
    </div>
    <div>
      <div class="wb-metric-label">Latency</div>
      <div class="wb-metric-val">{inf_ms:.1f} ms</div>
    </div>
    <div>
      <div class="wb-metric-label">Ground Truth</div>
      <div class="wb-metric-val" style="font-size:1.05rem;">{gt_val}</div>
    </div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # Render Black-Hat map with Inferno colormap to match publication figures
        bh_inferno_bgr = cv2.applyColorMap(seg.blackhat_map, cv2.COLORMAP_INFERNO)
        bh_inferno_rgb = cv2.cvtColor(bh_inferno_bgr, cv2.COLOR_BGR2RGB)

        st.markdown(
            '<div class="wb-section-hdr">5-Stage DIP Pipeline Filmstrip</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(5, gap="small")
        stages = [
            (seg.original_rgb, "1. Original RGB"),
            (seg.cell_mask.astype(np.uint8) * 255, "2. Eroded Cell Mask"),
            (bh_inferno_rgb, "3. Green / Lab Black-Hat"),
            (seg.parasite_mask.astype(np.uint8) * 255, "4. Binary Parasite Mask"),
            (stage5_img, stage5_title),
        ]
        for col, (img_arr, title) in zip(cols, stages, strict=True):
            with col:
                st.image(img_arr, width="stretch")
                st.markdown(f'<div class="wb-caption">{title}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="wb-section-hdr">Quantitative Feature Readout</div>',
            unsafe_allow_html=True,
        )
        readout_df = pd.DataFrame(
            [
                {
                    "Morphological": f"Total Parasite Area: {features.total_parasite_area:.0f} px",
                    "Color": f"Green Channel Min: {features.green_min:.0f}",
                    "Texture": f"GLCM Contrast: {features.glcm_contrast:.2f}",
                },
                {
                    "Morphological": f"Blob Count: {features.blob_count}",
                    "Color": f"CIE Lab a* Peak: {features.lab_a_max:.0f}",
                    "Texture": f"GLCM Homogeneity: {features.glcm_homogeneity:.3f}",
                },
                {
                    "Morphological": f"Max Eccentricity: {features.max_eccentricity:.3f}",
                    "Color": f"HSV Saturation Mean: {features.hsv_s_mean:.3f}",
                    "Texture": f"LBP Entropy: {features.lbp_entropy:.3f}",
                },
            ]
        )
        st.dataframe(readout_df, width="stretch", hide_index=True)


# ==============================================================================
# TAB 2: MODEL BENCHMARKS
# ==============================================================================
with tab_benchmarks:
    report = load_benchmark_report()
    if report is None:
        st.warning("Run training and plot generation scripts first to populate benchmark metrics.")
    else:
        svm_ev = next(m for m in report.models if "SVM" in m.model_name)
        cnn_ev = next(m for m in report.models if m.paradigm == "Deep Learning")

        k1, k2, k3, k4 = st.columns(4)
        kpis = [
            (k1, "CLASSICAL DIP + SVM", f"{svm_ev.accuracy * 100:.1f}%", "Holdout Test Accuracy"),
            (k2, "MOBILENETV2 (CNN)", f"{cnn_ev.accuracy * 100:.1f}%", "Holdout Test Accuracy"),
            (
                k3,
                "DATASET COHORT",
                f"{report.dataset_size:,} Cells",
                f"{report.n_parasitized} Parasitized / {report.n_uninfected} Uninfected",
            ),
            (k4, "VALIDATION SPLIT", "80 / 20", "Stratified + 5-Fold CV"),
        ]
        for col, lbl, val, sub in kpis:
            with col:
                st.markdown(
                    f"""
<div class="wb-card">
  <div class="wb-metric-label">{lbl}</div>
  <div class="wb-metric-val">{val}</div>
  <div style="font-size:0.78rem;color:#64748B;margin-top:0.2rem;">{sub}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown(
            f'<div class="wb-section-hdr">'
            f"Head-to-Head Model Benchmark (Holdout N = {report.test_size})</div>",
            unsafe_allow_html=True,
        )
        bench_rows = [
            {
                "Method": m.model_name,
                "Paradigm": m.paradigm,
                "Accuracy": f"{m.accuracy * 100:.1f}%",
                "Precision": f"{m.precision * 100:.1f}%",
                "Recall": f"{m.recall * 100:.1f}%",
                "F1-Score": f"{m.f1_score * 100:.1f}%",
                "ROC-AUC": f"{m.roc_auc:.3f}",
                "5-Fold CV": (
                    f"{m.cv_accuracy_mean * 100:.1f}%" if m.cv_accuracy_mean is not None else "—"
                ),
            }
            for m in report.models
        ]
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown(
                '<div class="wb-section-hdr">2x2 Confusion Matrix Comparison</div>',
                unsafe_allow_html=True,
            )
            if (FIGURES_DIR / "confusion_matrices.png").exists():
                st.image(str(FIGURES_DIR / "confusion_matrices.png"), width="stretch")
        with c_right:
            st.markdown(
                '<div class="wb-section-hdr">ROC Curve Comparison (AUC)</div>',
                unsafe_allow_html=True,
            )
            if (FIGURES_DIR / "roc_curves.png").exists():
                st.image(str(FIGURES_DIR / "roc_curves.png"), width="stretch")

        st.markdown(
            '<div class="wb-section-hdr">'
            "Top Handcrafted DIP Feature Importance (Random Forest)</div>",
            unsafe_allow_html=True,
        )
        if (FIGURES_DIR / "feature_importance.png").exists():
            st.image(str(FIGURES_DIR / "feature_importance.png"), width="stretch")


# ==============================================================================
# TAB 3: METHODOLOGY
# ==============================================================================
with tab_method:
    st.markdown(
        """
<div class="wb-card">
  <div class="wb-section-hdr">1. Stain-Invariant Classical DIP Pipeline</div>
  <p>
    Giemsa-stained blood smear cells in <code>Dataset2.zip</code> exhibit substantial slide-to-slide
    color tint variation. To avoid false positives on darker uninfected cells, our pipeline isolates
    localized staining contrast relative to each cell's own interior:
  </p>
  <ol>
    <li>
      <strong>Foreground Cell Masking:</strong> Threshold non-black pixels, fill holes,
      and erode by a 3 px disk to strip dark boundary halos.
    </li>
    <li>
      <strong>Denoising &amp; Contrast Normalization:</strong> 3×3 median filter followed by
      CLAHE on the CIE <code>L*</code> luminance channel.
    </li>
    <li>
      <strong>Morphological Black-Hat Segmentation:</strong> Compute
      <code>closing(G) - G</code> on the Green channel (which Giemsa purple stain absorbs
      most strongly) combined with relative Green-drop and <code>L*a*b* a*</code> magenta shift,
      then apply robust per-cell MAD thresholding, <code>blackhat &gt; 12</code> gating,
      and small-object removal.
    </li>
    <li>
      <strong>22 Handcrafted Features:</strong> Morphological area/eccentricity/blob count,
      Black-Hat &amp; Green-drop peaks, HSV/L*a*b* quantiles, plus masked GLCM and LBP texture
      descriptors.
    </li>
  </ol>
</div>

<div class="wb-card">
  <div class="wb-section-hdr">2. Deep Learning Benchmark (MobileNetV2 + Grad-CAM)</div>
  <p>
    To benchmark classical DIP against end-to-end representation learning on the exact same
    stratified 80/20 split (800 train / 200 test), we fine-tuned a pretrained
    <strong>MobileNetV2</strong> backbone (2.23M parameters; depthwise separable convolutions +
    inverted residuals) at <code>128×128</code> resolution and attached <strong>Grad-CAM</strong>
    on the final <code>4×4</code> convolutional block for coarse spatial interpretability.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )
    if (FIGURES_DIR / "pipeline_montage.png").exists():
        st.image(
            str(FIGURES_DIR / "pipeline_montage.png"),
            caption="End-to-End 6-Stage Visual Comparison on Holdout Test Cells",
            width="stretch",
        )
