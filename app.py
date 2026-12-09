"""Streamlit web application for Handwritten Digit Recognition."""

from __future__ import annotations

import base64
from datetime import datetime
import io
import json
import time

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.config import (
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_METRICS_REPORT_PATH,
    DEFAULT_MODEL_PATH,
)
from src.draw_component import render_draw_pad
from src.model import load_trained_model, predict_digit
from src.preprocessing import PolarityMode, preprocess_image_with_preview

st.set_page_config(
    page_title="Numeral — Handwritten Digit Recognition",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="collapsed",
)

WEBSITE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #F6F6F3;
  --surface: #FFFFFF;
  --surface-subtle: #FBFBFA;
  --border: #E4E4DF;
  --border-strong: #D0D0C8;
  --text: #141413;
  --text-secondary: #5C5C57;
  --text-muted: #8A8A83;
  --accent: #1D4ED8;
  --green: #15803D;
  --green-soft: #F0FDF4;
  --amber: #B45309;
  --amber-soft: #FFFBEB;
}

html, body, [class*="stApp"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

/* Hide default Streamlit chrome so the page reads like a standalone website */
#MainMenu,
footer,
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stToolbar"],
.stDeployButton {
  display: none !important;
}

header[data-testid="stHeader"] {
  background: transparent !important;
  height: 0 !important;
}

.block-container {
  max-width: 1120px !important;
  padding-top: 1.5rem !important;
  padding-bottom: 3rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
}

/* Top Navbar */
.site-navbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  margin-bottom: 20px;
  box-shadow: 0 1px 2px rgba(20, 20, 19, 0.04);
}

.site-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.brand-mark {
  width: 30px;
  height: 30px;
  border-radius: 7px;
  background: var(--text);
  color: #FFFFFF;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.brand-name {
  font-weight: 700;
  font-size: 1rem;
  letter-spacing: -0.02em;
  color: var(--text);
}

.brand-tag {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.72rem;
  color: var(--text-muted);
  padding: 2px 8px;
  border: 1px solid var(--border);
  border-radius: 999px;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.75rem;
  color: var(--text-secondary);
  padding: 5px 11px;
  border: 1px solid var(--border);
  border-radius: 999px;
  background: var(--surface-subtle);
}

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #16A34A;
}

.status-dot.is-error {
  background: #B91C1C;
}

/* Editorial Header */
.page-title {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  margin: 0 0 4px 0;
  color: var(--text);
}

.page-lead {
  font-size: 0.94rem;
  color: var(--text-secondary);
  margin: 0 0 18px 0;
}

/* Clean Website Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 24px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 20px;
  background: transparent;
}

.stTabs [data-baseweb="tab"] {
  padding: 10px 2px;
  font-size: 0.9rem;
  font-weight: 500;
  color: var(--text-secondary);
  background: transparent;
  border: none;
}

.stTabs [aria-selected="true"] {
  color: var(--text) !important;
  font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--accent) !important;
  height: 2px !important;
}

/* Card containers */
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  box-shadow: 0 1px 2px rgba(20, 20, 19, 0.04) !important;
  padding: 4px !important;
}

.card-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.card-heading h3 {
  margin: 0;
  font-size: 0.98rem;
  font-weight: 600;
  letter-spacing: -0.01em;
}

.mono-hint {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.74rem;
  color: var(--text-muted);
}

/* Result Summary Box */
.prediction-hero {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 14px 16px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface-subtle);
  margin-bottom: 16px;
}

.prediction-main {
  display: flex;
  align-items: center;
  gap: 16px;
}

.prediction-digit {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 3.3rem;
  font-weight: 700;
  line-height: 1;
  min-width: 52px;
  text-align: center;
  color: var(--text);
}

.confidence-badge {
  display: inline-block;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.74rem;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--bg);
  color: var(--text-secondary);
  border: 1px solid var(--border);
  margin-bottom: 6px;
}

.confidence-badge.is-high {
  background: var(--green-soft);
  color: var(--green);
  border-color: #BBF7D0;
}

.confidence-badge.is-low {
  background: var(--amber-soft);
  color: var(--amber);
  border-color: #FDE68A;
}

.prediction-note {
  margin: 0;
  font-size: 0.82rem;
  color: var(--text-secondary);
}

.tensor-box {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}

.tensor-frame {
  width: 74px;
  height: 74px;
  border-radius: 7px;
  background: #111110;
  border: 1px solid var(--border-strong);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}

.tensor-frame img {
  width: 100%;
  height: 100%;
  image-rendering: pixelated;
  object-fit: contain;
}

.tensor-placeholder {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.72rem;
  color: #787872;
}

.tensor-caption {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.68rem;
  color: var(--text-muted);
}

/* Custom Probability Bars */
.probs-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 10px;
}

.prob-row {
  display: grid;
  grid-template-columns: 20px 1fr 56px;
  align-items: center;
  gap: 10px;
  margin-bottom: 7px;
}

.prob-label {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--text-secondary);
  text-align: center;
}

.prob-row.is-winner .prob-label {
  color: var(--accent);
}

.prob-track {
  height: 9px;
  border-radius: 999px;
  background: var(--bg);
  border: 1px solid var(--border);
  overflow: hidden;
}

.prob-fill {
  height: 100%;
  border-radius: 999px;
  background: #CBD5E1;
}

.prob-row.is-winner .prob-fill {
  background: var(--accent);
}

.prob-value {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.78rem;
  color: var(--text-secondary);
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.prob-row.is-winner .prob-value {
  color: var(--text);
  font-weight: 600;
}

/* KPI & Pipeline Cards */
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}

.kpi-label {
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--text-secondary);
  display: block;
  margin-bottom: 6px;
}

.kpi-value {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--text);
}

.step-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  height: 100%;
}

.step-num {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--accent);
}

.step-title {
  font-size: 0.94rem;
  font-weight: 600;
  margin: 6px 0 4px;
}

.step-desc {
  font-size: 0.83rem;
  color: var(--text-secondary);
  margin: 0;
}

.site-footer {
  margin-top: 28px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  color: var(--text-muted);
}
</style>
"""

POLARITY_OPTIONS: dict[str, PolarityMode] = {
    "Auto": "auto",
    "Dark ink": "light_bg",
    "Light ink": "dark_bg",
}


@st.cache_resource
def get_model():
    """Load and cache the trained Keras model."""
    return load_trained_model(DEFAULT_MODEL_PATH)


@st.cache_data
def load_saved_metrics() -> dict | None:
    """Load saved MNIST evaluation metrics if available."""
    if DEFAULT_METRICS_REPORT_PATH.is_file():
        return json.loads(DEFAULT_METRICS_REPORT_PATH.read_text(encoding="utf-8"))
    return None


def decode_data_url_to_array(data_url: str) -> np.ndarray:
    """Decode a canvas PNG data URL into an RGBA NumPy array."""
    _, b64_part = data_url.split(",", 1)
    image_bytes = base64.b64decode(b64_part)
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.array(img.convert("RGBA"))


def encode_preview_data_url(preview_28x28: np.ndarray) -> str:
    """Encode a 28x28 uint8 image as a base64 PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray(preview_28x28, mode="L").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def run_inference(
    model, image_array: np.ndarray, mode: PolarityMode, source_name: str
) -> dict:
    """Preprocess an image array, run CNN inference, and return result payload."""
    start = time.perf_counter()
    tensor, preview_28x28 = preprocess_image_with_preview(image_array, mode=mode)
    predicted_digit, confidence, probabilities = predict_digit(model, tensor)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)

    return {
        "digit": predicted_digit,
        "confidence": round(confidence, 2),
        "probabilities": [round(float(p) * 100.0, 2) for p in probabilities],
        "preview_url": encode_preview_data_url(preview_28x28),
        "latency_ms": elapsed_ms,
        "source": source_name,
    }


def record_history(result: dict) -> None:
    """Prepend a classification result to session history."""
    st.session_state.history.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Source": result["source"],
            "Digit": result["digit"],
            "Confidence (%)": result["confidence"],
            "Latency (ms)": result["latency_ms"],
        },
    )
    if len(st.session_state.history) > 25:
        st.session_state.history.pop()


def render_probability_bars(probabilities: list[float], winner: int | None) -> str:
    """Build crisp HTML horizontal bars for digits 0-9."""
    rows: list[str] = []
    for digit in range(10):
        prob = probabilities[digit] if digit < len(probabilities) else 0.0
        row_cls = "prob-row is-winner" if digit == winner else "prob-row"
        width = max(0.0, min(100.0, prob))
        rows.append(
            f'<div class="{row_cls}">'
            f'<span class="prob-label">{digit}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{width:.2f}%"></div></div>'
            f'<span class="prob-value">{prob:.1f}%</span>'
            f"</div>"
        )
    return "".join(rows)


def main() -> None:
    """Render the Streamlit web application."""
    st.markdown(WEBSITE_CSS, unsafe_allow_html=True)

    if "history" not in st.session_state:
        st.session_state.history = []
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_error" not in st.session_state:
        st.session_state.latest_error = None
    if "last_draw_seq" not in st.session_state:
        st.session_state.last_draw_seq = None

    saved_metrics = load_saved_metrics()
    model_ready = DEFAULT_MODEL_PATH.is_file()
    acc_badge = (
        f"CNN Ready · {saved_metrics['test_accuracy_pct']:.2f}%"
        if model_ready and saved_metrics
        else ("CNN Ready" if model_ready else "Model missing")
    )
    dot_cls = "status-dot" if model_ready else "status-dot is-error"

    # Top Navbar
    st.markdown(
        f"""
        <div class="site-navbar">
          <div class="site-brand">
            <span class="brand-mark" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 20 20" fill="none">
                <rect x="1.5" y="1.5" width="17" height="17" rx="4" stroke="currentColor" stroke-width="1.6"/>
                <path d="M7 7.5C7 6.67 7.67 6 8.5 6H11.5C12.33 6 13 6.67 13 7.5V12.5C13 13.33 12.33 14 11.5 14H8.5C7.67 14 7 13.33 7 12.5V7.5Z" stroke="currentColor" stroke-width="1.6"/>
              </svg>
            </span>
            <span class="brand-name">Numeral</span>
            <span class="brand-tag">MNIST CNN</span>
          </div>
          <div class="status-pill">
            <span class="{dot_cls}"></span>
            <span>{acc_badge}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_ready:
        st.error(
            f"Trained model not found at `{DEFAULT_MODEL_PATH}`. "
            "Run `python train_model.py` first."
        )
        st.stop()

    model = get_model()

    studio_tab, benchmarks_tab, pipeline_tab = st.tabs(
        ["Studio", "Benchmarks", "Pipeline & Architecture"]
    )

    # STUDIO TAB
    with studio_tab:
        st.markdown(
            '<h1 class="page-title">Handwritten Digit Recognition</h1>'
            '<p class="page-lead">Draw a digit on the pad or upload an image file. '
            "Inputs are normalized to a centered 28&times;28 grayscale tensor before classification.</p>",
            unsafe_allow_html=True,
        )

        left_col, right_col = st.columns([1.05, 0.95], gap="large")

        with left_col:
            with st.container(border=True):
                input_mode = st.segmented_control(
                    "Input mode",
                    options=["Draw Pad", "Upload Image"],
                    default="Draw Pad",
                    label_visibility="collapsed",
                )

                if input_mode == "Draw Pad":
                    draw_state = render_draw_pad(key="numeral_draw_pad")
                    drawing = draw_state.get("drawing") if draw_state else None
                    if isinstance(drawing, dict):
                        seq = drawing.get("seq")
                        if seq is not None and seq != st.session_state.last_draw_seq:
                            st.session_state.last_draw_seq = seq
                            image_data = drawing.get("imageData")
                            source = str(drawing.get("source") or "Draw Pad")
                            if image_data:
                                try:
                                    arr = decode_data_url_to_array(image_data)
                                    res = run_inference(
                                        model, arr, mode="light_bg", source_name=source
                                    )
                                    st.session_state.latest_result = res
                                    st.session_state.latest_error = None
                                    record_history(res)
                                except Exception as exc:
                                    st.session_state.latest_error = str(exc)
                            else:
                                st.session_state.latest_result = None
                                st.session_state.latest_error = None
                else:
                    uploaded_file = st.file_uploader(
                        "Upload a handwritten digit image",
                        type=["png", "jpg", "jpeg", "webp", "bmp"],
                    )
                    polarity_label = st.segmented_control(
                        "Background polarity",
                        options=list(POLARITY_OPTIONS.keys()),
                        default="Auto",
                    )
                    polarity_mode = POLARITY_OPTIONS[polarity_label or "Auto"]

                    if uploaded_file is not None:
                        try:
                            with Image.open(uploaded_file) as pil_img:
                                preview_img = pil_img.convert("RGBA")
                            st.image(preview_img, width=220)
                            if st.button(
                                "Classify Image",
                                type="primary",
                                width="stretch",
                            ):
                                arr = np.array(preview_img)
                                res = run_inference(
                                    model,
                                    arr,
                                    mode=polarity_mode,
                                    source_name=uploaded_file.name,
                                )
                                st.session_state.latest_result = res
                                st.session_state.latest_error = None
                                record_history(res)
                        except (ValueError, UnidentifiedImageError) as exc:
                            st.session_state.latest_error = str(exc)

        with right_col:
            with st.container(border=True):
                res = st.session_state.latest_result
                latency_text = f"{res['latency_ms']:.1f} ms" if res else "Idle"

                st.markdown(
                    f'<div class="card-heading"><h3>Classification</h3>'
                    f'<span class="mono-hint">{latency_text}</span></div>',
                    unsafe_allow_html=True,
                )

                if res:
                    digit_text = str(res["digit"])
                    conf = res["confidence"]
                    badge_cls = (
                        "confidence-badge is-high"
                        if conf >= 80.0
                        else "confidence-badge is-low"
                    )
                    badge_text = f"{conf:.2f}% confidence"
                    note_text = (
                        "High-confidence match against MNIST features."
                        if conf >= 80.0
                        else "Moderate or ambiguous confidence. Check the 28&times;28 preview."
                    )
                    tensor_inner = f'<img src="{res["preview_url"]}" alt="28x28 CNN input" />'
                    probs = res["probabilities"]
                    winner = res["digit"]
                else:
                    digit_text = "&mdash;"
                    badge_cls = "confidence-badge"
                    badge_text = "Waiting for input"
                    note_text = "Draw or upload a digit to inspect class probabilities."
                    tensor_inner = '<span class="tensor-placeholder">28&times;28</span>'
                    probs = [0.0] * 10
                    winner = None

                st.markdown(
                    f"""
                    <div class="prediction-hero">
                      <div class="prediction-main">
                        <div class="prediction-digit">{digit_text}</div>
                        <div>
                          <div class="{badge_cls}">{badge_text}</div>
                          <p class="prediction-note">{note_text}</p>
                        </div>
                      </div>
                      <div class="tensor-box">
                        <div class="tensor-frame">{tensor_inner}</div>
                        <span class="tensor-caption">CNN Input (28&times;28&times;1)</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.session_state.latest_error:
                    st.error(st.session_state.latest_error)

                bars_html = render_probability_bars(probs, winner)
                st.markdown(
                    f"""
                    <div class="probs-header">
                      <span>Class Probabilities</span>
                      <span class="mono-hint">Softmax (%)</span>
                    </div>
                    {bars_html}
                    """,
                    unsafe_allow_html=True,
                )

        # Recent Checks History
        with st.container(border=True):
            hist_head_left, hist_head_right = st.columns([3, 1])
            with hist_head_left:
                st.markdown(
                    '<div class="card-heading"><h3>Recent Checks</h3></div>',
                    unsafe_allow_html=True,
                )
            if st.session_state.history:
                history_df = pd.DataFrame(st.session_state.history)
                with hist_head_right:
                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        st.download_button(
                            "Export CSV",
                            data=history_df.to_csv(index=False).encode("utf-8"),
                            file_name="digit_classifications.csv",
                            mime="text/csv",
                            width="stretch",
                        )
                    with btn_c2:
                        if st.button("Clear", width="stretch"):
                            st.session_state.history = []
                            st.rerun()
                st.dataframe(history_df, width="stretch", hide_index=True)
            else:
                st.caption("No classifications recorded in this session yet.")

    # BENCHMARKS TAB
    with benchmarks_tab:
        st.markdown(
            '<h1 class="page-title">Model Benchmarks</h1>'
            '<p class="page-lead">Evaluation metrics measured on the official MNIST test split (10,000 unseen images).</p>',
            unsafe_allow_html=True,
        )

        if saved_metrics:
            k1, k2, k3, k4 = st.columns(4)
            macro_f1 = saved_metrics["classification_report"]["macro avg"]["f1-score"]
            kpis = [
                ("Test Accuracy", f"{saved_metrics['test_accuracy_pct']:.2f}%"),
                ("Test Loss", f"{saved_metrics['test_loss']:.4f}"),
                ("Macro F1-Score", f"{macro_f1:.4f}"),
                ("Test Samples", f"{saved_metrics['test_samples']:,}"),
            ]
            for col, (label, val) in zip((k1, k2, k3, k4), kpis):
                col.markdown(
                    f'<div class="kpi-card"><span class="kpi-label">{label}</span>'
                    f'<span class="kpi-value">{val}</span></div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            cm_col, tbl_col = st.columns(2, gap="large")
            with cm_col:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-heading"><h3>Confusion Matrix</h3>'
                        '<span class="mono-hint">MNIST 10&times;10</span></div>',
                        unsafe_allow_html=True,
                    )
                    if DEFAULT_CONFUSION_MATRIX_PATH.is_file():
                        st.image(
                            str(DEFAULT_CONFUSION_MATRIX_PATH),
                            width="stretch",
                        )
            with tbl_col:
                with st.container(border=True):
                    st.markdown(
                        '<div class="card-heading"><h3>Per-Class Metrics</h3>'
                        '<span class="mono-hint">Digits 0–9</span></div>',
                        unsafe_allow_html=True,
                    )
                    rows = []
                    for d in range(10):
                        cls = saved_metrics["classification_report"][str(d)]
                        rows.append(
                            {
                                "Digit": str(d),
                                "Precision (%)": round(cls["precision"] * 100, 2),
                                "Recall (%)": round(cls["recall"] * 100, 2),
                                "F1-Score (%)": round(cls["f1-score"] * 100, 2),
                                "Support": int(cls["support"]),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(rows), width="stretch", hide_index=True
                    )
        else:
            st.info(
                "Evaluation metrics not found. Run `python evaluate_model.py` to generate reports."
            )

    # PIPELINE TAB
    with pipeline_tab:
        st.markdown(
            '<h1 class="page-title">Preprocessing Pipeline &amp; Architecture</h1>'
            '<p class="page-lead">How raw user input is normalized to match MNIST distribution before CNN inference.</p>',
            unsafe_allow_html=True,
        )

        steps = [
            (
                "01",
                "Grayscale & Alpha",
                "Converts 2D, RGB, or RGBA images to grayscale while compositing transparent regions onto white.",
            ),
            (
                "02",
                "Adaptive Polarity",
                "Applies a 5×5 Gaussian blur and Otsu thresholding, detecting light or dark backgrounds via border medians.",
            ),
            (
                "03",
                "Noise & Framing",
                "Filters small stray specks via connected components, crops tight bounds, and scales the longest edge to 20px.",
            ),
            (
                "04",
                "Center-of-Mass & CNN",
                "Aligns the digit center of mass inside a 28×28 canvas, normalizes to [0, 1], and runs the Conv2D classifier.",
            ),
        ]
        s_cols = st.columns(4)
        for col, (num, title, desc) in zip(s_cols, steps):
            col.markdown(
                f'<div class="step-card"><span class="step-num">{num}</span>'
                f'<div class="step-title">{title}</div>'
                f'<p class="step-desc">{desc}</p></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><h3>CNN Layer Stack</h3>'
                '<span class="mono-hint">TensorFlow / Keras</span></div>',
                unsafe_allow_html=True,
            )
            arch_df = pd.DataFrame(
                [
                    {"Layer": "Input", "Configuration": "Grayscale tensor", "Output Shape": "(28, 28, 1)"},
                    {"Layer": "Conv2D + Pool 1", "Configuration": "32 filters, 3×3 ReLU, 2×2 MaxPool", "Output Shape": "(13, 13, 32)"},
                    {"Layer": "Conv2D + Pool 2", "Configuration": "64 filters, 3×3 ReLU, 2×2 MaxPool", "Output Shape": "(5, 5, 64)"},
                    {"Layer": "Dense + Dropout", "Configuration": "128 units ReLU, Dropout 0.3", "Output Shape": "(128,)"},
                    {"Layer": "Output", "Configuration": "10 units Softmax", "Output Shape": "(10,)"},
                ]
            )
            st.dataframe(arch_df, width="stretch", hide_index=True)

    st.markdown(
        '<div class="site-footer">'
        "<span>Numeral &middot; Handwritten Digit Classification</span>"
        '<span class="mono-hint">OpenCV &middot; TensorFlow &middot; Streamlit</span>'
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
