"""Streamlit web application for Baby Cry Classification using Speaker-ID features."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import N_MFCC, SAMPLE_RATE, extract_features_from_waveform, load_and_preprocess

DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
CM_PATH = MODELS_DIR / "confusion_matrix.png"

CRY_DESCRIPTIONS = {
    "hunger": "Rhythmic, rising-falling cry pattern often associated with feeding needs.",
    "pain": "High-pitched, sharp, sudden-onset bursts indicating acute discomfort or pain.",
    "discomfort": "Intermittent mid-pitched fussing or whimpering (e.g., wet diaper, temperature).",
    "tiredness": "Lower-pitched, descending drawls with slower cadence indicating fatigue.",
    "belly_pain": "Strained, fluctuating cries with rapid tremolo/warble (colic or gas).",
    "burping": "Short, rhythmic cries with pauses often indicating trapped air or need to burp.",
}

CRY_ICONS = {
    "hunger": "🍼",
    "pain": "🚨",
    "discomfort": "😣",
    "tiredness": "😴",
    "belly_pain": "🩹",
    "burping": "🫧",
}

DARK_BG = "#060913"
CARD_BG = "#0d1324"
ACCENT_BLUE = "#38bdf8"
ELECTRIC_BLUE = "#2563eb"
TEXT_LIGHT = "#e2e8f0"
MUTED_SLATE = "#334155"


def inject_black_blue_theme() -> None:
    """Apply custom black-and-blue styling across cards, headers, and widgets."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #0f1c3f 0%, #060913 55%, #03050a 100%);
            color: #f1f5f9;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090e1d 0%, #050811 100%);
            border-right: 1px solid #1e3a8a;
        }
        .bb-hero {
            background: linear-gradient(135deg, #0b132b 0%, #0f1f4b 100%);
            border: 1px solid #1d4ed8;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 30px rgba(37, 99, 235, 0.16);
        }
        .bb-hero h1 {
            margin: 0;
            font-size: 1.75rem;
            color: #f8fafc;
        }
        .bb-hero p {
            margin: 0.4rem 0 0 0;
            color: #93c5fd;
            font-size: 0.96rem;
        }
        .bb-pred-card {
            background: linear-gradient(145deg, #0b1328 0%, #0e1e45 100%);
            border: 1px solid #38bdf8;
            border-radius: 14px;
            padding: 1.25rem;
            box-shadow: 0 0 24px rgba(56, 189, 248, 0.18);
        }
        .bb-pred-title {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #7dd3fc;
            margin-bottom: 0.35rem;
        }
        .bb-pred-label {
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.4rem;
        }
        .bb-pred-conf {
            font-size: 1.15rem;
            font-weight: 600;
            color: #38bdf8;
            margin-bottom: 0.65rem;
        }
        .bb-pred-desc {
            font-size: 0.9rem;
            color: #cbd5e1;
            line-height: 1.45;
        }
        div[data-testid="stMetric"] {
            background-color: #0d1324;
            border: 1px solid #1e3a8a;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts():
    """Load trained classifier and feature scaler from disk."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_metrics() -> dict | None:
    """Load saved evaluation metrics JSON if available."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def format_label(label: str) -> str:
    """Convert snake_case class names to readable title case."""
    return label.replace("_", " ").title()


def compute_acoustic_summary(y: np.ndarray, sr: int) -> dict[str, float]:
    """Compute interpretable acoustic summary metrics for display."""
    f0 = librosa.yin(y, fmin=100.0, fmax=1000.0, sr=sr)
    voiced = f0[(~np.isnan(f0)) & (f0 >= 100.0) & (f0 <= 950.0)]
    f0_median = float(np.median(voiced)) if len(voiced) > 0 else 0.0
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
    return {
        "f0_hz": f0_median,
        "centroid_hz": centroid,
        "zcr": zcr,
    }


def plot_waveform(y: np.ndarray, sr: int) -> plt.Figure:
    """Render a black-and-blue time-domain waveform plot."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    librosa.display.waveshow(y, sr=sr, ax=ax, color=ACCENT_BLUE)
    ax.set_title("Time-Domain Waveform (3s Preprocessed)", fontsize=11, fontweight="bold", color=ACCENT_BLUE)
    ax.set_xlabel("Time (s)", color=TEXT_LIGHT)
    ax.set_ylabel("Normalized Amplitude", color=TEXT_LIGHT)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#1e3a8a")
    ax.grid(alpha=0.2, color="#3b82f6")
    plt.tight_layout()
    return fig


def plot_mfcc_spectrogram(y: np.ndarray, sr: int) -> plt.Figure:
    """Render a black-and-blue MFCC spectrogram plot."""
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    img = librosa.display.specshow(mfccs, sr=sr, x_axis="time", ax=ax, cmap="YlGnBu_r")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f")
    cbar.ax.tick_params(colors="#94a3b8")
    ax.set_title(f"MFCC Spectrogram ({N_MFCC} Coefficients)", fontsize=11, fontweight="bold", color=ACCENT_BLUE)
    ax.set_xlabel("Time (s)", color=TEXT_LIGHT)
    ax.set_ylabel("MFCC Index", color=TEXT_LIGHT)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#1e3a8a")
    plt.tight_layout()
    return fig


def plot_probabilities(classes: list[str], probs: np.ndarray, predicted_class: str) -> plt.Figure:
    """Render a black-and-blue horizontal probability bar chart."""
    prob_df = pd.DataFrame(
        {
            "Cry Category": [format_label(c) for c in classes],
            "Probability": probs,
        }
    ).sort_values("Probability", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 3.1))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    colors = [
        ACCENT_BLUE if label == format_label(predicted_class) else "#1e3a8a"
        for label in prob_df["Cry Category"]
    ]
    bars = ax.barh(prob_df["Cry Category"], prob_df["Probability"] * 100, color=colors, edgecolor="#38bdf8", linewidth=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probability (%)", color=TEXT_LIGHT)
    ax.set_title("5-Class Probability Distribution", fontsize=11, fontweight="bold", color=ACCENT_BLUE)
    ax.tick_params(colors=TEXT_LIGHT)
    for spine in ax.spines.values():
        spine.set_color("#1e3a8a")
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}%",
            va="center",
            fontsize=9,
            color=TEXT_LIGHT,
        )
    ax.grid(axis="x", alpha=0.2, color="#3b82f6")
    plt.tight_layout()
    return fig


def render_sidebar(metrics: dict | None) -> None:
    """Render the sidebar with project overview, metrics, and confusion matrix."""
    with st.sidebar:
        st.markdown("## 👶 Speaker-ID Cry AI")
        st.markdown(
            """
            Adapts **Speaker Identification** vocal-tract acoustics to classify infant cries:
            - **40 MFCCs + Δ + ΔΔ** (vocal tract timbre)
            - **Chroma & Spectral Contrast** (harmonics)
            - **Spectral Centroid & ZCR** (brightness)
            - **YIN F0 Pitch** (fundamental frequency)
            """
        )

        st.divider()
        st.subheader("📊 Model Evaluation")
        if metrics:
            col1, col2 = st.columns(2)
            col1.metric("Best Model", metrics["best_model"].split()[0])
            col2.metric("Test Accuracy", f"{metrics['best_test_accuracy'] * 100:.1f}%")
            st.caption(
                f"**Selected:** {metrics['best_model']} | "
                f"5-Fold CV: **{metrics['best_cv_accuracy'] * 100:.1f}%** | "
                f"Samples: **{metrics['num_samples']}**"
            )

            comparison_rows = [
                {
                    "Model": name,
                    "Test Acc": f"{vals['test_accuracy'] * 100:.1f}%",
                    "CV Acc": f"{vals['cv_accuracy'] * 100:.1f}%",
                }
                for name, vals in metrics.get("models", {}).items()
            ]
            if comparison_rows:
                st.dataframe(
                    pd.DataFrame(comparison_rows),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("Run `python src/train.py` to generate evaluation metrics.")

        if CM_PATH.exists():
            st.subheader("Confusion Matrix")
            st.image(str(CM_PATH), use_container_width=True)


def get_available_demo_categories() -> dict[str, list[Path]]:
    """Return mapping of category name -> sorted list of .wav files in data/raw/."""
    categories: dict[str, list[Path]] = {}
    if not DATA_DIR.exists():
        return categories
    for sub in sorted(DATA_DIR.iterdir()):
        if sub.is_dir():
            wavs = sorted(sub.glob("*.wav"))
            if wavs:
                categories[sub.name] = wavs
    return categories


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Baby Cry Classification | Speaker-ID",
        page_icon="👶",
        layout="wide",
    )
    inject_black_blue_theme()

    model, scaler = load_artifacts()
    metrics = load_metrics()
    render_sidebar(metrics)

    st.markdown(
        """
        <div class="bb-hero">
            <h1>👶 Baby Cry Classification Using Speaker Identification</h1>
            <p>Switch between built-in cry categories for instant demonstration, upload a .wav clip, or record live from your microphone.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None or scaler is None:
        st.error("Model artifacts not found in `models/`. Please run `python src/train.py` first.")
        return

    mode = st.radio(
        "Select Audio Input Mode",
        options=[
            "🎛️ Category Demo Switcher",
            "📁 Upload .wav File",
            "🎙️ Live Microphone",
        ],
        horizontal=True,
    )

    audio_bytes: bytes | None = None
    source_label = ""

    if mode == "🎛️ Category Demo Switcher":
        demo_map = get_available_demo_categories()
        if not demo_map:
            st.warning("No sample .wav files found in `data/raw/`. Run `python src/generate_dummy_data.py`.")
            return

        cat_keys = list(demo_map.keys())
        c1, c2, c3 = st.columns([2, 1.5, 1])
        with c1:
            selected_cat = st.selectbox(
                "Switch Cry Category",
                options=cat_keys,
                format_func=lambda k: f"{CRY_ICONS.get(k, '🔊')} {format_label(k)}",
            )
        wav_list = demo_map[selected_cat]
        with c2:
            if "demo_sample_idx" not in st.session_state:
                st.session_state.demo_sample_idx = 0
            sample_names = [p.name for p in wav_list]
            default_idx = st.session_state.demo_sample_idx % len(sample_names)
            selected_name = st.selectbox("Sample Variation", options=sample_names, index=default_idx)
        with c3:
            st.write("")
            st.write("")
            if st.button("🎲 Randomize Variation", use_container_width=True):
                st.session_state.demo_sample_idx = random.randint(0, len(wav_list) - 1)
                st.rerun()

        chosen_path = demo_map[selected_cat][sample_names.index(selected_name)]
        audio_bytes = chosen_path.read_bytes()
        source_label = f"Demo Module → **{format_label(selected_cat)}** (`{chosen_path.name}`)"

    elif mode == "📁 Upload .wav File":
        uploaded_file = st.file_uploader(
            "Upload Baby Cry Audio (.wav)",
            type=["wav"],
            help="Upload a .wav audio clip (automatically trimmed and standardized to 3 seconds at 22,050 Hz).",
        )
        if uploaded_file is not None:
            audio_bytes = uploaded_file.getvalue()
            source_label = f"Uploaded File: `{uploaded_file.name}`"

    else:
        recorded_audio = st.audio_input("Record Live Microphone Audio")
        if recorded_audio is not None:
            audio_bytes = recorded_audio.getvalue()
            source_label = "Live Microphone Recording"

    if audio_bytes is None:
        st.info("👆 Select a category in the Demo Switcher, upload a `.wav` file, or record audio to run inference.")
        return

    st.markdown(f"**Active Input:** {source_label}")
    st.audio(audio_bytes, format="audio/wav")

    with st.spinner("Extracting speaker-ID acoustic features and running inference..."):
        y, sr = load_and_preprocess(audio_bytes, sample_rate=SAMPLE_RATE)
        feature_vec = extract_features_from_waveform(y, sr).reshape(1, -1)
        scaled_vec = scaler.transform(feature_vec)

        probs = model.predict_proba(scaled_vec)[0]
        classes = list(model.classes_)
        best_idx = int(np.argmax(probs))
        predicted_class = classes[best_idx]
        confidence = float(probs[best_idx])
        acoustic_info = compute_acoustic_summary(y, sr)

    st.divider()
    st.subheader("🎯 Prediction & Acoustic Profile")
    pred_col1, pred_col2 = st.columns([1, 1.45])

    with pred_col1:
        icon = CRY_ICONS.get(predicted_class, "🔊")
        desc = CRY_DESCRIPTIONS.get(predicted_class, "")
        st.markdown(
            f"""
            <div class="bb-pred-card">
                <div class="bb-pred-title">Predicted Cry Category</div>
                <div class="bb-pred-label">{icon} {format_label(predicted_class)}</div>
                <div class="bb-pred-conf">Confidence: {confidence * 100:.1f}%</div>
                <div class="bb-pred-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        m1, m2, m3 = st.columns(3)
        m1.metric("Median F0", f"{acoustic_info['f0_hz']:.0f} Hz")
        m2.metric("Centroid", f"{acoustic_info['centroid_hz']:.0f} Hz")
        m3.metric("ZCR", f"{acoustic_info['zcr']:.3f}")

    with pred_col2:
        fig_prob = plot_probabilities(classes, probs, predicted_class)
        st.pyplot(fig_prob)
        plt.close(fig_prob)

    st.divider()
    st.subheader("🔊 Acoustic Diagnostics")
    diag_col1, diag_col2 = st.columns(2)
    with diag_col1:
        fig_wave = plot_waveform(y, sr)
        st.pyplot(fig_wave)
        plt.close(fig_wave)
    with diag_col2:
        fig_mfcc = plot_mfcc_spectrogram(y, sr)
        st.pyplot(fig_mfcc)
        plt.close(fig_mfcc)


if __name__ == "__main__":
    main()
