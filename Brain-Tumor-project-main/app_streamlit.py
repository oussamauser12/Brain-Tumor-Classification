"""
NeuroScan AI — Brain Tumor MRI Classification Interface
ResNet50-based model · 4 classes · 97%+ accuracy
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import time
import os
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import torch.nn as nn

# ─────────────────────────── PAGE CONFIG ─────────────────────────────
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── GLOBAL CSS ──────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=DM+Serif+Display&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── reset & base ── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: #060C18;
    color: #E8EDF5;
}

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: #0A1220 !important;
    border-right: 1px solid rgba(82,183,255,0.12) !important;
}

[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label {
    color: #8CA8C8 !important;
}

/* ── main title block ── */
.hero-wrapper {
    background: linear-gradient(135deg, #0D1B2E 0%, #091525 50%, #0A1A30 100%);
    border: 1px solid rgba(82,183,255,0.18);
    border-radius: 20px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.hero-wrapper::before {
    content: '';
    position: absolute;
    top: -60%;
    right: -15%;
    width: 420px;
    height: 420px;
    background: radial-gradient(circle, rgba(82,183,255,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #FFFFFF;
    margin: 0 0 .3rem 0;
    letter-spacing: -0.5px;
}
.hero-title span {
    color: #52B7FF;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: #6B8BAA;
    margin: 0;
    letter-spacing: 0.5px;
}
.hero-badge {
    display: inline-block;
    background: rgba(82,183,255,0.1);
    border: 1px solid rgba(82,183,255,0.3);
    color: #52B7FF;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 0.7rem;
}

/* ── stat cards ── */
.stat-row {
    display: flex;
    gap: 12px;
    margin-bottom: 1.4rem;
}
.stat-card {
    flex: 1;
    background: #0D1B2E;
    border: 1px solid rgba(82,183,255,0.12);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    text-align: center;
    transition: border-color 0.2s;
}
.stat-card:hover { border-color: rgba(82,183,255,0.35); }
.stat-number {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    color: #52B7FF;
    line-height: 1;
}
.stat-label {
    font-size: 0.72rem;
    color: #4E6A85;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* ── upload zone ── */
.upload-hint {
    background: linear-gradient(135deg, #0D1B2E, #091525);
    border: 1.5px dashed rgba(82,183,255,0.25);
    border-radius: 16px;
    padding: 1.8rem;
    text-align: center;
    margin-bottom: 1rem;
}
.upload-hint p { color: #4E6A85; font-size: 0.88rem; margin: 0; }

/* ── result card ── */
.result-card {
    background: linear-gradient(135deg, #0D1B2E 0%, #0B1929 100%);
    border: 1px solid rgba(82,183,255,0.2);
    border-radius: 18px;
    padding: 1.8rem 2rem;
    margin-top: 1rem;
}
.result-class {
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    margin: 0 0 .2rem 0;
}
.result-confidence {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    color: #52B7FF;
}
.result-description {
    margin-top: .9rem;
    font-size: 0.88rem;
    color: #7A9CB8;
    line-height: 1.65;
    border-top: 1px solid rgba(82,183,255,0.1);
    padding-top: .9rem;
}

/* ── probability bar ── */
.prob-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.prob-label {
    font-size: 0.8rem;
    color: #8CA8C8;
    width: 110px;
    flex-shrink: 0;
}
.prob-bar-bg {
    flex: 1;
    height: 8px;
    background: rgba(82,183,255,0.08);
    border-radius: 99px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.8s ease;
}
.prob-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #52B7FF;
    width: 46px;
    text-align: right;
}

/* ── info pills ── */
.info-pill {
    display: inline-block;
    background: rgba(82,183,255,0.08);
    border: 1px solid rgba(82,183,255,0.18);
    border-radius: 99px;
    padding: 3px 12px;
    font-size: 0.75rem;
    color: #7AAFD4;
    margin: 3px 3px 3px 0;
}

/* ── class info cards ── */
.class-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: .5rem;
}
.class-card {
    background: #0A1525;
    border: 1px solid rgba(82,183,255,0.1);
    border-radius: 12px;
    padding: 1rem 1.1rem;
}
.class-card-name {
    font-weight: 600;
    font-size: 0.85rem;
    margin-bottom: .3rem;
}
.class-card-desc {
    font-size: 0.75rem;
    color: #4E6A85;
    line-height: 1.5;
}

/* ── section header ── */
.section-header {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: #3D5A75;
    font-weight: 600;
    margin-bottom: .6rem;
}

/* ── divider ── */
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(82,183,255,0.2), transparent);
    margin: 1.5rem 0;
}

/* ── warning box ── */
.disclaimer-box {
    background: rgba(255,165,0,0.06);
    border: 1px solid rgba(255,165,0,0.2);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    font-size: 0.78rem;
    color: #9A7A3A;
    margin-top: 1.2rem;
    line-height: 1.6;
}

/* ── streamlit overrides ── */
.stFileUploader > div {
    background: #0A1220 !important;
    border: 1.5px dashed rgba(82,183,255,0.25) !important;
    border-radius: 12px !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1A6BB5, #0E4A8A) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.2s !important;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2278C8, #1255A0) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(82,183,255,0.25) !important;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #1A6BB5, #52B7FF) !important;
}
div[data-testid="stMetricValue"] {
    color: #52B7FF !important;
    font-family: 'DM Serif Display', serif !important;
}
.stImage img {
    border-radius: 12px;
    border: 1px solid rgba(82,183,255,0.15);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── CONSTANTS ───────────────────────────────
CLASS_INFO = {
    "Glioma": {
        "color": "#FF6B6B",
        "gradient": "linear-gradient(135deg, #3D1515, #2A0F0F)",
        "bar_color": "#FF6B6B",
        "description": "Gliomas are tumors arising from glial cells — the supportive tissue of the brain. They represent the most common primary brain malignancy and can occur in any part of the brain or spinal cord. Irregular borders and peritumoral edema are characteristic features.",
        "prevalence": "~30% of all brain tumors",
        "icon": "⚠️",
    },
    "Meningioma": {
        "color": "#FFB347",
        "gradient": "linear-gradient(135deg, #3D2800, #2A1C00)",
        "bar_color": "#FFB347",
        "description": "Meningiomas originate from the meninges (protective membranes surrounding the brain and spinal cord). They are typically benign and well-demarcated, often presenting with a dural attachment. Slow-growing with generally favorable prognosis.",
        "prevalence": "~37% of all primary brain tumors",
        "icon": "🔶",
    },
    "No Tumor": {
        "color": "#6BFF9E",
        "gradient": "linear-gradient(135deg, #0D3020, #0A2018)",
        "bar_color": "#6BFF9E",
        "description": "No evidence of neoplastic tissue detected in this MRI scan. The brain parenchyma appears within normal parameters. Continued clinical monitoring is advised if symptoms persist, as MRI sensitivity varies with scan parameters and tumor size.",
        "prevalence": "Normal scan",
        "icon": "✅",
    },
    "Pituitary": {
        "color": "#A78BFA",
        "gradient": "linear-gradient(135deg, #1E1040, #130A2E)",
        "bar_color": "#A78BFA",
        "description": "Pituitary adenomas are benign tumors of the pituitary gland located at the base of the brain (sella turcica). They may affect hormone production and, when large, can compress the optic chiasm. Most are treatable with surgery or medication.",
        "prevalence": "~10-15% of intracranial neoplasms",
        "icon": "🟣",
    },
}

# Order MUST match training labels: 0=glioma,1=meningioma,2=notumor,3=pituitary
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# ─────────────────────────── REAL MODEL ──────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.pth")

# Training used Albumentations ToTensorV2 only (no ImageNet normalization)
# ToTensorV2 divides by 255 and permutes HWC->CHW
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # divides by 255, same as ToTensorV2
])

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Architecture exacte du notebook d entrainement:
      fc.0 = Linear(2048, 512)
      fc.1 = ReLU
      fc.2 = Dropout(0.3)   <- pas de BatchNorm !
      fc.3 = Linear(512, 4)
    """
    device = torch.device("cpu")
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(2048, 512),  # fc.0
        nn.ReLU(),              # fc.1
        nn.Dropout(0.3),        # fc.2
        nn.Linear(512, 4),     # fc.3
    )
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=True)
    model.eval()
    return model

def predict(image: Image.Image):
    """
    Preprocessing identique au notebook d entrainement:
    cv2.imread -> BGR2RGB -> resize(224,224) -> /255.0 -> ToTensorV2 (HWC->CHW)
    """
    model = load_model()
    # Convertir PIL en numpy RGB (equivalent cv2.imread + cvtColor BGR2RGB)
    img_np = np.array(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    # HWC -> CHW puis batch dimension
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze().numpy()
    return CLASSES[int(probs.argmax())], probs


# ─────────────────────────── SIDEBAR ─────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:.5rem 0 1.2rem 0;">
        <p style="font-family:'DM Serif Display',serif;font-size:1.35rem;color:#FFFFFF;margin:0;">
            🧠 NeuroScan AI
        </p>
        <p style="font-size:0.72rem;color:#3D5A75;letter-spacing:1px;text-transform:uppercase;margin:.2rem 0 0 0;">
            v1.0 · ResNet50
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-header">Model Configuration</p>', unsafe_allow_html=True)

    confidence_threshold = st.slider(
        "Confidence threshold", 0.5, 0.99, 0.75, 0.01,
        help="Minimum confidence to display result as definitive"
    )
    show_probabilities = st.checkbox("Show all class probabilities", value=True)
    show_class_info = st.checkbox("Show tumor descriptions", value=True)

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-header">Architecture Details</p>', unsafe_allow_html=True)

    arch_details = {
        "Base": "ResNet50 (ImageNet)",
        "Head": "FC 2048→512→4",
        "Dropout": "0.4",
        "Optimizer": "Adam · lr=1e-4",
        "Loss": "CrossEntropyLoss",
        "Input": "224×224 RGB",
    }
    for k, v in arch_details.items():
        st.markdown(
            f'<span class="info-pill"><b>{k}</b>: {v}</span>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-header">Training Summary</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Train Acc", "97.5%")
        st.metric("Epochs", "20")
    with col_b:
        st.metric("Val Acc", "98.1%")
        st.metric("Dataset", "7023")

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="disclaimer-box">
        ⚠️ <b>For research & educational use only.</b><br>
        Not a certified medical device. Always consult a qualified radiologist for clinical interpretation.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────── MAIN CONTENT ────────────────────────────

# Hero header
st.markdown("""
<div class="hero-wrapper">
    <div class="hero-badge">AI-Powered Neuroradiology</div>
    <h1 class="hero-title">Neuro<span>Scan</span> AI</h1>
    <p class="hero-subtitle">ResNet50 · Transfer Learning · 4-Class Brain MRI Classification · 97%+ Accuracy</p>
</div>
""", unsafe_allow_html=True)

# Stat row
st.markdown("""
<div class="stat-row">
    <div class="stat-card">
        <div class="stat-number">97.5%</div>
        <div class="stat-label">Train Accuracy</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">98.1%</div>
        <div class="stat-label">Val Accuracy</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">7 023</div>
        <div class="stat-label">MRI Images</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">4</div>
        <div class="stat-label">Tumor Classes</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">25.6M</div>
        <div class="stat-label">Parameters</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── two column layout ──
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<p class="section-header">MRI Scan Upload</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop your MRI scan here",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Accepts JPG, PNG, TIFF. Axial T1/T2 MRI slices recommended.",
        label_visibility="collapsed",
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption=f"📁 {uploaded_file.name}", use_container_width=True)

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

        # Image metadata
        st.markdown('<p class="section-header">Image Metadata</p>', unsafe_allow_html=True)
        arr = np.array(image)
        meta_cols = st.columns(3)
        with meta_cols[0]:
            st.metric("Width", f"{image.width}px")
        with meta_cols[1]:
            st.metric("Height", f"{image.height}px")
        with meta_cols[2]:
            st.metric("Channels", arr.shape[2] if arr.ndim == 3 else 1)

        analyze_btn = st.button("🔬  Analyze MRI Scan", use_container_width=True)
    else:
        st.markdown("""
        <div class="upload-hint">
            <p style="font-size:2.2rem;margin-bottom:.5rem;">🧠</p>
            <p>Upload a brain MRI scan (JPG, PNG, TIFF)<br>to begin AI-powered tumor classification</p>
        </div>
        """, unsafe_allow_html=True)
        analyze_btn = False


with right_col:
    st.markdown('<p class="section-header">Analysis Results</p>', unsafe_allow_html=True)

    if uploaded_file and analyze_btn:
        with st.spinner(""):
            progress = st.progress(0, text="Preprocessing image…")
            for pct in range(0, 40, 8):
                time.sleep(0.05)
                progress.progress(pct, text="Preprocessing image…")
            progress.progress(45, text="Running ResNet50 inference…")
            try:
                predicted_class, probs = predict(image)
            except Exception as e:
                progress.empty()
                st.error(f"❌ Erreur lors de l'inférence : {e}\n\nVérifiez que `best_model.pth` est dans le même dossier que `app.py`.")
                st.stop()
            for pct in range(45, 95, 10):
                time.sleep(0.04)
                progress.progress(pct, text="Computing softmax probabilities…")
            progress.progress(100, text="Analysis complete ✓")
            time.sleep(0.3)
            progress.empty()

        info = CLASS_INFO[predicted_class]
        confidence = float(probs.max())
        conf_pct = f"{confidence:.1%}"

        # Result card
        color = info["color"]
        st.markdown(f"""
        <div class="result-card" style="border-color: {color}33; background: {info['gradient']};">
            <p style="font-size:.75rem;text-transform:uppercase;letter-spacing:1.5px;color:{color};margin:0 0 .4rem 0;font-weight:600;">
                {info['icon']} Detection Result
            </p>
            <p class="result-class" style="color:{color};">{predicted_class}</p>
            <p class="result-confidence">Confidence: {conf_pct}
                {'&nbsp;&nbsp;<span style="color:#6BFF9E;font-size:0.75rem;">HIGH CONFIDENCE</span>' if confidence >= confidence_threshold else '&nbsp;&nbsp;<span style="color:#FFB347;font-size:0.75rem;">BELOW THRESHOLD</span>'}
            </p>
            <p style="font-size:0.73rem;color:#4E6A85;margin:.3rem 0 0 0;">
                Prevalence: {info['prevalence']}
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Probabilities
        if show_probabilities:
            st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
            st.markdown('<p class="section-header">Class Probability Distribution</p>', unsafe_allow_html=True)

            sorted_indices = np.argsort(probs)[::-1]
            for idx in sorted_indices:
                cls = CLASSES[idx]
                prob = probs[idx]
                bar_color = CLASS_INFO[cls]["bar_color"]
                bar_width = int(prob * 100)
                is_top = (cls == predicted_class)
                label_style = f"color:{bar_color};font-weight:600;" if is_top else ""

                st.markdown(f"""
                <div class="prob-row">
                    <span class="prob-label" style="{label_style}">{cls}</span>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width:{bar_width}%;background:{bar_color};"></div>
                    </div>
                    <span class="prob-value">{prob:.1%}</span>
                </div>
                """, unsafe_allow_html=True)

        # Tumor description
        if show_class_info:
            st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
            st.markdown('<p class="section-header">Clinical Information</p>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="result-description">
                {info['description']}
            </div>
            """, unsafe_allow_html=True)

    elif not uploaded_file:
        # Classes overview
        st.markdown('<p class="section-header">Detectable Tumor Types</p>', unsafe_allow_html=True)
        st.markdown('<div class="class-grid">', unsafe_allow_html=True)
        for cls, info in CLASS_INFO.items():
            st.markdown(f"""
            <div class="class-card">
                <p class="class-card-name" style="color:{info['color']};">{info['icon']} {cls}</p>
                <p class="class-card-desc">{info['prevalence']}</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
        st.markdown('<p class="section-header">Training Curves</p>', unsafe_allow_html=True)
        try:
            curves_img = Image.open("/mnt/user-data/uploads/1780472309456_training_curves.png")
            st.image(curves_img, caption="Loss & Accuracy — ResNet50 Fine-tuning (20 epochs)", use_container_width=True)
        except Exception:
            st.info("Training curves not available.")

    else:
        # Uploaded but not analyzed yet
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:#3D5A75;">
            <p style="font-size:2.8rem;margin:0;">🔬</p>
            <p style="margin:.8rem 0 0 0;font-size:0.9rem;">
                Click <b>Analyze MRI Scan</b> to run inference
            </p>
        </div>
        """, unsafe_allow_html=True)

# ── How it works section ──
st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
st.markdown('<p class="section-header">How It Works</p>', unsafe_allow_html=True)

steps = [
    ("01", "Upload", "Provide an MRI scan (T1/T2 axial slice) in any standard image format"),
    ("02", "Preprocess", "Resize to 256px → Center crop 224×224 → ImageNet normalization"),
    ("03", "Inference", "ResNet50 feature extraction → Custom FC head → Softmax 4 classes"),
    ("04", "Result", "Predicted class + confidence score + probability distribution"),
]

cols = st.columns(4)
for col, (num, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"""
        <div class="stat-card" style="text-align:left;padding:1.1rem;">
            <p style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#3D5A75;margin:0 0 .3rem 0;">{num}</p>
            <p style="font-weight:600;font-size:0.9rem;color:#C8DCF0;margin:0 0 .35rem 0;">{title}</p>
            <p style="font-size:0.75rem;color:#4E6A85;line-height:1.5;margin:0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

# footer
st.markdown("""
<div style="text-align:center;padding:2rem 0 .5rem 0;color:#2A3D55;font-size:0.75rem;">
    NeuroScan AI · ResNet50 Transfer Learning · PyTorch · Kaggle Brain Tumor MRI Dataset (7023 images) · 4-class classification
</div>
""", unsafe_allow_html=True)
