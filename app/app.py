from __future__ import annotations

import io
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers

matplotlib.use("Agg")

# ============================================================
# 1. KONFIGURASI HALAMAN & PATH
# ============================================================

st.set_page_config(
    page_title="Plant Vision — Klasifikasi Gulma & Tanaman",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RUNS_DIR = BASE_DIR / "reports" / "runs"
CLASS_NAMES_FILE = MODEL_DIR / "class_names.json"
MODEL_INFO_FILE = MODEL_DIR / "best_model_info.json"

IMAGE_SIZE = (224, 224)
DISPLAY_SIZE = (360, 360)
CROPS = {"common wheat", "maize", "sugar beet"}

LAST_CONV_LAYER = {
    "CNN": "last_conv",
    "ResNet50": "conv5_block3_out",
    "ResNet101": "conv5_block3_out",
    "MobileNetV2": "out_relu",
}

NAV_ITEMS = [
    ("Beranda", "◫  Beranda"),
    ("Uji gambar", "⌁  Uji gambar"),
    ("Performa model", "▥  Performa model"),
    ("Interpretasi", "◎  Interpretasi"),
]

# ============================================================
# 2. TEMA & CUSTOM CSS (PLANT VISION LAB)
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #f6f7f4;
    --sidebar: #f1f3ee;
    --surface: #ffffff;
    --surface-soft: #f8f9f6;
    --track: #edf0eb;
    --border: #e1e6dd;
    --border-strong: #cdd6c7;
    --text: #1c261e;
    --text-sec: #4a574c;
    --text-muted: #6f7c71;
    --primary: #496d50;
    --primary-hover: #3d5d43;
    --primary-soft: #e9f0e7;
    --sage: #6f8b6b;
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* ---------------- SIDEBAR MATCHING REFERENCE ---------------- */
[data-testid="stSidebar"] {
    background-color: var(--sidebar);
    border-right: 1px solid var(--border);
    min-width: 248px;
}

[data-testid="stSidebarContent"] {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
}

[data-testid="stSidebarUserContent"] {
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
    padding: 1.5rem 1rem 1.25rem 1rem;
}

[data-testid="stSidebarUserContent"] > div {
    display: flex;
    flex-direction: column;
    flex: 1 1 auto;
}

.pv-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 2px 6px 26px 6px;
}

.pv-brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: var(--primary);
    color: #ffffff;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(73, 109, 80, 0.22);
}

.pv-brand-mark svg {
    width: 19px;
    height: 19px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.9;
    stroke-linecap: round;
    stroke-linejoin: round;
}

.pv-brand-name {
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text);
}

.pv-brand-name span {
    color: var(--primary);
    font-weight: 500;
}

.pv-side-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #7c877d;
    padding: 0 10px 8px 10px;
}

/* Sidebar nav buttons: flat inactive, white pill card active */
[data-testid="stSidebar"] .stButton {
    margin-bottom: 4px;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    min-height: 42px;
    padding: 9px 14px;
    border-radius: 10px;
    justify-content: flex-start !important;
    text-align: left !important;
    font-size: 0.92rem;
    font-weight: 500;
    letter-spacing: -0.005em;
    transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease;
    box-shadow: none;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-sec) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: rgba(73, 109, 80, 0.08) !important;
    color: var(--text) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--primary) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(28, 38, 30, 0.05) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: var(--surface) !important;
    border-color: var(--border-strong) !important;
}

[data-testid="stSidebar"] .stButton > button p {
    font-size: 0.92rem;
    margin: 0;
}

.pv-side-spacer {
    flex: 1 1 auto;
    min-height: 48px;
}

.pv-side-divider {
    height: 1px;
    background: var(--border);
    margin: 14px 0;
}

.pv-side-status {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 12px 14px;
    border-radius: 11px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: 0 1px 2px rgba(28, 38, 30, 0.03);
}

.pv-side-status strong {
    display: block;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.25;
}

.pv-side-status small {
    display: block;
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.pv-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #c7a252;
    flex-shrink: 0;
}

.pv-dot.ready {
    background: var(--primary);
    box-shadow: 0 0 0 4px rgba(73, 109, 80, 0.16);
}

.pv-side-foot {
    margin-top: 14px;
    padding: 0 4px;
    font-size: 0.74rem;
    color: #828d83;
}

.pv-side-foot span {
    margin: 0 5px;
}

/* ---------------- MAIN CONTENT ---------------- */
.pv-eyebrow {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--sage);
    margin-bottom: 6px;
}
.pv-hero-title {
    font-size: clamp(1.75rem, 3.2vw, 2.35rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.15;
    color: var(--text);
    margin: 0 0 12px 0;
}
.pv-lead {
    font-size: 0.96rem;
    line-height: 1.65;
    color: var(--text-sec);
    margin-bottom: 18px;
}
.pv-section-title {
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 2px 0 8px 0;
}
.pv-muted {
    font-size: 0.86rem;
    color: var(--text-muted);
    margin: 0;
}

/* Cards */
.pv-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    height: 100%;
    box-shadow: 0 1px 2px rgba(28, 38, 30, 0.04);
}
.pv-card h3 {
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--text);
    margin: 10px 0 6px 0;
}
.pv-card p {
    font-size: 0.88rem;
    color: var(--text-sec);
    line-height: 1.55;
    margin: 0;
}
.pv-step-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--track);
    color: var(--sage);
    font-family: ui-monospace, monospace;
    font-size: 0.72rem;
    font-weight: 700;
}
.pv-tag {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.pv-tag-crop { background: var(--primary-soft); color: var(--primary); }
.pv-tag-weed { background: #f5ebe8; color: #8f3a2e; }
.pv-tag-soft { background: var(--track); color: var(--text-sec); }

/* KPI stat cards */
.pv-stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 18px;
    box-shadow: 0 1px 2px rgba(28, 38, 30, 0.04);
    height: 100%;
}
.pv-stat-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 6px;
}
.pv-stat-value {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text);
    line-height: 1.15;
}
.pv-stat-foot {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 4px;
}

/* Species chips */
.pv-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.pv-chip {
    display: inline-flex;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 500;
    border: 1px solid var(--border);
}
.pv-chip-crop {
    background: var(--primary-soft);
    border-color: #d3e0cf;
    color: #2f4d35;
}
.pv-chip-weed {
    background: var(--surface-soft);
    color: var(--text-sec);
}

/* Decision banner */
.pv-decision {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 5px solid #496d50;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.pv-decision-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sage);
}
.pv-decision-title {
    font-size: 1.48rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.25;
    margin-top: 2px;
}
.pv-decision-action {
    font-size: 0.9rem;
    color: var(--text-sec);
    margin-top: 4px;
}

/* Progress bar rows */
.pv-bar-row {
    display: grid;
    grid-template-columns: minmax(130px, 1.25fr) minmax(70px, 1fr) 54px;
    align-items: center;
    gap: 12px;
    padding: 6px 0;
    font-size: 0.85rem;
}
.pv-bar-label {
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.pv-bar-track {
    height: 6px;
    background: var(--track);
    border-radius: 6px;
    overflow: hidden;
}
.pv-bar-fill {
    height: 100%;
    border-radius: 6px;
}
.pv-bar-value {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    color: var(--text-sec);
    font-size: 0.82rem;
}

/* Callout note */
.pv-note {
    background: #f2f6f0;
    border: 1px solid #d8e2d3;
    border-radius: 10px;
    padding: 12px 15px;
    font-size: 0.84rem;
    color: var(--text-sec);
    margin-top: 14px;
}

/* Focus card */
.pv-focus-number {
    font-size: 2.3rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--primary);
    line-height: 1.1;
    margin: 4px 0 6px 0;
}
.pv-focus-number span {
    font-size: 1.1rem;
    color: var(--sage);
}

/* Footer */
.pv-footer {
    margin-top: 32px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}

/* Mini stats grid in homepage */
.pv-mini-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
}
.pv-mini {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
}
.pv-mini-k {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}
.pv-mini-v {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    margin-top: 3px;
}
.pv-mini-s {
    font-size: 0.76rem;
    color: var(--text-muted);
}

/* Responsive tweaks */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.25rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .pv-mini-grid {
        grid-template-columns: 1fr;
    }
    .pv-bar-row {
        grid-template-columns: minmax(105px, 1fr) minmax(56px, 0.8fr) 48px;
        gap: 8px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# 3. CUSTOM LAYER RESNET & UTILITAS MODEL
# ============================================================

@keras.utils.register_keras_serializable(package="weed")
class CaffePreprocess(layers.Layer):
    """Preprocessing ResNet: RGB -> BGR lalu kurangi mean ImageNet."""

    def call(self, x):
        x = x[..., ::-1]
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x - mean


def norm_label(name: str) -> str:
    return name.lower().replace("_", " ").strip()


def read_json(path: Path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


@st.cache_data
def load_class_names() -> list[str]:
    data = read_json(CLASS_NAMES_FILE, [])
    if isinstance(data, dict):
        items = list(data.items())
        if all(isinstance(v, int) for v in data.values()):
            data = [k for k, _ in sorted(items, key=lambda kv: kv[1])]
        else:
            data = [v for _, v in sorted(items, key=lambda kv: int(kv[0]))]
    return [str(name) for name in data] if isinstance(data, list) else []


@st.cache_data
def load_model_info() -> dict:
    info = read_json(MODEL_INFO_FILE, {})
    return info if isinstance(info, dict) else {}


def discover_models() -> list[dict]:
    info = load_model_info()
    best_name = str(info.get("model", "Model terbaik"))
    options: list[dict] = []

    best_path = MODEL_DIR / "best_model.keras"
    if best_path.is_file():
        options.append(
            {
                "key": "best",
                "label": f"Model terbaik · {best_name}",
                "model_name": best_name,
                "mode": str(info.get("mode", "unknown")),
                "path": str(best_path),
            }
        )

    for path in sorted(MODEL_DIR.glob("*_*.keras")):
        if path.name == "best_model.keras" or ".best." in path.name:
            continue
        try:
            model_name, mode = path.stem.rsplit("_", 1)
        except ValueError:
            continue
        if model_name not in LAST_CONV_LAYER:
            continue
        options.append(
            {
                "key": f"{model_name}_{mode}",
                "label": f"{model_name} · {mode}",
                "model_name": model_name,
                "mode": mode,
                "path": str(path),
            }
        )

    unique: dict[str, dict] = {}
    for item in options:
        unique.setdefault(item["key"], item)
    return list(unique.values())


@st.cache_resource(show_spinner="Memuat model...")
def load_model(model_path: str, modified_time: float):
    del modified_time
    return keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={
            "CaffePreprocess": CaffePreprocess,
            "weed>CaffePreprocess": CaffePreprocess,
        },
    )


def get_run_metrics(model_name: str, mode: str) -> dict:
    data = read_json(RUNS_DIR / f"{model_name}_{mode}.json", {})
    return data if isinstance(data, dict) else {}


# ============================================================
# 4. INFERENSI, KEPUTUSAN & GRAD-CAM
# ============================================================

def prepare_image_bytes(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    model_img = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(model_img, dtype=np.float32)
    return np.expand_dims(arr, axis=0), model_img


def predict(model: keras.Model, batch: np.ndarray) -> tuple[np.ndarray, float]:
    model(batch, training=False)
    t0 = time.perf_counter()
    probs = model(batch, training=False).numpy()[0]
    return probs, (time.perf_counter() - t0) * 1000.0


def spraying_decision(probs: np.ndarray, class_names: list[str], threshold: float) -> dict:
    is_crop = np.array([norm_label(n) in CROPS for n in class_names])
    p_crop = float(probs[is_crop].sum())
    p_weed = float(probs[~is_crop].sum())

    if p_weed >= threshold:
        return {
            "judul": "Gulma",
            "aksi": "Target penyemprotan herbisida",
            "warna": "#a23b2a",
            "p_weed": p_weed,
            "p_crop": p_crop,
        }
    if p_crop >= threshold:
        return {
            "judul": "Tanaman budidaya",
            "aksi": "Jangan disemprot",
            "warna": "#2f5d3a",
            "p_weed": p_weed,
            "p_crop": p_crop,
        }
    return {
        "judul": "Belum yakin",
        "aksi": "Tahan penyemprotan, periksa manual",
        "warna": "#9a7420",
        "p_weed": p_weed,
        "p_crop": p_crop,
    }


def _last_4d_layer(model: keras.Model):
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer
        except Exception:
            continue
    return None


def compute_gradcam(
    model: keras.Model,
    model_name: str,
    batch: np.ndarray,
    class_idx: int,
) -> np.ndarray | None:
    """Grad-CAM untuk graf datar (CNN) maupun backbone bersarang (MobileNetV2/ResNet50)."""
    layer_names = [l.name for l in model.layers]
    xt = tf.convert_to_tensor(batch, dtype=tf.float32)

    if "backbone" in layer_names:
        b_idx = layer_names.index("backbone")
        backbone = model.get_layer("backbone")
        target_name = LAST_CONV_LAYER.get(model_name)
        target = backbone.get_layer(target_name) if target_name else _last_4d_layer(backbone)
        if target is None:
            return None

        pre_layers = [l for l in model.layers[:b_idx] if not isinstance(l, layers.InputLayer)]
        head_layers = [l for l in model.layers[b_idx + 1:] if not isinstance(l, layers.Dropout)]
        same_out = target.name == backbone.layers[-1].name
        feat_model = (
            keras.Model(backbone.inputs, backbone.output)
            if same_out
            else keras.Model(backbone.inputs, [target.output, backbone.output])
        )

        with tf.GradientTape() as tape:
            h = xt
            for l in pre_layers:
                h = l(h, training=False)
            if same_out:
                y = feat_model(h, training=False)
                conv = y
            else:
                conv, y = feat_model(h, training=False)
            tape.watch(conv)
            for l in head_layers:
                y = l(y, training=False)
            score = y[:, class_idx]
    else:
        target_name = LAST_CONV_LAYER.get(model_name)
        try:
            target = model.get_layer(target_name) if target_name else _last_4d_layer(model)
        except ValueError:
            target = _last_4d_layer(model)
        if target is None:
            return None

        gm = keras.Model(model.inputs, [target.output, model.output])
        with tf.GradientTape() as tape:
            tape.watch(xt)
            conv, preds = gm(xt, training=False)
            tape.watch(conv)
            score = preds[:, class_idx]

    grads = tape.gradient(score, conv)
    if grads is None:
        return None
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(conv * weights, axis=-1))[0]
    cam = tf.math.divide_no_nan(cam, tf.reduce_max(cam))
    cam = tf.image.resize(cam[..., tf.newaxis], IMAGE_SIZE)[..., 0].numpy()
    return cam.astype(np.float32)


def make_overlay(image_batch: np.ndarray, heatmap: np.ndarray, alpha: float = 0.40) -> Image.Image:
    original = np.clip(image_batch[0] / 255.0, 0.0, 1.0)
    heat = matplotlib.colormaps["jet"](np.clip(heatmap, 0.0, 1.0))[..., :3]
    out = np.clip((1.0 - alpha) * original + alpha * heat, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB").resize(
        DISPLAY_SIZE, Image.Resampling.BICUBIC
    )


def activation_summary(heatmap: np.ndarray) -> dict:
    cam = np.clip(np.nan_to_num(np.asarray(heatmap, dtype=np.float32)), 0.0, None)
    total = float(cam.sum())
    if total <= 1e-12:
        return {
            "top20_mass": 0.0,
            "description": "Peta aktivasi sangat lemah; pola fokus belum dapat diringkas.",
        }
    flat = cam.ravel()
    count = max(1, int(np.ceil(0.20 * flat.size)))
    top20_mass = float(np.partition(flat, -count)[-count:].sum() / total)

    if top20_mass >= 0.55:
        desc = "Aktivasi relatif terkonsentrasi pada sebagian area gambar."
    elif top20_mass >= 0.40:
        desc = "Aktivasi tersebar dengan beberapa area yang lebih menonjol."
    else:
        desc = "Aktivasi relatif menyebar pada area gambar yang lebih luas."
    return {"top20_mass": top20_mass, "description": desc}


def render_bar_rows(rows: list[tuple[str, float, str, str]]):
    html_parts = []
    for label, pct, text, color in rows:
        width = max(0.0, min(100.0, float(pct)))
        html_parts.append(
            f'<div class="pv-bar-row">'
            f'<span class="pv-bar-label">{label}</span>'
            f'<div class="pv-bar-track"><div class="pv-bar-fill" style="width:{width:.1f}%;background:{color};"></div></div>'
            f'<span class="pv-bar-value">{text}</span>'
            f'</div>'
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_footer():
    st.markdown(
        '<div class="pv-footer">'
        '<span>Plant Vision Lab</span>'
        '<span>Klasifikasi gulma &amp; tanaman · Interpretasi Grad-CAM</span>'
        '<span>Local inference</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(selected_option: dict | None, class_names: list[str], test_metrics: dict):
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    acc_txt = f"{test_metrics['accuracy'] * 100:.1f}%" if "accuracy" in test_metrics else "—"
    f1_txt = f"{test_metrics['f1_macro'] * 100:.1f}%" if "f1_macro" in test_metrics else "—"
    model_nm = selected_option["model_name"] if selected_option else "—"
    model_md = selected_option["mode"] if selected_option else "Belum dimuat"

    with k1:
        st.markdown(
            f'<div class="pv-stat"><div class="pv-stat-label">Model Aktif</div>'
            f'<div class="pv-stat-value">{model_nm}</div>'
            f'<div class="pv-stat-foot">{model_md}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="pv-stat"><div class="pv-stat-label">Test Accuracy</div>'
            f'<div class="pv-stat-value">{acc_txt}</div>'
            f'<div class="pv-stat-foot">Evaluasi pada data test</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="pv-stat"><div class="pv-stat-label">Macro F1-Score</div>'
            f'<div class="pv-stat-value">{f1_txt}</div>'
            f'<div class="pv-stat-foot">Rata-rata antar kelas</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="pv-stat"><div class="pv-stat-label">Jumlah Kelas</div>'
            f'<div class="pv-stat-value">{len(class_names) or "—"}</div>'
            f'<div class="pv-stat-foot">Label pada class_names.json</div></div>',
            unsafe_allow_html=True,
        )


def set_page(target: str):
    st.session_state["active_page"] = target


def require_models(model_ready: bool):
    if not model_ready:
        st.error(
            "Artefak model belum lengkap. Pastikan minimal ada `best_model.keras` "
            "(atau `*_oversampling.keras`) dan `class_names.json` di folder `models/`."
        )
        render_footer()
        st.stop()


def pick_model_and_threshold(model_options: list[dict], key_prefix: str) -> tuple[dict, float]:
    labels = [opt["label"] for opt in model_options]
    default_key = st.session_state.get("selected_model_key", model_options[0]["key"])
    default_idx = next(
        (i for i, o in enumerate(model_options) if o["key"] == default_key),
        0,
    )
    c_mod, c_thr = st.columns([1.25, 1], gap="medium")
    with c_mod:
        picked = st.selectbox(
            "Model klasifikasi",
            labels,
            index=default_idx,
            key=f"{key_prefix}_model_select",
        )
    opt = model_options[labels.index(picked)]
    st.session_state["selected_model_key"] = opt["key"]

    with c_thr:
        thr = st.slider(
            "Ambang keyakinan",
            min_value=0.50,
            max_value=0.99,
            value=float(st.session_state.get("threshold", 0.80)),
            step=0.01,
            key=f"{key_prefix}_threshold",
            help=(
                "Keputusan 'Gulma' atau 'Tanaman budidaya' hanya diambil jika total "
                "probabilitas kelompoknya mencapai ambang ini."
            ),
        )
    st.session_state["threshold"] = thr
    return opt, thr


def get_image_uploader(key_prefix: str):
    sumber = st.radio(
        "Sumber gambar",
        ["Unggah berkas", "Kamera"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_source",
    )
    uploaded = (
        st.file_uploader(
            "Unggah foto bibit (JPG, PNG, atau WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key_prefix}_uploader",
        )
        if sumber == "Unggah berkas"
        else st.camera_input("Ambil foto bibit", key=f"{key_prefix}_camera")
    )
    if uploaded is not None:
        st.session_state["image_bytes"] = uploaded.getvalue()
        st.session_state["image_name"] = getattr(uploaded, "name", "kamera.jpg")


# ============================================================
# 5. STATE & SIDEBAR (PLANT VISION)
# ============================================================

class_names = load_class_names()
model_options = discover_models()
model_ready = bool(model_options and class_names)

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Beranda"
if "threshold" not in st.session_state:
    st.session_state["threshold"] = 0.80
if "selected_model_key" not in st.session_state and model_options:
    st.session_state["selected_model_key"] = model_options[0]["key"]

active_page = st.session_state["active_page"]

with st.sidebar:
    st.markdown(
        """
        <div class="pv-brand">
            <span class="pv-brand-mark">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                    <path d="M19.8 4.2C12.6 4.1 6.4 5.1 4.1 9.1c-1.7 3 .1 6.6 3.6 6.8 4.6.3 8.5-4.8 12.1-11.7Z"/>
                    <path d="M3.5 20.2c2.8-4.6 6.4-7.6 11.3-10.5"/>
                </svg>
            </span>
            <span class="pv-brand-name">plant<span>vision</span></span>
        </div>
        <div class="pv-side-label">Workspace</div>
        """,
        unsafe_allow_html=True,
    )

    for page_id, label in NAV_ITEMS:
        st.button(
            label,
            key=f"nav_{page_id}",
            type="primary" if active_page == page_id else "secondary",
            width="stretch",
            on_click=set_page,
            args=(page_id,),
        )

    dot_cls = "ready" if model_ready else ""
    status_title = "Model tersedia" if model_ready else "Model belum disiapkan"
    st.markdown(
        f"""
        <div class="pv-side-spacer"></div>
        <div class="pv-side-divider"></div>
        <div class="pv-side-status">
            <span class="pv-dot {dot_cls}"></span>
            <div>
                <strong>{status_title}</strong>
                <small>Local inference</small>
            </div>
        </div>
        <div class="pv-side-foot">Plant Vision Lab<span>·</span>v1.0</div>
        """,
        unsafe_allow_html=True,
    )


# Resolve active model metadata
selected_option = None
if model_options:
    sel_key = st.session_state.get("selected_model_key", model_options[0]["key"])
    selected_option = next((o for o in model_options if o["key"] == sel_key), model_options[0])

run_data = (
    get_run_metrics(selected_option["model_name"], selected_option["mode"])
    if selected_option
    else {}
)
test_metrics = run_data.get("test", {}) if isinstance(run_data.get("test"), dict) else {}


# ============================================================
# 6. HALAMAN: BERANDA
# ============================================================

if active_page == "Beranda":
    crop_classes = [n for n in class_names if norm_label(n) in CROPS]
    weed_classes = [n for n in class_names if norm_label(n) not in CROPS]
    best_opt = model_options[0] if model_options else None

    hero_l, hero_r = st.columns([1.2, 0.95], gap="large")
    with hero_l:
        st.markdown('<div class="pv-eyebrow">Plant Seedlings · Computer Vision Lab</div>', unsafe_allow_html=True)
        st.markdown(
            '<h1 class="pv-hero-title">Klasifikasi gulma dan tanaman budidaya yang terukur &amp; transparan.</h1>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="pv-lead"><strong>Plant Vision</strong> adalah dashboard web berbasis '
            f'deep learning untuk mengklasifikasikan foto satu bibit tanaman ke dalam '
            f'<strong>{len(class_names) or 12} spesies</strong> '
            f'({len(crop_classes) or 3} tanaman budidaya dan {len(weed_classes) or 9} gulma), '
            f'memberikan rekomendasi penyemprotan herbisida, serta menampilkan visualisasi '
            f'<strong>Grad-CAM</strong> agar area visual yang memengaruhi prediksi dapat diperiksa langsung.</p>',
            unsafe_allow_html=True,
        )
        b1, b2, _ = st.columns([1.15, 1.05, 0.6], gap="small")
        with b1:
            st.button(
                "Mulai Uji Gambar →",
                type="primary",
                width="stretch",
                on_click=set_page,
                args=("Uji gambar",),
            )
        with b2:
            st.button(
                "Lihat Performa Model",
                type="secondary",
                width="stretch",
                on_click=set_page,
                args=("Performa model",),
            )

    with hero_r:
        best_name = best_opt["model_name"] if best_opt else "—"
        best_mode = best_opt["mode"] if best_opt else "Belum dimuat"
        st.markdown(
            f"""
            <div class="pv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span class="pv-eyebrow" style="margin:0;">Ringkasan Workspace</span>
                    <span class="pv-tag pv-tag-soft">Local Inference</span>
                </div>
                <div class="pv-mini-grid">
                    <div class="pv-mini">
                        <div class="pv-mini-k">Model terbaik</div>
                        <div class="pv-mini-v">{best_name}</div>
                        <div class="pv-mini-s">{best_mode}</div>
                    </div>
                    <div class="pv-mini">
                        <div class="pv-mini-k">Total kelas</div>
                        <div class="pv-mini-v">{len(class_names) or '—'}</div>
                        <div class="pv-mini-s">{len(crop_classes)} tanaman · {len(weed_classes)} gulma</div>
                    </div>
                    <div class="pv-mini">
                        <div class="pv-mini-k">Ukuran input</div>
                        <div class="pv-mini-v">224 × 224</div>
                        <div class="pv-mini-s">Citra RGB (0–255)</div>
                    </div>
                    <div class="pv-mini">
                        <div class="pv-mini-k">Interpretasi</div>
                        <div class="pv-mini-v">Grad-CAM</div>
                        <div class="pv-mini-s">Heatmap aktivasi spasial</div>
                    </div>
                </div>
                <div class="pv-note" style="margin-top:14px;">
                    Gambar yang diunggah diproses langsung pada sesi aktif dan tidak disimpan sebagai dataset.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="pv-eyebrow">Tentang Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-title">Apa yang bisa dilakukan di sini?</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            '<div class="pv-card"><span class="pv-step-badge">01</span>'
            '<h3>Uji gambar tunggal</h3>'
            '<p>Unggah foto atau ambil dari kamera, lalu dapatkan keputusan penyemprotan '
            '(Gulma / Tanaman / Belum yakin) beserta peringkat 5 kelas teratas.</p></div>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="pv-card"><span class="pv-step-badge">02</span>'
            '<h3>Evaluasi &amp; performa model</h3>'
            '<p>Tinjau metrik akurasi, macro F1, tingkat kesalahan tanaman↔gulma, dan F1 per kelas '
            'dari ketiga arsitektur pada data uji.</p></div>',
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            '<div class="pv-card"><span class="pv-step-badge">03</span>'
            '<h3>Interpretasi Grad-CAM</h3>'
            '<p>Bandingkan peta panas Grad-CAM antar model untuk memastikan fokus berada pada '
            'daun/batang bibit, bukan pada tanah atau kerikil.</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="pv-eyebrow">Cakupan Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-title">Daftar 12 kelas yang dikenali</div>', unsafe_allow_html=True)
    cc1, cc2 = st.columns([0.85, 1.15], gap="medium")
    with cc1:
        crop_chips = "".join(
            f'<span class="pv-chip pv-chip-crop">{n}</span>' for n in crop_classes
        ) or '<span class="pv-muted">Belum ada data kelas.</span>'
        st.markdown(
            f'<div class="pv-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<strong style="font-size:1rem;">Tanaman budidaya</strong>'
            f'<span class="pv-tag pv-tag-crop">{len(crop_classes)} Kelas</span></div>'
            f'<p style="margin-top:4px;">Target yang harus dilindungi dari penyemprotan.</p>'
            f'<div class="pv-chip-wrap">{crop_chips}</div></div>',
            unsafe_allow_html=True,
        )
    with cc2:
        weed_chips = "".join(
            f'<span class="pv-chip pv-chip-weed">{n}</span>' for n in weed_classes
        ) or '<span class="pv-muted">Belum ada data kelas.</span>'
        st.markdown(
            f'<div class="pv-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<strong style="font-size:1rem;">Gulma</strong>'
            f'<span class="pv-tag pv-tag-weed">{len(weed_classes)} Kelas</span></div>'
            f'<p style="margin-top:4px;">Spesies pengganggu yang menjadi target pengendalian.</p>'
            f'<div class="pv-chip-wrap">{weed_chips}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="pv-eyebrow">Arsitektur</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-title">Model yang dibandingkan</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown(
            '<div class="pv-card"><span class="pv-tag pv-tag-soft">~1,24 jt parameter</span>'
            '<h3>CNN (Baseline)</h3>'
            '<p>4 blok konvolusi (32–256 filter) dengan BatchNorm, ReLU, pooling, dropout, dan '
            'Global Average Pooling. Target Grad-CAM: <code>last_conv</code>.</p></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="pv-card"><span class="pv-tag pv-tag-soft">~2,27 jt parameter</span>'
            '<h3>MobileNetV2</h3>'
            '<p>Transfer learning ImageNet yang hemat parameter dengan inverted residual block. '
            'Target Grad-CAM: <code>out_relu</code>.</p></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            '<div class="pv-card"><span class="pv-tag pv-tag-soft">~23,61 jt parameter</span>'
            '<h3>ResNet50</h3>'
            '<p>Transfer learning ImageNet berbasis residual connection dengan layer '
            '<code>CaffePreprocess</code>. Target Grad-CAM: <code>conv5_block3_out</code>.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="pv-note"><strong>Batasan penggunaan:</strong> Dashboard ini mengklasifikasikan '
        '<em>satu bibit per gambar</em>, bukan mendeteksi lokasi gulma pada foto lahan luas. '
        'Skor prediksi merupakan keluaran softmax model dan belum tentu terkalibrasi sebagai probabilitas dunia nyata.</div>',
        unsafe_allow_html=True,
    )
    render_footer()


# ============================================================
# 7. HALAMAN: UJI GAMBAR
# ============================================================

elif active_page == "Uji gambar":
    st.markdown('<div class="pv-eyebrow">Workspace / Inference</div>', unsafe_allow_html=True)
    st.title("Uji satu gambar")
    st.caption(
        "Unggah foto bibit, pilih model, lalu tinjau rekomendasi penyemprotan dan heatmap Grad-CAM."
    )
    require_models(model_ready)

    render_kpi_strip(selected_option, class_names, test_metrics)
    st.write("")

    selected_option, threshold = pick_model_and_threshold(model_options, "infer")
    get_image_uploader("infer")

    img_bytes = st.session_state.get("image_bytes")
    if not img_bytes:
        st.info("Unggah atau ambil foto satu bibit tanaman untuk memulai klasifikasi.")
    else:
        batch, preview_img = prepare_image_bytes(img_bytes)
        model_path = Path(selected_option["path"])
        model = load_model(str(model_path), model_path.stat().st_mtime)
        probs, infer_ms = predict(model, batch)

        if probs.shape[0] != len(class_names):
            st.error(
                f"Model menghasilkan {probs.shape[0]} kelas, tetapi `class_names.json` "
                f"berisi {len(class_names)} label."
            )
            st.stop()

        idx = int(probs.argmax())
        pred_name = class_names[idx]
        decision = spraying_decision(probs, class_names, threshold)

        left, right = st.columns([1, 1.35], gap="large")
        with left:
            st.image(
                preview_img.resize(DISPLAY_SIZE, Image.Resampling.BICUBIC),
                caption=f"Input: {st.session_state.get('image_name', 'gambar')} (224 × 224 RGB)",
                width="stretch",
            )

        with right:
            st.markdown(
                f'<div class="pv-decision" style="border-left-color:{decision["warna"]};">'
                f'<div class="pv-decision-eyebrow">Rekomendasi Keputusan (ambang {threshold:.0%})</div>'
                f'<div class="pv-decision-title">{decision["judul"]}</div>'
                f'<div class="pv-decision-action">{decision["aksi"]} · '
                f'Prediksi teratas: <strong>{pred_name}</strong> ({probs[idx]:.1%})</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Peluang gulma", f"{decision['p_weed']:.1%}")
            m2.metric("Peluang tanaman", f"{decision['p_crop']:.1%}")
            m3.metric("Waktu inferensi", f"{infer_ms:.0f} ms")

            st.markdown(
                '<div class="pv-eyebrow" style="margin-top:12px;">Peringkat 5 Kelas Teratas</div>',
                unsafe_allow_html=True,
            )
            top_idx = np.argsort(probs)[::-1][:5]
            rows = []
            for rank, i in enumerate(top_idx):
                name = class_names[int(i)]
                pct = float(probs[int(i)]) * 100.0
                tag = "🌱" if norm_label(name) in CROPS else "🌾"
                color = "#496d50" if rank == 0 else "#829b78"
                rows.append((f"{rank + 1:02d}  {tag} {name}", pct, f"{pct:.1f}%", color))
            render_bar_rows(rows)

        st.divider()
        st.markdown('<div class="pv-eyebrow">Explainability</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="pv-section-title">Grad-CAM · {pred_name}</div>',
            unsafe_allow_html=True,
        )
        cam = compute_gradcam(model, selected_option["model_name"], batch, idx)
        if cam is None:
            st.caption("Grad-CAM tidak tersedia untuk model ini.")
        else:
            focus = activation_summary(cam)
            g1, g2, g3 = st.columns([1, 1, 0.9], gap="large")
            with g1:
                st.image(
                    preview_img.resize(DISPLAY_SIZE, Image.Resampling.BICUBIC),
                    caption="A · Gambar asli",
                    width="stretch",
                )
            with g2:
                st.image(
                    make_overlay(batch, cam),
                    caption=f"B · Grad-CAM ({selected_option['model_name']})",
                    width="stretch",
                )
            with g3:
                st.markdown(
                    f'<div class="pv-card">'
                    f'<div class="pv-eyebrow">Ringkasan Aktivasi</div>'
                    f'<div class="pv-focus-number">{focus["top20_mass"] * 100:.1f}<span>%</span></div>'
                    f'<strong style="font-size:0.9rem;">Aktivasi pada 20% area tertinggi</strong>'
                    f'<p style="margin-top:8px;">{focus["description"]}</p>'
                    f'<hr style="border:none;border-top:1px solid #e1e6dd;margin:14px 0;">'
                    f'<p style="font-size:0.78rem;color:#6f7c71;">Buka menu <strong>Interpretasi</strong> di sidebar untuk membandingkan Grad-CAM dari seluruh model.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    render_footer()


# ============================================================
# 8. HALAMAN: PERFORMA MODEL
# ============================================================

elif active_page == "Performa model":
    st.markdown('<div class="pv-eyebrow">Workspace / Model Evaluation</div>', unsafe_allow_html=True)
    st.title("Performa pada data test")
    st.caption(
        "Metrik evaluasi bersumber dari file JSON di folder reports/runs/."
    )
    require_models(model_ready)

    labels = [opt["label"] for opt in model_options]
    default_key = st.session_state.get("selected_model_key", model_options[0]["key"])
    default_idx = next((i for i, o in enumerate(model_options) if o["key"] == default_key), 0)
    picked = st.selectbox("Pilih model untuk melihat detail", labels, index=default_idx)
    selected_option = model_options[labels.index(picked)]
    st.session_state["selected_model_key"] = selected_option["key"]

    run_data = get_run_metrics(selected_option["model_name"], selected_option["mode"])
    test_metrics = run_data.get("test", {}) if isinstance(run_data.get("test"), dict) else {}

    render_kpi_strip(selected_option, class_names, test_metrics)
    st.write("")

    if not test_metrics:
        st.warning(
            "File metrik evaluasi belum ditemukan di `reports/runs/`. "
            "Salin file `*_oversampling.json` dari hasil training untuk menampilkan ringkasan performa."
        )
    else:
        p_left, p_right = st.columns([1, 1.2], gap="large")
        with p_left:
            st.markdown('<div class="pv-eyebrow">Held-Out Test Set</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="pv-section-title">Ringkasan {selected_option["label"]}</div>',
                unsafe_allow_html=True,
            )
            metric_rows = [
                ("Accuracy", test_metrics.get("accuracy", 0.0) * 100, f"{test_metrics.get('accuracy', 0.0) * 100:.2f}%", "#496d50"),
                ("Precision · Macro", test_metrics.get("precision_macro", 0.0) * 100, f"{test_metrics.get('precision_macro', 0.0) * 100:.2f}%", "#6f8b6b"),
                ("Recall · Macro", test_metrics.get("recall_macro", 0.0) * 100, f"{test_metrics.get('recall_macro', 0.0) * 100:.2f}%", "#6f8b6b"),
                ("F1-score · Macro", test_metrics.get("f1_macro", 0.0) * 100, f"{test_metrics.get('f1_macro', 0.0) * 100:.2f}%", "#496d50"),
                ("F1-score · Weighted", test_metrics.get("f1_weighted", 0.0) * 100, f"{test_metrics.get('f1_weighted', 0.0) * 100:.2f}%", "#829b78"),
            ]
            render_bar_rows(metric_rows)

            st.write("")
            e1, e2, e3 = st.columns(3)
            e1.metric("Tanaman → Gulma", f"{test_metrics.get('crop_as_weed', 0.0) * 100:.2f}%")
            e2.metric("Gulma → Tanaman", f"{test_metrics.get('weed_as_crop', 0.0) * 100:.2f}%")
            e3.metric("Akurasi Grup", f"{test_metrics.get('crop_vs_weed_acc', 0.0) * 100:.2f}%")

        with p_right:
            st.markdown('<div class="pv-eyebrow">Per Class</div>', unsafe_allow_html=True)
            st.markdown('<div class="pv-section-title">F1-score per kelas</div>', unsafe_allow_html=True)
            per_class = test_metrics.get("per_class", {})
            cls_items = sorted(
                ((k, float(v.get("f1", 0.0)) * 100.0) for k, v in per_class.items() if isinstance(v, dict)),
                key=lambda kv: kv[1],
            )
            cls_rows = [
                (
                    f"{'🌱 ' if norm_label(name) in CROPS else ''}{name}",
                    score,
                    f"{score / 100:.3f}",
                    "#496d50" if norm_label(name) in CROPS else "#94a78a",
                )
                for name, score in cls_items
            ]
            render_bar_rows(cls_rows)

    run_files = sorted(RUNS_DIR.glob("*.json"))
    if run_files:
        st.divider()
        st.markdown('<div class="pv-eyebrow">Semua Eksperimen</div>', unsafe_allow_html=True)
        st.markdown('<div class="pv-section-title">Perbandingan metrik data uji</div>', unsafe_allow_html=True)
        comp_rows = []
        for rf in run_files:
            rd = read_json(rf, {})
            tm = rd.get("test", {}) if isinstance(rd, dict) else {}
            if not tm:
                continue
            comp_rows.append(
                {
                    "Model": rd.get("name", rf.stem),
                    "Mode": rd.get("mode", "-"),
                    "Accuracy (%)": round(tm.get("accuracy", 0.0) * 100, 2),
                    "Precision Macro (%)": round(tm.get("precision_macro", 0.0) * 100, 2),
                    "Recall Macro (%)": round(tm.get("recall_macro", 0.0) * 100, 2),
                    "F1 Macro (%)": round(tm.get("f1_macro", 0.0) * 100, 2),
                    "Tanaman→Gulma (%)": round(tm.get("crop_as_weed", 0.0) * 100, 2),
                    "Parameter (jt)": round(rd.get("params", 0) / 1e6, 2),
                    "Training (mnt)": round(rd.get("train_time_s", 0) / 60, 1),
                }
            )
        if comp_rows:
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    render_footer()


# ============================================================
# 9. HALAMAN: INTERPRETASI (GRAD-CAM ANTAR MODEL)
# ============================================================

elif active_page == "Interpretasi":
    st.markdown('<div class="pv-eyebrow">Workspace / Explainability</div>', unsafe_allow_html=True)
    st.title("Interpretasi Grad-CAM")
    st.caption(
        "Bandingkan area gambar yang memengaruhi keputusan setiap model secara berdampingan."
    )
    require_models(model_ready)

    get_image_uploader("interp")
    img_bytes = st.session_state.get("image_bytes")
    threshold = float(st.session_state.get("threshold", 0.80))

    if not img_bytes:
        st.info("Unggah foto bibit (di sini atau dari menu **Uji gambar**) untuk membandingkan Grad-CAM antar model.")
    else:
        batch, preview_img = prepare_image_bytes(img_bytes)
        c_img, c_btn = st.columns([0.45, 1.55], gap="large")
        with c_img:
            st.image(
                preview_img.resize((220, 220), Image.Resampling.BICUBIC),
                caption=f"Gambar aktif: {st.session_state.get('image_name', 'gambar')}",
                width="stretch",
            )
        with c_btn:
            st.markdown(
                '<div class="pv-note" style="margin-top:0;"><strong>Cara membaca Grad-CAM:</strong> '
                'warna yang lebih panas (merah/kuning) menunjukkan kontribusi relatif lebih tinggi terhadap '
                'skor kelas prediksi. Jika area panas justru berada di penggaris, kerikil, atau latar belakang, '
                'prediksi perlu diperiksa secara manual.</div>',
                unsafe_allow_html=True,
            )
            st.write("")
            run_all = st.button("Bandingkan Grad-CAM semua model", type="primary")

        if run_all:
            summary_rows = []
            cam_results = []
            # Hindari duplikasi model terbaik jika file individualnya sama
            unique_opts = [o for o in model_options if o["key"] != "best"] or model_options
            with st.spinner("Menjalankan inferensi dan Grad-CAM pada seluruh model..."):
                for opt in unique_opts:
                    mp = Path(opt["path"])
                    m = load_model(str(mp), mp.stat().st_mtime)
                    p, ms = predict(m, batch)
                    dec = spraying_decision(p, class_names, threshold)
                    top_i = int(p.argmax())
                    cam = compute_gradcam(m, opt["model_name"], batch, top_i)
                    focus = activation_summary(cam) if cam is not None else {"top20_mass": 0.0}
                    summary_rows.append(
                        {
                            "Model": opt["label"],
                            "Prediksi": class_names[top_i],
                            "Skor (%)": round(float(p[top_i]) * 100, 1),
                            "Peluang gulma (%)": round(dec["p_weed"] * 100, 1),
                            "Keputusan": dec["judul"],
                            "Fokus 20% teratas (%)": round(focus["top20_mass"] * 100, 1),
                            "Waktu (ms)": round(ms),
                        }
                    )
                    cam_results.append((opt["model_name"], class_names[top_i], float(p[top_i]), cam))

            st.divider()
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
            st.write("")
            cols = st.columns(len(cam_results), gap="medium")
            for col, (mname, cls_name, score, cam) in zip(cols, cam_results):
                with col:
                    if cam is not None:
                        st.image(
                            make_overlay(batch, cam),
                            caption=f"{mname}: {cls_name} ({score:.1%})",
                            width="stretch",
                        )
                    else:
                        st.caption(f"{mname}: Grad-CAM tidak tersedia.")

    render_footer()
