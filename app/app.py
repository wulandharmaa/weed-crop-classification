from __future__ import annotations

import base64
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras
from tensorflow.keras import layers
from werkzeug.exceptions import RequestEntityTooLarge


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = Path(
    os.getenv("MODEL_DIR", BASE_DIR / "models")
)

RUNS_DIR = Path(
    os.getenv("RUNS_DIR", BASE_DIR / "reports" / "runs")
)

CLASS_NAMES_FILE = MODEL_DIR / "class_names.json"
MODEL_INFO_FILE = MODEL_DIR / "best_model_info.json"

CROPS = {"common wheat", "maize", "sugar beet"}

IMAGE_SIZE = (224, 224)
MAX_UPLOAD_MB = 12

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "plant-vision-local-secret"
)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_UPLOAD_MB * 1024 * 1024
)

app.config["ALLOWED_EXTENSIONS"] = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}


# ============================================================
# 2. CUSTOM LAYER RESNET
# ============================================================

@keras.utils.register_keras_serializable(package="weed")
class CaffePreprocess(layers.Layer):

    def call(self, x):

        # RGB menjadi BGR
        x = x[..., ::-1]

        mean = tf.constant(
            [103.939, 116.779, 123.68],
            dtype=x.dtype
        )

        return x - mean


# Target convolution layer Grad-CAM

LAST_CONV_LAYER = {
    "CNN": "last_conv",
    "ResNet50": "conv5_block3_out",
    "ResNet101": "conv5_block3_out",
    "MobileNetV2": "out_relu",
}


# ============================================================
# 3. FUNGSI MEMBACA JSON
# ============================================================

def read_json(path: Path, fallback=None):

    try:

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):

        return fallback


def get_class_names():

    names = read_json(
        CLASS_NAMES_FILE,
        []
    )

    if not isinstance(names, list) or not names:
        return []

    return [str(name) for name in names]


def get_model_info():

    info = read_json(
        MODEL_INFO_FILE,
        {}
    )

    return info if isinstance(info, dict) else {}


# ============================================================
# 4. DETEKSI MODEL YANG TERSEDIA
# ============================================================

def safe_model_key(value):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,60}",
        value or ""
    ):

        raise ValueError(
            "Pilihan model tidak valid."
        )

    return value


def discover_models():

    info = get_model_info()

    best_name = str(
        info.get("model", "Model terbaik")
    )

    options = []

    # Model terbaik

    best_path = MODEL_DIR / "best_model.keras"

    if best_path.is_file():

        options.append({

            "key": "best",

            "label": f"Model terbaik · {best_name}",

            "model_name": best_name,

            "mode": str(
                info.get("mode", "unknown")
            ),

            "path": str(best_path),

        })

    # Model individual

    for path in sorted(
        MODEL_DIR.glob("*_*.keras")
    ):

        if path.name == "best_model.keras":
            continue

        if ".best." in path.name:
            continue

        stem = path.stem

        try:

            model_name, mode = stem.rsplit("_", 1)

        except ValueError:

            continue

        if model_name not in LAST_CONV_LAYER:
            continue

        key = f"{model_name}_{mode}"

        options.append({

            "key": key,

            "label": f"{model_name} · {mode}",

            "model_name": model_name,

            "mode": mode,

            "path": str(path),

        })

    # Menghindari model duplikat

    unique = {}

    for item in options:

        unique.setdefault(
            item["key"],
            item
        )

    return list(unique.values())


def find_model_option(key):

    key = safe_model_key(key)

    for option in discover_models():

        if option["key"] == key:
            return option

    raise FileNotFoundError(
        "Model tidak ditemukan. Periksa file .keras di folder models/."
    )


# ============================================================
# 5. MEMUAT MODEL
# ============================================================

@lru_cache(maxsize=1)
def load_model_cached(
    model_path: str,
    modified_time: float
):

    # modified_time digunakan sebagai cache key.
    # Model akan dimuat ulang ketika file berubah.

    del modified_time

    model = keras.models.load_model(

        model_path,

        compile=False,

        custom_objects={

            "CaffePreprocess": CaffePreprocess,

            "weed>CaffePreprocess": CaffePreprocess,

        }

    )

    return model


def load_model_for(option):

    path = Path(option["path"])

    if not path.is_file():

        raise FileNotFoundError(
            f"File model tidak ditemukan: {path.name}"
        )

    return load_model_cached(
        str(path),
        path.stat().st_mtime
    )


# ============================================================
# 6. PERSIAPAN GAMBAR
# ============================================================

def encode_image(
    image: Image.Image,
    image_format="JPEG"
):

    buffer = io.BytesIO()

    image.save(
        buffer,
        format=image_format,
        quality=90
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def prepare_image(uploaded_file):

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    # Ukuran input mengikuti notebook

    model_image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        model_image,
        dtype=np.float32
    )

    model_input = np.expand_dims(
        array,
        axis=0
    )

    # Gambar untuk ditampilkan di dashboard

    preview = image.copy()

    preview.thumbnail(
        (900, 650),
        Image.Resampling.LANCZOS
    )

    return model_input, preview


# ============================================================
# 7. MEMBANGUN MODEL GRAD-CAM
# ============================================================

def build_gradcam_forward(
    model: keras.Model,
    model_name: str
):

    target_name = LAST_CONV_LAYER.get(
        model_name
    )

    if not target_name:

        raise ValueError(
            f"Target Grad-CAM {model_name} belum dikonfigurasi."
        )

    layer_names = [
        layer.name for layer in model.layers
    ]

    # --------------------------------------------------------
    # TRANSFER LEARNING
    # --------------------------------------------------------

    if "backbone" in layer_names:

        backbone = model.get_layer(
            "backbone"
        )

        preprocess = model.get_layer(
            "preprocess"
        )

        feature_model = keras.Model(

            backbone.inputs,

            [

                backbone.get_layer(
                    target_name
                ).output,

                backbone.output

            ],

            name=f"{model_name.lower()}_gradcam_features"

        )

        backbone_index = layer_names.index(
            "backbone"
        )

        head_layers = [

            layer

            for layer in model.layers[
                backbone_index + 1:
            ]

            if not isinstance(
                layer,
                layers.Dropout
            )

        ]

        def forward(input_tensor):

            processed = preprocess(
                input_tensor
            )

            feature_map, x = feature_model(
                processed,
                training=False
            )

            for layer in head_layers:

                x = layer(x)

            return feature_map, x

        return forward

    # --------------------------------------------------------
    # CNN
    # --------------------------------------------------------

    grad_model = keras.Model(

        model.inputs,

        [

            model.get_layer(
                target_name
            ).output,

            model.output

        ],

        name="cnn_gradcam_model"

    )

    def forward(input_tensor):

        return grad_model(
            input_tensor,
            training=False
        )

    return forward


# ============================================================
# 8. PERHITUNGAN GRAD-CAM
# ============================================================

def make_gradcam(
    model: keras.Model,
    model_name: str,
    image_batch: np.ndarray,
    class_index: int
):

    forward = build_gradcam_forward(
        model,
        model_name
    )

    input_tensor = tf.convert_to_tensor(
        image_batch,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_output, predictions = forward(
            input_tensor
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_output
    )

    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gagal menghitung gradien. "
            "Periksa target convolution layer."
        )

    # Rata-rata gradien setiap channel

    channel_weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_map = conv_output[0]

    cam = tf.reduce_sum(
        feature_map * channel_weights,
        axis=-1
    )

    # Hanya mempertahankan aktivasi positif

    cam = tf.nn.relu(cam)

    # Normalisasi heatmap

    cam = tf.math.divide_no_nan(
        cam,
        tf.reduce_max(cam)
    )

    # Resize heatmap

    cam = tf.image.resize(
        cam[..., tf.newaxis],
        IMAGE_SIZE
    )[..., 0]

    return cam.numpy().astype(
        np.float32
    )


# ============================================================
# 9. OVERLAY GRAD-CAM
# ============================================================

def create_gradcam_overlay(
    image_batch: np.ndarray,
    heatmap: np.ndarray
):

    import matplotlib

    matplotlib.use("Agg")

    from matplotlib import colormaps

    original = np.clip(
        image_batch[0] / 255.0,
        0,
        1
    )

    colored_heatmap = colormaps["jet"](
        np.clip(heatmap, 0, 1)
    )[..., :3]

    overlay = np.clip(

        0.60 * original +
        0.40 * colored_heatmap,

        0,
        1

    )

    overlay_image = Image.fromarray(
        (overlay * 255).astype(np.uint8),
        mode="RGB"
    )

    return encode_image(
        overlay_image,
        "JPEG"
    )


# ============================================================
# 10. INTERPRETASI AKTIVASI GRAD-CAM
# ============================================================

def activation_summary(heatmap):

    cam = np.nan_to_num(
        np.asarray(
            heatmap,
            dtype=np.float32
        )
    )

    cam = np.clip(
        cam,
        0.0,
        None
    )

    total = float(cam.sum())

    if total <= 1e-12:

        return {

            "top20_mass": 0.0,

            "description": (
                "Peta aktivasi sangat lemah; "
                "pola fokus belum dapat diringkas."
            )

        }

    flat = cam.ravel()

    count = max(
        1,
        int(np.ceil(0.20 * flat.size))
    )

    top_values = np.partition(
        flat,
        -count
    )[-count:]

    top20_mass = float(
        top_values.sum() / total
    )

    if top20_mass >= 0.55:

        description = (
            "Aktivasi relatif terkonsentrasi "
            "pada sebagian area gambar."
        )

    elif top20_mass >= 0.40:

        description = (
            "Aktivasi tersebar dengan beberapa "
            "area yang lebih menonjol."
        )

    else:

        description = (
            "Aktivasi relatif menyebar pada "
            "area gambar yang lebih luas."
        )

    return {

        "top20_mass": top20_mass,

        "description": description

    }


# ============================================================
# 11. MEMBACA HASIL EVALUASI
# ============================================================

def get_test_metrics(option):

    name = option["model_name"]
    mode = option["mode"]

    metrics_path = RUNS_DIR / (
        f"{name}_{mode}.json"
    )

    metrics = read_json(
        metrics_path,
        {}
    )

    if not isinstance(metrics, dict):
        return {}

    test_metrics = metrics.get(
        "test",
        {}
    )

    if not isinstance(test_metrics, dict):
        return {}

    return test_metrics


# ============================================================
# 12. PROSES PREDIKSI
# ============================================================

def make_prediction(
    uploaded_file,
    model_key
):

    option = find_model_option(
        model_key
    )

    class_names = get_class_names()

    if not class_names:

        raise FileNotFoundError(
            "class_names.json belum tersedia. "
            "Salin file dari folder models."
        )

    model = load_model_for(
        option
    )

    image_batch, display_image = prepare_image(
        uploaded_file
    )

    # Prediksi

    raw_scores = model.predict(
        image_batch,
        verbose=0
    )[0]

    if len(raw_scores) != len(class_names):

        raise ValueError(
            "Jumlah output model tidak sama dengan "
            "jumlah label class_names.json."
        )

    predicted_index = int(
        np.argmax(raw_scores)
    )

    predicted_class = class_names[
        predicted_index
    ]

    # Grad-CAM kelas prediksi

    heatmap = make_gradcam(

        model,

        option["model_name"],

        image_batch,

        predicted_index

    )

    overlay_base64 = create_gradcam_overlay(
        image_batch,
        heatmap
    )

    focus = activation_summary(
        heatmap
    )

    # Mengurutkan kelas berdasarkan skor

    ranked = np.argsort(
        raw_scores
    )[::-1]

    scores = [

        {

            "name": class_names[int(index)],

            "score": float(
                raw_scores[index]
            ),

            "percent": round(
                float(raw_scores[index]) * 100,
                1
            ),

            "rank": rank + 1

        }

        for rank, index in enumerate(ranked)

    ]

    original_b64 = encode_image(
        display_image,
        "JPEG"
    )

    return {

        "model_label": option["label"],

        "model_name": option["model_name"],

        "predicted_class": predicted_class,

        "predicted_score": float(
            raw_scores[predicted_index]
        ),

        "predicted_score_percent": round(
            float(raw_scores[predicted_index]) * 100,
            1
        ),

        "scores": scores,

        "original_image": original_b64,

        "overlay_image": overlay_base64,

        "focus": focus,

        "image_size": "224 × 224"

    }


# ============================================================
# 13. DATA DASHBOARD
# ============================================================

def dashboard_context(
    selected_key="best"
):

    options = discover_models()

    selected = next(

        (
            item
            for item in options
            if item["key"] == selected_key
        ),

        None

    )

    if selected is None and options:
        selected = options[0]

    metrics = (
        get_test_metrics(selected)
        if selected
        else {}
    )

    per_class = metrics.get(
        "per_class",
        {}
    )

    class_rows = []

    for class_name, values in per_class.items():

        if not isinstance(values, dict):
            continue

        f1 = float(
            values.get("f1", 0.0)
        )

        class_rows.append({

            "name": class_name,

            "f1": f1,

            "f1_percent": round(
                f1 * 100,
                1
            ),

            "support": int(
                values.get("support", 0)
            )

        })

    class_rows.sort(
        key=lambda row: row["f1"]
    )

    return {

        "model_options": options,

        "selected_key": (
            selected["key"]
            if selected
            else ""
        ),

        "selected_model": selected,

        "metrics": metrics,

        "class_rows": class_rows,

        "class_count": len(
            get_class_names()
        ),

        "model_ready": bool(
            options and get_class_names()
        )

    }


# ============================================================
# 14. ROUTE UTAMA (HOMEPAGE & DASHBOARD)
# ============================================================

def _norm_label(name: str) -> str:
    return name.lower().replace("_", " ").strip()


@app.route("/")
def home():

    class_names = get_class_names()
    options = discover_models()
    selected = options[0] if options else None

    crop_classes = [
        name for name in class_names
        if _norm_label(name) in CROPS
    ]
    weed_classes = [
        name for name in class_names
        if _norm_label(name) not in CROPS
    ]

    return render_template(
        "home.html",
        selected_model=selected,
        model_options=options,
        model_count=len([o for o in options if o["key"] != "best"]),
        class_count=len(class_names),
        crop_classes=crop_classes,
        weed_classes=weed_classes,
        model_ready=bool(options and class_names),
    )


@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():

    if request.method == "POST":

        selected_key = request.form.get(
            "model_key",
            "best"
        )

    else:

        selected_key = request.args.get(
            "model",
            "best"
        )

    context = dashboard_context(
        selected_key
    )

    prediction = None
    error_message = None

    if request.method == "POST":

        uploaded_file = request.files.get(
            "image"
        )

        if uploaded_file is None or not uploaded_file.filename:

            error_message = (
                "Pilih gambar terlebih dahulu."
            )

        else:

            extension = (
                uploaded_file.filename.rsplit(".", 1)[-1].lower()
                if "." in uploaded_file.filename
                else ""
            )

            if extension not in app.config["ALLOWED_EXTENSIONS"]:

                error_message = (
                    "Format file harus JPG, JPEG, PNG, atau WEBP."
                )

            else:

                try:

                    prediction = make_prediction(
                        uploaded_file,
                        selected_key
                    )

                except (
                    UnidentifiedImageError,
                    OSError
                ):

                    error_message = (
                        "File tidak dapat dibaca sebagai gambar."
                    )

                except (
                    ValueError,
                    FileNotFoundError,
                    RuntimeError
                ) as exc:

                    error_message = str(exc)

                except Exception:

                    app.logger.exception(
                        "Prediction failed"
                    )

                    error_message = (
                        "Prediksi gagal diproses. "
                        "Periksa file model dan log aplikasi."
                    )

    context["prediction"] = prediction
    context["error_message"] = error_message

    return render_template(
        "index.html",
        **context
    )


# ============================================================
# 15. ERROR UPLOAD TERLALU BESAR
# ============================================================

@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):

    context = dashboard_context()

    context["prediction"] = None

    context["error_message"] = (
        f"Ukuran file melebihi batas {MAX_UPLOAD_MB} MB."
    )

    return render_template(
        "index.html",
        **context
    ), 413


# ============================================================
# 16. HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return {

        "status": "ok",

        "model_ready": bool(
            discover_models() and get_class_names()
        ),

        "model_dir": str(MODEL_DIR)

    }


# ============================================================
# 17. RUN FLASK
# ============================================================

if __name__ == "__main__":

    app.run(

        host=os.getenv(
            "FLASK_HOST",
            "127.0.0.1"
        ),

        port=int(
            os.getenv(
                "FLASK_PORT",
                "5000"
            )
        ),

        debug=os.getenv(
            "FLASK_DEBUG",
            "0"
        ) == "1"

    )