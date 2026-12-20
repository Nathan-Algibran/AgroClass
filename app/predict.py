import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import tensorflow as tf

from utils import MIN_CONFIDENCE

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "mobilenetv2_best.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
THRESHOLD_PATH = MODELS_DIR / "ambang_keyakinan.json"
REPORT_PATH = MODELS_DIR / "laporan" / "perbandingan_model.csv"


@st.cache_resource
def muat_model() -> tuple[Any, list[str]]:
    """Memuat model Keras dan daftar nama kelas sekali saja."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH.name} di folder models/."
        )
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"File daftar kelas tidak ditemukan: {CLASS_NAMES_PATH.name} di folder models/."
        )

    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Isi class_names.json harus berupa daftar (list) kelas yang tidak kosong.")

    # compile=False karena model hanya dipakai untuk inferensi
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model, class_names


@st.cache_data
def muat_ambang() -> dict[str, float]:
    """Memuat ambang keyakinan dari JSON, dengan fallback ke MIN_CONFIDENCE."""
    default = {"hijau": MIN_CONFIDENCE, "kuning": MIN_CONFIDENCE}
    if not THRESHOLD_PATH.exists():
        return default
    try:
        with THRESHOLD_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "hijau" in data and "kuning" in data:
            return {"hijau": float(data["hijau"]), "kuning": float(data["kuning"])}
    except (OSError, ValueError, TypeError):
        return default
    return default


@st.cache_data
def muat_info_model() -> dict[str, str] | None:
    """Membaca metrik evaluasi MobileNetV2 dari laporan CSV jika tersedia."""
    if not REPORT_PATH.exists():
        return None
    try:
        with REPORT_PATH.open("r", encoding="utf-8", newline="") as f:
            for baris in csv.DictReader(f):
                if baris.get("Model", "").strip().lower() == "mobilenetv2":
                    return {k: v for k, v in baris.items() if k and v}
    except OSError:
        return None
    return None


def prediksi(
    model: Any,
    class_names: list[str],
    arr: np.ndarray,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Mengembalikan daftar top-k (nama_kelas, probabilitas) terurut menurun."""
    probs = np.asarray(model.predict(arr, verbose=0)[0], dtype=np.float32)

    if len(probs) != len(class_names):
        raise ValueError(
            f"Jumlah output model ({len(probs)}) tidak sesuai dengan "
            f"jumlah kelas di class_names.json ({len(class_names)})."
        )

    jumlah = max(1, min(top_k, len(class_names)))
    indeks_teratas = np.argsort(probs)[::-1][:jumlah]
    return [(class_names[int(i)], float(probs[int(i)])) for i in indeks_teratas]

