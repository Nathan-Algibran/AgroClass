from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Konstanta aplikasi dan praproses gambar
IMG_SIZE: tuple[int, int] = (224, 224)
MAX_MB: int = 5
ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png"}
TOP_K: int = 3
MIN_CONFIDENCE: float = 0.60

# Pemetaan nama kelas bahasa Inggris ke bahasa Indonesia
NAMA_ID: dict[str, str] = {
    "Bean": "Buncis",
    "Bitter_Gourd": "Pare",
    "Bottle_Gourd": "Labu Air",
    "Brinjal": "Terong",
    "Broccoli": "Brokoli",
    "Cabbage": "Kubis",
    "Capsicum": "Paprika",
    "Carrot": "Wortel",
    "Cauliflower": "Kembang Kol",
    "Cucumber": "Timun",
    "Papaya": "Pepaya",
    "Potato": "Kentang",
    "Pumpkin": "Labu Kuning",
    "Radish": "Lobak",
    "Tomato": "Tomat",
}


def nama_indonesia(kelas: str) -> str:
    """Mengembalikan nama sayuran dalam bahasa Indonesia."""
    return NAMA_ID.get(kelas, kelas.replace("_", " "))


def validasi_file(file: BinaryIO) -> str | None:
    """Memvalidasi ekstensi, ukuran, dan integritas gambar yang diunggah."""
    nama_file = getattr(file, "name", "")
    ekstensi = Path(nama_file).suffix.lower().lstrip(".")
    if ekstensi not in ALLOWED_EXTENSIONS:
        daftar_ext = ", ".join(sorted(ALLOWED_EXTENSIONS))
        return f"Format file tidak didukung. Gunakan format: {daftar_ext}."

    ukuran_byte = getattr(file, "size", None)
    if ukuran_byte is None:
        file.seek(0, 2)
        ukuran_byte = file.tell()
        file.seek(0)

    if ukuran_byte == 0:
        return "File kosong. Silakan unggah gambar lain."

    batas_byte = MAX_MB * 1024 * 1024
    if ukuran_byte > batas_byte:
        return f"Ukuran file melebihi batas maksimal {MAX_MB} MB."

    try:
        file.seek(0)
        with Image.open(file) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return "File rusak atau bukan gambar yang valid."
    finally:
        file.seek(0)

    return None


def hitung_ambang_efektif(ambang: dict[str, float] | None = None) -> tuple[float, float]:
    """Menghitung ambang (hijau, kuning) dengan batas aman minimum MIN_CONFIDENCE."""
    kuning_raw = float(ambang.get("kuning", MIN_CONFIDENCE)) if ambang else MIN_CONFIDENCE
    hijau_raw = float(ambang.get("hijau", MIN_CONFIDENCE)) if ambang else MIN_CONFIDENCE

    # Jaga batas aman minimal karena val accuracy sangat tinggi bisa menghasilkan 0.30
    kuning = max(MIN_CONFIDENCE, min(1.0, kuning_raw))
    hijau = max(kuning, min(1.0, hijau_raw))
    return hijau, kuning


def status_keyakinan(
    skor: float, ambang: dict[str, float] | None = None
) -> tuple[str, str]:
    """Menentukan status keyakinan (hijau/kuning/merah) dan pesan penjelasannya."""
    hijau, kuning = hitung_ambang_efektif(ambang)

    if skor >= hijau:
        return "hijau", "Model sangat yakin dengan hasil prediksi ini."
    if skor >= kuning:
        return (
            "kuning",
            "Tingkat keyakinan sedang. Periksa kembali prediksi teratas atau coba foto lebih jelas.",
        )
    batas_persen = int(round(kuning * 100))
    return (
        "merah",
        f"Tingkat keyakinan di bawah {batas_persen}%. Hasil kurang yakin, "
        "coba gunakan foto yang lebih jelas, cukup cahaya, dan fokus pada sayuran.",
    )


def siapkan_gambar(file: BinaryIO) -> np.ndarray:
    """Menyiapkan gambar menjadi array float32 (1, 224, 224, 3) skala 0-255."""
    file.seek(0)
    with Image.open(file) as img:
        img = ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE)
        arr = np.asarray(img, dtype=np.float32)
    # Jangan dinormalisasi karena normalisasi MobileNetV2 sudah ada di dalam model
    return np.expand_dims(arr, axis=0)

