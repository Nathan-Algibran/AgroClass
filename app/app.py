import streamlit as st

from predict import muat_ambang, muat_info_model, muat_model, prediksi
from utils import (
    ALLOWED_EXTENSIONS,
    MAX_MB,
    NAMA_ID,
    TOP_K,
    hitung_ambang_efektif,
    nama_indonesia,
    siapkan_gambar,
    status_keyakinan,
    validasi_file,
)

st.set_page_config(page_title="AgroClass", page_icon="🥕", layout="centered")


def tampilkan_sidebar(
    info_model: dict[str, str] | None, ambang: dict[str, float]
) -> None:
    """Menampilkan panduan penggunaan, info model, dan daftar sayuran di sidebar."""
    daftar_format = ", ".join(ext.upper() for ext in sorted(ALLOWED_EXTENSIONS))
    daftar_sayuran = sorted(NAMA_ID.values())

    with st.sidebar:
        st.header("Cara Pakai")
        st.markdown(
            f"1. Pilih sumber gambar: **Unggah Foto** ({daftar_format}, maks. {MAX_MB} MB) "
            "atau **Kamera**.\n"
            "2. Periksa pratinjau foto yang muncul.\n"
            "3. Klik tombol **Klasifikasikan** untuk melihat hasil."
        )

        st.divider()
        st.header(f"Sayuran Didukung ({len(daftar_sayuran)})")
        st.markdown("\n".join(f"- {nama}" for nama in daftar_sayuran))

        if info_model:
            st.divider()
            with st.expander("Info Model"):
                st.write(f"**Arsitektur:** {info_model.get('Model', 'MobileNetV2')}")
                if "Akurasi" in info_model:
                    akurasi = float(info_model["Akurasi"]) * 100
                    st.write(f"**Akurasi Uji:** {akurasi:.2f}%")
                if "Macro F1" in info_model:
                    f1 = float(info_model["Macro F1"]) * 100
                    st.write(f"**Macro F1:** {f1:.2f}%")
                if "Ukuran (MB)" in info_model:
                    st.write(f"**Ukuran:** {info_model['Ukuran (MB)']} MB")

                hijau_ef, kuning_ef = hitung_ambang_efektif(ambang)
                st.caption(
                    f"Ambang keyakinan aktif — hijau ≥ {hijau_ef * 100:.0f}%, "
                    f"kuning ≥ {kuning_ef * 100:.0f}%."
                )


def tampilkan_hasil(
    hasil: list[tuple[str, float]], ambang: dict[str, float]
) -> None:
    """Menampilkan prediksi teratas, status keyakinan, dan top-k."""
    kelas_teratas, skor_teratas = hasil[0]
    nama_teratas = nama_indonesia(kelas_teratas)
    persen_teratas = skor_teratas * 100

    st.subheader("Hasil Klasifikasi")
    kolom_nama, kolom_skor = st.columns(2)
    kolom_nama.metric(label="Sayuran Terdeteksi", value=nama_teratas)
    kolom_skor.metric(label="Tingkat Keyakinan", value=f"{persen_teratas:.2f}%")

    status, pesan_status = status_keyakinan(skor_teratas, ambang)
    if status == "hijau":
        st.success(pesan_status)
    else:
        st.warning(pesan_status)

    st.markdown(f"**{TOP_K} Prediksi Teratas**")
    for kelas, probabilitas in hasil:
        label = nama_indonesia(kelas)
        persen = probabilitas * 100
        st.write(f"{label} — {persen:.2f}%")
        st.progress(max(0.0, min(1.0, probabilitas)))


def main() -> None:
    """Fungsi utama antarmuka AgroClass."""
    ambang = muat_ambang()
    info_model = muat_info_model()
    tampilkan_sidebar(info_model, ambang)

    st.title("AgroClass")
    st.write(
        "Unggah foto atau gunakan kamera untuk mengklasifikasikan jenis sayuran "
        "menggunakan model deep learning."
    )

    try:
        with st.spinner("Memuat model..."):
            model, class_names = muat_model()
    except (FileNotFoundError, ValueError, OSError) as err:
        st.error(f"Gagal memuat model: {err}")
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan tak terduga saat memuat model: {err}")
        return

    daftar_format = ", ".join(ext.upper() for ext in sorted(ALLOWED_EXTENSIONS))
    sumber = st.radio(
        "Sumber gambar",
        options=["Unggah Foto", "Kamera"],
        horizontal=True,
    )

    if sumber == "Unggah Foto":
        file_gambar = st.file_uploader(
            f"Pilih foto sayuran ({daftar_format}, maks. {MAX_MB} MB)",
            type=sorted(ALLOWED_EXTENSIONS),
        )
    else:
        st.caption(
            "Izinkan akses kamera pada browser. Kamera bekerja pada localhost atau HTTPS."
        )
        file_gambar = st.camera_input("Ambil foto sayuran")

    if file_gambar is None:
        return

    pesan_error = validasi_file(file_gambar)
    if pesan_error is not None:
        st.error(pesan_error)
        return

    if sumber == "Unggah Foto":
        st.image(file_gambar, caption="Pratinjau gambar", width="stretch")

    if st.button("Klasifikasikan", type="primary"):
        try:
            with st.spinner("Menganalisis gambar..."):
                arr = siapkan_gambar(file_gambar)
                hasil = prediksi(model, class_names, arr, top_k=TOP_K)
        except ValueError as err:
            st.error(f"Gagal memproses prediksi: {err}")
            return
        except Exception as err:
            st.error(f"Terjadi kesalahan saat mengklasifikasikan gambar: {err}")
            return

        if not hasil:
            st.error("Model tidak mengembalikan hasil prediksi.")
            return

        tampilkan_hasil(hasil, ambang)


if __name__ == "__main__":
    main()

