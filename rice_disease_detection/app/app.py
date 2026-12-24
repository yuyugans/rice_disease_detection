# ==========================
# APLIKASI ANTARMUKA STREAMLIT
# ==========================

"""Aplikasi web untuk identifikasi penyakit daun padi berbasis CNN."""

import streamlit as st
import tensorflow as tf
import numpy as np
import base64
import matplotlib.pyplot as plt
import cv2

from pathlib import Path
from PIL import Image
from io import BytesIO

# ==========================================
# 1. KONFIGURASI PATH, UKURAN GAMBAR, DAN KELAS PENYAKIT
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
# Menentukan lokasi model final; model harus dilatih terlebih dahulu jika file belum ada.
MODEL_PATH = BASE_DIR / "models" / "rice_disease_cnn.keras"

IMAGE_SIZE = (224, 224)

# Urutan kelas wajib sama persis dengan urutan yang digunakan saat pelatihan model.
CLASSES = ["blast", "blight", "tungro"]

# Nama penyakit dalam bahasa Indonesia beserta istilah teknisnya untuk ditampilkan di UI.
DISEASE_NAMES = {
    "blast": "Penyakit Blast (Blas)",
    "blight": "Penyakit Blight (Hawar Daun)",
    "tungro": "Penyakit Tungro"
}

# ==========================================
# 2. PENGATURAN TAMPILAN DAN TEMA HALAMAN STREAMLIT
# ==========================================

st.set_page_config(
    page_title="Identifikasi Penyakit Padi",
    page_icon=None,
    layout="wide"
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            linear-gradient(135deg, rgba(226, 236, 216, 0.55), transparent 38%),
            #f5f7f2;
        color: #23352a;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: #f5f7f2;
        color: #23352a;
    }
    [data-testid="stAppViewContainer"] * {
        color: #23352a;
    }
    [data-testid="stAppViewContainer"] a {
        color: #397348;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stImage"] + div,
    [data-testid="stFileUploaderFileName"] {
        color: #23352a !important;
    }
    [data-testid="stCaptionContainer"] {
        opacity: 1;
    }
    [data-baseweb="tab"] *,
    [data-baseweb="radio"] *,
    [data-baseweb="button"] * {
        color: inherit;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #526454 !important;
    }
    [data-testid="stMetricValue"] {
        color: #214b31 !important;
    }
    [data-testid="stMetricDelta"] {
        color: #397348 !important;
    }
    [data-testid="stAlert"] {
        background: #edf4ea !important;
        border: 1px solid #cad8c4;
        color: #23352a !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] svg {
        color: #23352a !important;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.6rem 3rem;
        border: 1px solid #dfe8d5;
        border-radius: 20px;
        background: linear-gradient(120deg, #eaf2e1 0%, #fafbf8 70%);
        box-shadow: 0 12px 35px rgba(48, 78, 54, 0.08);
        margin-bottom: 1.75rem;
    }
    .hero::after {
        content: "";
        position: absolute;
        right: -70px;
        bottom: -110px;
        width: 240px;
        height: 240px;
        border: 42px solid rgba(129, 166, 111, 0.12);
        border-radius: 50%;
    }
    .hero-tag {
        display: inline-block;
        padding: 0.38rem 0.72rem;
        border: 1px solid #c9dabd;
        border-radius: 6px;
        background: rgba(255, 255, 255, 0.72);
        color: #35613b;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .hero h1 {
        color: #214b31;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.12;
        margin: 0.85rem 0 0.65rem;
        max-width: 760px;
    }
    .hero p {
        color: #607064;
        font-size: 1.05rem;
        margin: 0;
        max-width: 680px;
        line-height: 1.65;
    }
    .section-label {
        color: #527254;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin: 0.35rem 0 0.65rem;
    }
    .disease-card {
        min-height: 125px;
        padding: 1.15rem 1.25rem;
        border: 1px solid #e1e8dc;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 5px 18px rgba(55, 79, 58, 0.05);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .disease-card:hover {
        border-color: #aabf9c;
        transform: translateY(-2px);
    }
    .disease-card span {
        color: #648064;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .disease-card h3 {
        color: #294d34;
        font-size: 1.1rem;
        margin: 0.45rem 0 0.25rem;
    }
    .disease-card p {
        color: #758076;
        font-size: 0.9rem;
        margin: 0;
        line-height: 1.5;
    }
    [data-testid="stTabs"] {
        border: 1px solid #e1e8dc;
        border-radius: 14px;
        background: #ffffff;
        padding: 0.5rem 0.85rem 0.85rem;
    }
    [data-baseweb="tab"] {
        font-weight: 700;
    }
    [data-testid="stFileUploader"] {
        margin-top: 0.35rem;
    }
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #9ab38b;
        border-radius: 14px;
        background: #f8faf5;
        padding: 1.25rem;
    }
    [data-testid="stCameraInput"] {
        margin-top: 0.35rem;
    }
    [data-testid="stImage"] img {
        border-radius: 16px;
        box-shadow: 0 8px 25px rgba(48, 78, 54, 0.10);
    }
    [data-testid="stMetric"] {
        padding: 1.25rem;
        border: 1px solid #e1e8dc;
        border-radius: 14px;
        background: #ffffff;
        box-shadow: 0 5px 18px rgba(55, 79, 58, 0.05);
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }
    div.stButton > button[kind="primary"] {
        width: 100%;
        min-height: 3.25rem;
        border-radius: 12px;
        background: #397348;
        border-color: #397348;
        color: #ffffff !important;
        font-weight: 700;
        box-shadow: 0 7px 18px rgba(57, 115, 72, 0.18);
    }
    div.stButton > button[kind="primary"]:hover {
        background: #2e603b;
        border-color: #2e603b;
    }
    [data-testid="stProgress"] > div > div {
        background: #397348;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <span class="hero-tag">Asisten kesehatan tanaman</span>
        <h1>Kenali penyakit daun padi lebih awal</h1>
        <p>Unggah atau ambil foto daun untuk mendapatkan prediksi awal berbasis
        Convolutional Neural Network (CNN).</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Menampilkan kartu ringkas agar pengguna mengenali tiga penyakit yang dapat diprediksi.
st.markdown('<p class="section-label">Penyakit yang dapat dikenali</p>', unsafe_allow_html=True)
disease_columns = st.columns(3)
disease_cards = [
    ("Blast", "Blas", "Bercak khas yang dapat merusak daun dan batang."),
    ("Blight", "Hawar daun", "Gangguan pada daun yang perlu dipantau sejak dini."),
    ("Tungro", "Tungro", "Penyakit tanaman padi yang berkaitan dengan virus."),
]
for column, (name, description, detail) in zip(disease_columns, disease_cards):
    with column:
        st.markdown(
            f"""
            <div class="disease-card">
                <span>{name}</span>
                <h3>{description}</h3>
                <p>{detail}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.write("")

# ==========================================
# 3. MEMUAT MODEL CNN KE DALAM CACHE STREAMLIT
# ==========================================

@st.cache_resource
def load_model():
    """Memuat model satu kali lalu menyimpan objek model agar tidak dimuat ulang pada rerun."""
    return tf.keras.models.load_model(MODEL_PATH)

if not MODEL_PATH.exists():
    # Menghentikan aplikasi jika model final belum tersedia.
    st.error(
        "Model tidak ditemukan. Pastikan file "
        "'rice_disease_cnn.keras' berada di folder models."
    )
    st.stop()

try:
    model = load_model()
except Exception as error:
    # Menangani kegagalan pemuatan model agar aplikasi tidak berhenti tanpa pesan.
    st.error(f"Gagal memuat model: {error}")
    st.stop()

# ==========================================
# 4. PILIHAN SUMBER GAMBAR DAN PRATINJAU FOTO
# ==========================================

st.markdown('<p class="section-label">Mulai identifikasi</p>', unsafe_allow_html=True)
upload_column, preview_column = st.columns([1, 1], gap="large")
with upload_column:
    st.subheader("1. Pilih atau ambil foto")
    # Pengguna dapat memilih sumber foto dari file perangkat atau kamera browser.
    source = st.radio(
        "Sumber gambar",
        ["Unggah gambar", "Ambil dari kamera"],
        horizontal=True,
        label_visibility="collapsed"
    )
    uploaded_file = None
    if source == "Unggah gambar":
        uploaded_file = st.file_uploader(
            "Pilih gambar daun padi",
            type=["jpg", "jpeg", "png"],
            help="Gunakan foto daun yang fokus dan memiliki pencahayaan cukup."
        )
        st.caption("Format JPG, JPEG, atau PNG")
    else:
        uploaded_file = st.camera_input(
            "Ambil foto daun padi",
            help="Izinkan akses kamera browser, lalu ambil foto daun yang jelas."
        )

if uploaded_file is not None:

    try:
        # Mengubah format gambar menjadi RGB agar kanal warna konsisten untuk seluruh analisis.
        with Image.open(uploaded_file) as source_image:
            image = source_image.convert("RGB")
            image.load()

        with preview_column:
            st.subheader("2. Pratinjau foto")
            preview_buffer = BytesIO()
            image.save(preview_buffer, format="PNG")
            preview_base64 = base64.b64encode(preview_buffer.getvalue()).decode("utf-8")
            st.markdown(
                f'<img src="data:image/png;base64,{preview_base64}" '
                'style="display:block;width:100%;max-height:420px;'
                'object-fit:contain;border-radius:16px;" '
                'alt="Pratinjau foto daun padi">',
                unsafe_allow_html=True
            )

        st.write("")
        st.markdown('<p class="section-label">Analisis gambar</p>', unsafe_allow_html=True)
        # Membagi hasil analisis menjadi distribusi warna, tahapan praproses, dan metadata gambar.
        analysis_tab, preprocessing_tab, info_tab = st.tabs(
            ["Histogram", "Pra-prediksi", "Informasi gambar"]
        )

        image_array_original = np.array(image)
        grayscale_array = np.array(image.convert("L"))

        with analysis_tab:
            histogram_column, channel_column = st.columns([2, 1])
            with histogram_column:
                # Menghitung histogram tiap kanal RGB untuk memeriksa distribusi intensitas warna.
                fig, ax = plt.subplots(figsize=(8, 3.5))
                colors = ("red", "green", "blue")
                for channel_index, color in enumerate(colors):
                    histogram, bin_edges = np.histogram(
                        image_array_original[:, :, channel_index],
                        bins=64,
                        range=(0, 256)
                    )
                    ax.plot(bin_edges[:-1], histogram, color=color, linewidth=1.5)
                ax.set_title("Distribusi intensitas warna")
                ax.set_xlabel("Nilai intensitas (0-255)")
                ax.set_ylabel("Jumlah piksel")
                ax.grid(alpha=0.18)
                fig.tight_layout()
                histogram_buffer = BytesIO()
                fig.savefig(histogram_buffer, format="PNG", bbox_inches="tight")
                plt.close(fig)
                histogram_base64 = base64.b64encode(
                    histogram_buffer.getvalue()
                ).decode("utf-8")
                st.markdown(
                    f'<img src="data:image/png;base64,{histogram_base64}" '
                    'style="display:block;width:100%;max-height:300px;'
                    'object-fit:contain;border-radius:12px;" '
                    'alt="Histogram warna gambar">',
                    unsafe_allow_html=True
                )

            with channel_column:
                st.metric("Rata-rata kecerahan", f"{grayscale_array.mean():.2f}")
                st.metric("Standar deviasi", f"{grayscale_array.std():.2f}")
                st.metric("Kecerahan minimum", int(grayscale_array.min()))
                st.metric("Kecerahan maksimum", int(grayscale_array.max()))

            grayscale_histogram_fig, grayscale_histogram_ax = plt.subplots(
                figsize=(8, 2.6)
            )
            grayscale_histogram_ax.hist(
                grayscale_array.ravel(),
                bins=64,
                range=(0, 256),
                color="#5d755f",
                edgecolor="none"
            )
            grayscale_histogram_ax.set_title("Histogram kecerahan grayscale")
            grayscale_histogram_ax.set_xlabel("Nilai kecerahan (0-255)")
            grayscale_histogram_ax.set_ylabel("Jumlah piksel")
            grayscale_histogram_ax.grid(alpha=0.18)
            grayscale_histogram_fig.tight_layout()

            grayscale_histogram_buffer = BytesIO()
            grayscale_histogram_fig.savefig(
                grayscale_histogram_buffer,
                format="PNG",
                bbox_inches="tight"
            )
            plt.close(grayscale_histogram_fig)
            grayscale_histogram_base64 = base64.b64encode(
                grayscale_histogram_buffer.getvalue()
            ).decode("utf-8")
            st.markdown(
                f'<img src="data:image/png;base64,{grayscale_histogram_base64}" '
                'style="display:block;width:100%;max-height:260px;'
                'object-fit:contain;border-radius:12px;" '
                'alt="Histogram kecerahan grayscale">',
                unsafe_allow_html=True
            )

        # ======================================
        # 6. PREPROCESSING GAMBAR SESUAI KEBUTUHAN INPUT MODEL
        # ======================================

        # Mengubah ukuran gambar menjadi 224 x 224 piksel sesuai konfigurasi model.
        resized_image = image.resize(IMAGE_SIZE)

        image_array = np.array(resized_image, dtype=np.float32)

        # Menambahkan dimensi batch sehingga bentuknya sesuai untuk model: (1, 224, 224, 3).
        image_array = np.expand_dims(image_array, axis=0)

        # Nilai piksel 0-255 belum dinormalisasi di aplikasi karena model memiliki layer Rescaling(1/255).

        with preprocessing_tab:
            original_view, resized_view, grayscale_view, edge_view = st.tabs(
                ["Gambar asli", "Resize 224", "Grayscale", "Deteksi tepi"]
            )

            def show_png_preview(pillow_image, alt_text, max_height="260px"):
                # Mengonversi gambar PIL menjadi PNG berbasis base64 agar dapat ditampilkan sebagai HTML.
                preview_buffer = BytesIO()
                pillow_image.save(preview_buffer, format="PNG")
                preview_data = base64.b64encode(
                    preview_buffer.getvalue()
                ).decode("utf-8")
                st.markdown(
                    f'<img src="data:image/png;base64,{preview_data}" '
                    f'style="display:block;width:100%;max-height:{max_height};'
                    'object-fit:contain;border-radius:16px;" '
                    f'alt="{alt_text}">',
                    unsafe_allow_html=True
                )

            with original_view:
                show_png_preview(image, "Gambar asli")

            with resized_view:
                # Menampilkan hasil resize yang benar-benar akan memiliki bentuk sesuai input model.
                resized_buffer = BytesIO()
                resized_image.save(resized_buffer, format="PNG")
                resized_base64 = base64.b64encode(resized_buffer.getvalue()).decode("utf-8")
                st.markdown(
                    f'<img src="data:image/png;base64,{resized_base64}" '
                    'style="display:block;width:100%;max-height:260px;'
                    'object-fit:contain;border-radius:16px;" '
                    'alt="Hasil preprocessing 224 kali 224 piksel">'
                    '<p style="text-align:center;color:#758076;font-size:0.9rem;">'
                    'Ukuran model: 224 x 224 piksel</p>',
                    unsafe_allow_html=True
                )

            with grayscale_view:
                # Grayscale hanya digunakan sebagai visualisasi analisis, bukan input CNN.
                grayscale_image = image.convert("L")
                show_png_preview(grayscale_image, "Gambar grayscale")
                st.caption(
                    "Grayscale adalah visualisasi analisis. "
                    "Model CNN menerima gambar RGB dengan tiga kanal."
                )

            with edge_view:
                # Canny digunakan untuk analisis visual pendukung dan tidak dikirim ke model.
                edge_source = np.array(image.resize(IMAGE_SIZE).convert("L"))
                edge_map = cv2.Canny(edge_source, threshold1=50, threshold2=150)
                edge_image = Image.fromarray(edge_map, mode="L")
                show_png_preview(edge_image, "Peta deteksi tepi Canny")
                st.caption(
                    "Canny digunakan sebagai analisis pendukung. "
                    "Peta tepi ini tidak dikirim ke model."
                )

            preprocess_detail_column_1, preprocess_detail_column_2 = st.columns([1, 1])
            with preprocess_detail_column_1:
                st.markdown(
                    """
                    **Tahapan yang benar-benar digunakan model**

                    1. Konversi gambar ke RGB
                    2. Resize menjadi 224 x 224 piksel
                    3. Konversi ke array numerik
                    4. Tambah dimensi batch
                    5. Normalisasi 1/255 oleh model
                    """
                )
            with preprocess_detail_column_2:
                st.code(
                    f"Shape input: {image_array.shape}\n"
                    f"Tipe data: {image_array.dtype}\n"
                    f"Rentang asli: 0-255",
                    language="text"
                )

        with info_tab:
            original_width, original_height = image.size
            red_mean = image_array_original[:, :, 0].mean()
            green_mean = image_array_original[:, :, 1].mean()
            blue_mean = image_array_original[:, :, 2].mean()

            info_column_1, info_column_2, info_column_3 = st.columns(3)
            info_column_1.metric("Ukuran asli", f"{original_width} x {original_height}")
            info_column_2.metric("Mode warna", "RGB")
            info_column_3.metric("Jumlah piksel", f"{original_width * original_height:,}")

            channel_info_column_1, channel_info_column_2, channel_info_column_3 = st.columns(3)
            channel_info_column_1.metric("Rata-rata merah", f"{red_mean:.2f}")
            channel_info_column_2.metric("Rata-rata hijau", f"{green_mean:.2f}")
            channel_info_column_3.metric("Rata-rata biru", f"{blue_mean:.2f}")

        # ======================================
        # 7. MEMANGGIL MODEL CNN UNTUK MELAKUKAN PREDIKSI
        # ======================================

        with upload_column:
            identify_clicked = st.button(
                "Identifikasi penyakit",
                type="primary",
                disabled=uploaded_file is None
            )

        if identify_clicked:

            with st.status("Memproses gambar untuk prediksi...", expanded=True) as process_status:
                # Memberikan status proses singkat kepada pengguna sebelum hasil ditampilkan.
                st.write("Gambar telah dikonversi ke format RGB")
                st.write("Ukuran gambar disesuaikan menjadi 224 x 224 piksel")
                st.write("Data gambar dikirim ke model CNN")

                # Model menghasilkan satu larik probabilitas untuk setiap kelas penyakit.
                predictions = model.predict(image_array, verbose=0)

                # Memilih kelas dengan probabilitas tertinggi sebagai hasil prediksi utama.
                predicted_index = int(np.argmax(predictions[0]))
                predicted_class = CLASSES[predicted_index]
                confidence = float(predictions[0][predicted_index])

                st.write("Probabilitas setiap penyakit telah dihitung")
                process_status.update(
                    label="Analisis selesai",
                    state="complete",
                    expanded=False
                )

            # ==================================
            # 8. MENAMPILKAN KELAS PREDIKSI DAN TINGKAT KEYAKINAN
            # ==================================

            st.write("")
            st.markdown('<p class="section-label">Hasil analisis</p>', unsafe_allow_html=True)
            st.subheader(DISEASE_NAMES[predicted_class])
            st.write(
                "Prediksi teratas berdasarkan foto yang diunggah. "
                "Periksa tingkat keyakinan dan rincian kelas berikut."
            )

            result_column, note_column = st.columns([1, 2])
            with result_column:
                st.metric(
                    label="Tingkat keyakinan",
                    value=f"{confidence * 100:.2f}%"
                )
            with note_column:
                st.info(
                    "Hasil ini merupakan prediksi model, bukan diagnosis pasti. "
                    "Konsultasikan dengan ahli pertanian untuk memastikan kondisi tanaman."
                )

            # ==================================
            # 9. MENAMPILKAN PERBANDINGAN PROBABILITAS SEMUA KELAS
            # ==================================

            st.subheader("Probabilitas setiap kelas")
            # Progress bar memudahkan pengguna membandingkan kemungkinan masing-masing penyakit.
            probability_columns = st.columns(len(CLASSES))
            for index, class_name in enumerate(CLASSES):
                probability = float(predictions[0][index])
                with probability_columns[index]:
                    st.write(f"**{DISEASE_NAMES[class_name]}**")
                    st.progress(probability, text=f"{probability * 100:.2f}%")

    except Exception as error:
        st.error(f"Gambar gagal diproses: {error}")

else:
    with preview_column:
        # Menampilkan keadaan kosong sebelum pengguna memilih atau mengambil foto.
        st.subheader("2. Pratinjau foto")
        st.info("Pratinjau gambar akan muncul di sini setelah foto dipilih.")

# ==========================================
# 10. MENAMPILKAN CATATAN FOOTER APLIKASI
# ==========================================

st.write("")
st.caption(
    "Identifikasi Penyakit Tanaman Padi | CNN | Gunakan foto yang jelas untuk hasil terbaik."
)