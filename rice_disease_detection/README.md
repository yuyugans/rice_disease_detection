# Deteksi Penyakit Daun Padi

Proyek machine learning untuk mengklasifikasikan gambar daun padi menjadi:

- Blast
- Blight
- Tungro

## Struktur folder

- `app/` - antarmuka Streamlit dan fitur upload, kamera, analisis, serta prediksi.
- `src/` - skrip preprocessing, eksplorasi, training, evaluasi, dan pemeriksaan.
- `dataset/raw/` - gambar asli yang dikelompokkan berdasarkan kelas penyakit.
- `dataset/processed/` - dataset hasil pembagian train, validation, dan test.
- `models/` - model TensorFlow, grafik training, dan hasil evaluasi.
- `notebooks/` - ruang untuk eksperimen Jupyter atau analisis tambahan.

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Alur penggunaan

1. Jalankan pemeriksaan lingkungan:

   ```powershell
   python src/check_environment.py
   ```

2. Jalankan preprocessing dataset:

   ```powershell
   python src/preprocessing.py
   ```

3. Latih model:

   ```powershell
   python src/train.py
   ```

4. Evaluasi model:

   ```powershell
   python src/evaluate.py
   ```

5. Jalankan aplikasi Streamlit:

   ```powershell
   streamlit run app/app.py
   ```

## Catatan

- Urutan kelas harus tetap `blast`, `blight`, `tungro`.
- Model final disimpan sebagai `models/rice_disease_cnn.keras`.
- Prediksi aplikasi merupakan hasil estimasi model dan bukan diagnosis profesional.
