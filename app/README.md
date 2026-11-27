# Web App - Klasifikasi Aksara Sunda

Web application Flask untuk klasifikasi aksara Sunda secara real-time.

## Fitur

- Canvas drawing untuk menggambar aksara
- Upload gambar
- Prediksi dengan confidence score
- Top 3 predictions
- UI minimalis hitam-putih

## Setup

### 1. Install Dependencies

```bash
cd app
uv pip install -r requirements_webapp.txt
```

### 2. Pastikan Model Sudah Trained

Model harus ada di folder `../models/`:
- `svm_model.pkl`
- `scaler.pkl`
- `model_metadata.pkl`

Config harus ada di `../config/config.yaml`

### 3. Jalankan Web App

```bash
python app.py
```

Atau dengan UV:

```bash
uv run python app.py
```

### 4. Akses Web App

Buka browser: `http://localhost:5000`

## Cara Penggunaan

### Opsi 1: Gambar di Canvas
1. Pilih tab "Gambar"
2. Gambar aksara Sunda di canvas
3. Atur ketebalan garis jika perlu
4. Klik "Prediksi"
5. Tunggu 3-5 detik
6. Lihat hasil prediksi

### Opsi 2: Upload Gambar
1. Pilih tab "Upload"
2. Drop gambar atau klik untuk browse
3. Klik "Prediksi"
4. Tunggu 3-5 detik
5. Lihat hasil prediksi

## Arsitektur

```
User Input (Canvas/Upload)
    ↓
Flask Backend
    ↓
Preprocessing (segmentasi, threshold, contour, masking, skeleton)
    ↓
Feature Extraction (ResNet50 + GLCM + Contour + Skeleton = 2134 fitur)
    ↓
SVM Prediction
    ↓
Result (Class + Confidence + Top 3)
```

## Performance

**Processing Time (Local CPU):**
- Preprocessing: ~0.3 detik
- ResNet50: ~2-3 detik
- GLCM: ~0.3 detik
- Contour + Skeleton: ~0.2 detik
- **Total: 3-4 detik**

**Processing Time (Local GPU):**
- **Total: ~1-2 detik**

## Troubleshooting

### Model tidak ditemukan
Pastikan sudah train model terlebih dahulu dengan menjalankan pipeline di folder `src/`

### Error saat loading
Cek apakah semua dependencies terinstall dan Python version 3.8-3.12

### Prediksi lambat
Gunakan GPU jika tersedia. Pastikan PyTorch terinstall dengan CUDA support.

### Canvas tidak bisa draw
Clear browser cache dan reload page

## Notes

- Model di-load sekali saat startup untuk efisiensi
- Preprocessing menggunakan config yang sama dengan training
- Tidak ada augmentasi saat prediksi (hanya untuk training)
- Semua 2134 fitur digunakan untuk menjaga konsistensi dengan model

---

Dikembangkan sebagai interface testing untuk model klasifikasi Aksara Sunda.
