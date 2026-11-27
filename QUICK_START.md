# Quick Start Guide - Klasifikasi Aksara Sunda

## Setup Awal (Hanya Sekali)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install PyTorch
Pilih sesuai hardware Anda:

**Untuk GPU (CUDA 11.8):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Untuk CPU saja:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. Persiapkan Dataset
Letakkan gambar dataset di `data/raw/` dengan struktur:
```
data/raw/
├── ka/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── ga/
│   ├── img001.jpg
│   └── ...
└── ... (folder per kelas aksara)
```

## Alur Kerja Lengkap

### Step 1: Konfigurasi Parameter
Edit `config/config.yaml` untuk mengatur:
- Augmentasi yang ingin diaktifkan (true/false)
- Parameter setiap augmentasi
- Metode segmentasi (grayscale/hsv)
- Parameter model SVM

**Contoh pengaturan dasar:**
```yaml
augmentation:
  enable_rotation: true
  enable_shift: true
  enable_zoom_in: false    # Nonaktifkan zoom in
  enable_zoom_out: false   # Nonaktifkan zoom out
  enable_shear: false      # Nonaktifkan shear
  enable_dilation: true
  enable_erosion: true
  enable_contrast: true
  
  rotation:
    angles: [-10, -5, 5, 10]  # Kurangi jumlah sudut untuk lebih cepat
```

### Step 2: Split Dataset
```bash
cd src
python 01_data_splitting.py
```
**Output:** `data/split/train/` dan `data/split/test/`

### Step 3: Preprocessing
```bash
python 02_preprocessing.py
```
**Output:** `output/preprocessing_20261127_HHMMSS/`

**Estimasi waktu:** 
- 100 gambar: ~5-10 menit
- 1000 gambar: ~30-60 menit

### Step 4: Feature Extraction
```bash
python 03_feature_extraction.py
```
Ketika diminta, masukkan path preprocessing:
```
Masukkan path ke folder hasil preprocessing: output/preprocessing_20261127_120000
```

**Estimasi waktu:** 
- 100 gambar: ~2-5 menit (CPU), ~1-2 menit (GPU)
- 1000 gambar: ~20-30 menit (CPU), ~5-10 menit (GPU)

### Step 5: Feature Fusion & Scaling
```bash
python 04_feature_fusion.py
```
Masukkan path yang sama seperti step 4.

**Estimasi waktu:** <1 menit

### Step 6: Training Model
```bash
python 05_train_model.py
```
Masukkan path yang sama seperti step 4-5.

**Estimasi waktu:** 
- 100 gambar: ~1-2 menit
- 1000 gambar: ~5-15 menit

### Step 7: Evaluasi Model
```bash
python 06_evaluate_model.py
```
Masukkan path yang sama seperti sebelumnya.

**Estimasi waktu:** <1 menit

**Output:** 
- Excel file dengan metrik lengkap di `output/evaluation/`
- Confusion matrix (PNG)

## Tips Eksperimen

### Eksperimen 1: Tanpa Augmentasi
1. Nonaktifkan semua augmentasi di `config.yaml`
2. Jalankan step 2-7
3. Catat hasil akurasi

### Eksperimen 2: Dengan Augmentasi Minimal
1. Aktifkan hanya rotation dan contrast
2. Jalankan step 2-7
3. Bandingkan dengan eksperimen 1

### Eksperimen 3: Full Augmentasi
1. Aktifkan semua augmentasi
2. Jalankan step 2-7
3. Bandingkan dengan eksperimen 1-2

### Eksperimen 4: Tuning SVM
Edit `config.yaml`:
```yaml
model:
  svm:
    kernel: "linear"  # Coba: linear, rbf, poly
    C: 10.0           # Coba: 0.1, 1.0, 10.0
    gamma: "scale"
```
Jalankan ulang step 6-7 (training dan evaluasi)

## Struktur Output

```
output/
├── preprocessing_20261127_120000/
│   ├── train/
│   │   ├── 1_augmented/
│   │   ├── 2_segmented/
│   │   ├── 3_threshold/
│   │   ├── 4_contour_visual/  ← Cek hasil di sini!
│   │   ├── 5_masked/           ← Input untuk ResNet50
│   │   └── 6_skeleton/         ← Input untuk topology
│   ├── test/
│   │   └── ... (struktur sama)
│   ├── features_train.csv
│   ├── features_test.csv
│   ├── processed_data/
│   └── config.json             ← Konfigurasi yang digunakan
└── evaluation/
    ├── evaluation_results_20261127_130000.xlsx
    └── confusion_matrix.png
```

## Troubleshooting Cepat

### "Module not found"
```bash
pip install -r requirements.txt
```

### Preprocessing terlalu lama
1. Nonaktifkan beberapa augmentasi di config.yaml
2. Kurangi parameter (misal jumlah sudut rotasi)

### "CUDA out of memory"
Tambahkan di awal script (03_feature_extraction.py):
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Gunakan CPU
```

### Augmentasi menghasilkan terlalu banyak gambar
Ini normal jika banyak augmentasi aktif. Sistem kombinatorial akan menghasilkan:
- 1 augmentasi aktif: ~6-10 variasi per gambar
- 2 augmentasi aktif: ~20-50 variasi per gambar
- 3+ augmentasi aktif: ~100+ variasi per gambar

**Solusi:** Nonaktifkan beberapa augmentasi atau kurangi parameter.

### Hasil akurasi rendah (<50%)
1. Cek preprocessing: lihat folder `4_contour_visual/`
2. Pastikan segmentasi bekerja dengan baik
3. Coba metode segmentasi lain (grayscale/hsv)
4. Tambah lebih banyak data training
5. Tuning parameter SVM

## Contoh Penelitian

### Skenario: Membandingkan 3 Konfigurasi

**Run 1: Baseline (Tanpa Augmentasi)**
```yaml
augmentation:
  enable_rotation: false
  enable_shift: false
  ...
```
Jalankan pipeline lengkap → Catat akurasi

**Run 2: Augmentasi Geometri**
```yaml
augmentation:
  enable_rotation: true
  enable_shift: true
  enable_zoom_in: true
  enable_zoom_out: true
  enable_shear: true
  ...
```
Jalankan pipeline lengkap → Catat akurasi

**Run 3: Augmentasi Morfologi**
```yaml
augmentation:
  enable_dilation: true
  enable_erosion: true
  enable_contrast: true
  ...
```
Jalankan pipeline lengkap → Catat akurasi

Bandingkan hasil di Excel untuk menentukan konfigurasi terbaik!

---
**Selamat Bereksperimen!**
