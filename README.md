# Klasifikasi Aksara Sunda - Model Hibrida ResNet50-GLCM-SVM

Program Python untuk klasifikasi aksara Sunda menggunakan pendekatan hibrida yang menggabungkan ekstraksi fitur dari ResNet50, GLCM, Contour Geometry, dan Skeleton Topology dengan classifier SVM.

## Daftar Isi

- [Fitur Utama](#fitur-utama)
- [Prasyarat Sistem](#prasyarat-sistem)
- [Instalasi](#instalasi)
- [Struktur Project](#struktur-project)
- [Cara Penggunaan](#cara-penggunaan)
- [Konfigurasi](#konfigurasi)
- [Output](#output)
- [Troubleshooting](#troubleshooting)

## Fitur Utama

### 1. Augmentasi Data yang Fleksibel
- Delapan jenis augmentasi: Rotasi, Pergeseran, Zoom In/Out, Shear, Dilasi, Erosi, Variasi Kontras
- Sistem kombinatorial dengan toggle aktivasi untuk setiap jenis
- Parameter yang dapat disesuaikan untuk eksperimen penelitian

### 2. Preprocessing Pipeline Lengkap
- Segmentasi (Grayscale atau HSV)
- Thresholding (Otsu atau Color Thresholding)
- Deteksi Kontur dengan filtering otomatis
- Masking dengan padding dinamis
- Skeletonisasi (Zhang-Suen, Thinning, OpenCV)

### 3. Multi-Feature Extraction
- **ResNet50**: 2048 fitur deep learning
- **GLCM**: 72 fitur tekstur
- **Contour Geometry**: 10 fitur geometri
- **Skeleton Topology**: 4 fitur topologi
- **Total**: 2134 fitur per gambar

### 4. Reproducible Research
- Konfigurasi tersimpan dalam YAML dan JSON
- Auto-detect folder preprocessing terbaru
- Tracking lengkap untuk setiap eksperimen

## Prasyarat Sistem

### Perangkat Keras
- **CPU**: Prosesor multi-core (minimum 4 core)
- **RAM**: Minimum 8 GB, direkomendasikan 16 GB
- **GPU** (Opsional, sangat direkomendasikan):
  - NVIDIA GPU dengan CUDA support
  - Minimum 4 GB VRAM

### Perangkat Lunak
- **Sistem Operasi**: Windows 10/11, Linux, macOS
- **Python**: Versi 3.8 - 3.12
- **UV**: Package manager (direkomendasikan)

## Instalasi

### Langkah 1: Instalasi UV (Direkomendasikan)

UV adalah package manager Python modern yang lebih cepat dibandingkan pip.

**Windows:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux/macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Verifikasi:**
```bash
uv --version
```

### Langkah 2: Setup Python Environment

```bash
# Install Python 3.11
uv python install 3.11

# Pin Python version
cd klasifikasi_aksara_sunda
uv python pin 3.11
```

### Langkah 3: Instalasi CUDA dan PyTorch

#### A. Cek GPU

```bash
nvidia-smi
```

#### B. Install Driver NVIDIA (Jika Belum Ada)

**Windows:**
1. Download dari https://www.nvidia.com/Download/index.aspx
2. Install dan restart

**Linux:**
```bash
sudo apt update
sudo apt install nvidia-driver-535
sudo reboot
```

#### C. Install PyTorch

**Dengan GPU:**
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Tanpa GPU:**
```bash
uv pip install torch torchvision torchaudio
```

#### D. Verifikasi

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

### Langkah 4: Install Dependencies

```bash
uv pip install -r requirements.txt
```

## Struktur Project

```
klasifikasi_aksara_sunda/
├── config/config.yaml
├── data/raw/              # Dataset input
├── src/
│   ├── 01_data_splitting.py
│   ├── 02_preprocessing.py
│   ├── 03_feature_extraction.py
│   ├── 04_feature_fusion.py
│   ├── 05_train_model.py
│   ├── 06_evaluate_model.py
│   ├── run_all.py        # Master script
│   └── utils/
├── output/               # Hasil processing
└── models/               # Model terlatih
```

## Cara Penggunaan

### Persiapan Dataset

Struktur folder:
```
data/raw/
├── ka/
│   ├── img001.jpg
│   └── ...
└── ga/
    └── ...
```

### Menjalankan Pipeline

#### Full Automation (Direkomendasikan)

```bash
cd src
uv run python run_all.py
```

Estimasi waktu: 15-30 menit

#### Manual Step-by-Step

```bash
cd src
uv run python 01_data_splitting.py
uv run python 02_preprocessing.py
uv run python 03_feature_extraction.py
uv run python 04_feature_fusion.py
uv run python 05_train_model.py
uv run python 06_evaluate_model.py
```

## Output

```
output/
├── preprocessing_YYYYMMDD_HHMMSS/
│   ├── train/
│   │   ├── 1_augmented/
│   │   ├── 4_contour_visual/   # Validasi visual
│   │   ├── 5_masked/
│   │   └── 6_skeleton/
│   ├── features_train.csv
│   └── config.json
└── evaluation/
    ├── evaluation_results.xlsx
    └── confusion_matrix.png
```

## Troubleshooting

### GPU Tidak Terdeteksi
1. Cek driver: `nvidia-smi`
2. Reinstall PyTorch dengan CUDA
3. Restart terminal

### CUDA Out of Memory
1. Tutup aplikasi lain
2. Gunakan CPU mode

### Preprocessing Lama
1. Nonaktifkan augmentasi di config
2. Kurangi parameter

## Estimasi Waktu

**Dataset 100 gambar:**

| Tahap | GPU | CPU |
|-------|-----|-----|
| Preprocessing | 10-15 min | 10-15 min |
| Feature Extraction | 1-2 min | 3-5 min |
| Training | 1-2 min | 1-2 min |
| **Total** | **15-20 min** | **18-25 min** |

## Tips Penelitian

1. Eksperimen bertahap dengan augmentasi minimal
2. Simpan konfigurasi untuk reproducibility
3. Validasi visual di folder contour_visual
4. Parameter tuning SVM (kernel, C, gamma)
5. Monitor GPU dengan nvidia-smi

---

Dikembangkan untuk penelitian klasifikasi Aksara Sunda.
