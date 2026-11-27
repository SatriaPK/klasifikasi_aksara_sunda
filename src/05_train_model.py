"""
05 - Train Model
Training model SVM menggunakan fitur yang sudah diproses
"""

import numpy as np
import yaml
import pickle
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import time


# Fungsi untuk load konfigurasi dari file YAML
def load_config(config_path: str = None):
    if config_path is None:
        # Gunakan absolute path berdasarkan lokasi script
        script_dir = Path(__file__).parent
        config_path = script_dir.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# Fungsi untuk load data yang sudah diproses
def load_processed_data(data_dir: str):
    data_path = Path(data_dir)
    
    X_train = np.load(data_path / 'X_train.npy')
    y_train = np.load(data_path / 'y_train.npy', allow_pickle=True)
    X_test = np.load(data_path / 'X_test.npy')
    y_test = np.load(data_path / 'y_test.npy', allow_pickle=True)
    
    with open(data_path / 'scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print(f"Data loaded")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  Jumlah kelas: {len(np.unique(y_train))}")
    
    return X_train, y_train, X_test, y_test, scaler


# Train SVM model
def train_svm(X_train, y_train, config):
    svm_config = config['model']['svm']
    
    print("\nMemulai training SVM...")
    print(f"  Kernel: {svm_config['kernel']}")
    print(f"  C: {svm_config['C']}")
    print(f"  Gamma: {svm_config['gamma']}")
    
    # Inisialisasi SVM
    clf = SVC(
        kernel=svm_config['kernel'],
        C=svm_config['C'],
        gamma=svm_config['gamma'],
        class_weight=svm_config['class_weight'],
        max_iter=svm_config['max_iter'],
        random_state=svm_config['random_state'],
        verbose=True
    )
    
    # Training
    start_time = time.time()
    clf.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"\nTraining selesai dalam {training_time:.2f} detik")
    
    # Skip evaluasi training data untuk hemat waktu
    # (Training accuracy biasanya sangat tinggi/overfitting, yang penting test accuracy)
    print("  Skipping training accuracy check (akan dievaluasi di test set)")
    
    return clf, training_time


# Simpan model, scaler, dan metadata
def save_model(model, scaler, output_dir, metadata):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Simpan model
    model_path = output_path / 'svm_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Simpan scaler (untuk prediksi baru nanti)
    scaler_path = output_path / 'scaler.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    # Simpan metadata
    metadata_path = output_path / 'model_metadata.pkl'
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\nModel tersimpan di: {output_path}")
    print(f"  - svm_model.pkl")
    print(f"  - scaler.pkl")
    print(f"  - model_metadata.pkl")
    
    return model_path


# Fungsi untuk mendapatkan folder preprocessing terbaru
def get_latest_preprocessing_folder():
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    output_dir = project_root / "output"
    
    if not output_dir.exists():
        return None
    
    # Cari semua folder preprocessing_*
    preprocessing_folders = [
        d for d in output_dir.iterdir() 
        if d.is_dir() and d.name.startswith("preprocessing_")
    ]
    
    if not preprocessing_folders:
        return None
    
    # Sort berdasarkan waktu modifikasi (terbaru dulu)
    preprocessing_folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    return preprocessing_folders[0]


def main():
    print("="*60)
    print("MODEL TRAINING - KLASIFIKASI AKSARA SUNDA")
    print("="*60)
    
    # Load konfigurasi
    config = load_config()
    
    # Coba ambil folder preprocessing terbaru otomatis
    latest_folder = get_latest_preprocessing_folder()
    
    if latest_folder:
        print(f"\nMenggunakan folder preprocessing: {latest_folder.name}")
        preprocessing_output = str(latest_folder)
    else:
        print("\nError: Folder preprocessing tidak ditemukan di output/")
        print("Jalankan 02_preprocessing.py dan 04_feature_fusion.py terlebih dahulu.")
        return
    
    data_dir = Path(preprocessing_output) / "processed_data"
    
    if not data_dir.exists():
        print(f"Error: {data_dir} tidak ditemukan!")
        print("Jalankan 04_feature_fusion.py terlebih dahulu.")
        return
    
    # Load data
    print("\nMemuat data...")
    X_train, y_train, X_test, y_test, scaler = load_processed_data(data_dir)
    
    # Training
    model, training_time = train_svm(X_train, y_train, config)
    
    # Metadata
    metadata = {
        'training_time': training_time,
        'n_samples_train': len(X_train),
        'n_features': X_train.shape[1],
        'n_classes': len(np.unique(y_train)),
        'classes': sorted(np.unique(y_train).tolist()),
        'config': config['model']['svm']
    }
    
    # Extract timestamp dari preprocessing folder
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    preprocessing_folder_name = Path(preprocessing_output).name
    timestamp = preprocessing_folder_name.replace("preprocessing_", "")
    
    # Simpan model dengan timestamp yang sama
    model_output_dir = project_root / "output" / f"model_{timestamp}"
    model_path = save_model(model, scaler, str(model_output_dir), metadata)
    
    print(f"\n✓ Model disimpan di: output/model_{timestamp}/")
    print(f"  Matching dengan preprocessing: {preprocessing_folder_name}")
    
    print("\n" + "="*60)
    print("TRAINING SELESAI!")
    print("="*60)
    print(f"Model: {model_path}")


if __name__ == "__main__":
    main()
