"""
04 - Feature Fusion & Scaling
Menggabungkan fitur dari berbagai sumber dan melakukan scaling
"""

import pandas as pd
import numpy as np
import yaml
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


# Fungsi untuk load konfigurasi dari file YAML
def load_config(config_path: str = None):
    if config_path is None:
        # Gunakan absolute path berdasarkan lokasi script
        script_dir = Path(__file__).parent
        config_path = script_dir.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# Fungsi untuk load fitur train dan test dari CSV
def load_features(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Train data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    return train_df, test_df


# Fungsi untuk memisahkan fitur dan label
def prepare_data(train_df, test_df):
    # Kolom fitur (semua kolom kecuali 'filename' dan 'class')
    feature_columns = [col for col in train_df.columns if col.startswith('feature_')]
    
    X_train = train_df[feature_columns].values
    y_train = train_df['class'].values
    
    X_test = test_df[feature_columns].values
    y_test = test_df['class'].values
    
    print(f"\nX_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")
    
    print(f"\nJumlah kelas: {len(np.unique(y_train))}")
    print(f"Kelas: {sorted(np.unique(y_train))}")
    
    return X_train, y_train, X_test, y_test, feature_columns


# Fungsi untuk melakukan scaling fitur
def scale_features(X_train, X_test, method='standard'):
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    # Fit pada train data, transform train dan test
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nScaling selesai menggunakan {method} scaler")
    print(f"  Train mean: {X_train_scaled.mean():.4f}, std: {X_train_scaled.std():.4f}")
    print(f"  Test mean: {X_test_scaled.mean():.4f}, std: {X_test_scaled.std():.4f}")
    
    return X_train_scaled, X_test_scaled, scaler


# Fungsi untuk menyimpan data yang telah diproses
def save_processed_data(X_train, y_train, X_test, y_test, scaler, feature_columns, output_dir):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Simpan sebagai numpy arrays
    np.save(output_path / 'X_train.npy', X_train)
    np.save(output_path / 'y_train.npy', y_train)
    np.save(output_path / 'X_test.npy', X_test)
    np.save(output_path / 'y_test.npy', y_test)
    
    # Simpan scaler
    with open(output_path / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Simpan feature columns
    with open(output_path / 'feature_columns.pkl', 'wb') as f:
        pickle.dump(feature_columns, f)
    
    print(f"\nData tersimpan di: {output_path}")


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
    print("FEATURE FUSION & SCALING - KLASIFIKASI AKSARA SUNDA")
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
        print("Jalankan 02_preprocessing.py terlebih dahulu.")
        return
    
    train_features_path = Path(preprocessing_output) / "features_train.csv"
    test_features_path = Path(preprocessing_output) / "features_test.csv"
    
    if not train_features_path.exists() or not test_features_path.exists():
        print(f"Error: File fitur tidak ditemukan!")
        print(f"  Expected: {train_features_path}")
        print(f"  Expected: {test_features_path}")
        print("Jalankan 03_feature_extraction.py terlebih dahulu.")
        return
    
    # Load fitur
    print("\nMemuat fitur...")
    train_df, test_df = load_features(train_features_path, test_features_path)
    
    # Prepare data
    print("\nMempersiapkan data...")
    X_train, y_train, X_test, y_test, feature_columns = prepare_data(train_df, test_df)
    
    # Scaling
    print("\nMelakukan feature scaling...")
    scaling_method = config['feature_fusion']['scaling_method']
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, scaling_method)
    
    # Save processed data
    output_dir = Path(preprocessing_output) / "processed_data"
    save_processed_data(X_train_scaled, y_train, X_test_scaled, y_test, 
                       scaler, feature_columns, output_dir)
    
    print("\n" + "="*60)
    print("FEATURE FUSION & SCALING SELESAI!")
    print("="*60)
    print(f"Data siap untuk training model")


if __name__ == "__main__":
    main()
