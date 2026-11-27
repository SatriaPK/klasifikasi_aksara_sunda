"""
01 - Data Splitting
Membagi dataset menjadi training dan testing set
"""

import os
import shutil
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Fungsi untuk load konfigurasi dari file YAML
def load_config(config_path: str = None):
    if config_path is None:
        # Gunakan absolute path berdasarkan lokasi script
        script_dir = Path(__file__).parent
        config_path = script_dir.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

# Fungsi untuk split dataset
def split_dataset(raw_data_path: str, output_path: str, test_size: float, random_seed: int):

    raw_path = Path(raw_data_path)
    
    # Buat folder output
    train_path = Path(output_path) / "train"
    test_path = Path(output_path) / "test"
    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)
    
    # Ambil semua kelas (folder)
    classes = [d for d in raw_path.iterdir() if d.is_dir()]
    
    print(f"Ditemukan {len(classes)} kelas:")
    for cls in classes:
        print(f"  - {cls.name}")
    
    print(f"\nMemulai splitting dataset (test_size={test_size})...\n")
    
    # Split untuk setiap kelas
    for class_folder in tqdm(classes, desc="Splitting classes"):
        class_name = class_folder.name
        
        # Ambil semua file gambar
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(list(class_folder.glob(ext)))
        
        if len(image_files) == 0:
            print(f"  Warning: Tidak ada gambar di kelas {class_name}")
            continue
        
        # Split train-test
        train_files, test_files = train_test_split(
            image_files, 
            test_size=test_size, 
            random_state=random_seed
        )
        
        # Buat folder kelas di train dan test
        train_class_path = train_path / class_name
        test_class_path = test_path / class_name
        train_class_path.mkdir(exist_ok=True)
        test_class_path.mkdir(exist_ok=True)
        
        # Copy file ke train
        for img_file in train_files:
            shutil.copy2(img_file, train_class_path / img_file.name)
        
        # Copy file ke test
        for img_file in test_files:
            shutil.copy2(img_file, test_class_path / img_file.name)
        
        print(f"  {class_name}: {len(train_files)} train, {len(test_files)} test")
    
    print(f"\nSplitting selesai!")
    print(f"  Train: {train_path}")
    print(f"  Test: {test_path}")


def main():
    # Load konfigurasi
    config = load_config()
    
    # Path - gunakan absolute path
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    raw_data_path = project_root / "data" / "raw"
    output_path = project_root / "data" / "split"
    
    # Parameter splitting
    test_size = config['splitting']['test_size']
    random_seed = config['splitting']['random_seed']
    
    # Validasi path
    if not raw_data_path.exists():
        print(f"Error: Folder {raw_data_path} tidak ditemukan!")
        print(f"Path lengkap yang dicari: {raw_data_path.absolute()}")
        print("Silakan letakkan dataset Anda di folder data/raw/")
        print("Struktur: data/raw/kelas1/, data/raw/kelas2/, dst.")
        return
    
    # Split dataset
    split_dataset(str(raw_data_path), str(output_path), test_size, random_seed)


if __name__ == "__main__":
    main()
