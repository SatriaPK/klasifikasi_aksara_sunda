"""
02 - Preprocessing Pipeline
Pipeline lengkap untuk preprocessing: Augmentasi -> Segmentasi -> Thresholding -> Kontur -> Masking -> Skeleton
"""

import os
import cv2
import yaml
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import sys

# Import modul utils
sys.path.append(str(Path(__file__).parent))
from utils.augmentation import DataAugmentation
from utils.segmentation import ImageSegmentation, ImageThresholding
from utils.contour import ContourProcessor, ImageMasking
from utils.skeleton import SkeletonProcessor

# Fungsi untuk load konfigurasi dari file YAML
def load_config(config_path: str = None):
    if config_path is None:
        # Gunakan absolute path berdasarkan lokasi script
        script_dir = Path(__file__).parent
        config_path = script_dir.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

# Fungsi untuk menyimpan konfigurasi ke file JSON
def save_config_to_json(config: dict, output_path: Path):
    config_file = output_path / "config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Konfigurasi disimpan ke: {config_file}")

# Fungsi untuk memproses satu gambar melalui seluruh pipeline
def process_image_pipeline(image_path: Path, class_name: str, output_base: Path, 
                           augmentor, segmentor, thresholder, contour_processor, 
                           masker, skeleton_processor, threshold_method: str):
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"  Error: Tidak dapat membaca {image_path}")
        return
    
    image_name = image_path.stem
    augmented_images = augmentor.augment_dataset(image)
    
    for aug_img, aug_name in augmented_images:
        try:
            full_name = f"{image_name}_{aug_name}"
            
            # 1. Augmentasi
            aug_output_path = output_base / "1_augmented" / class_name
            aug_output_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(aug_output_path / f"{full_name}.png"), aug_img)
            
            # 2. Segmentasi
            segmented, _ = segmentor.segment(aug_img)
            seg_output_path = output_base / "2_segmented" / class_name
            seg_output_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(seg_output_path / f"{full_name}.png"), segmented)
            
            # 3. Thresholding
            thresholded = thresholder.threshold(segmented, threshold_method, aug_img)
            thresh_output_path = output_base / "3_threshold" / class_name
            thresh_output_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(thresh_output_path / f"{full_name}.png"), thresholded)
            
            # 4. Kontur
            contours, mask, contour_vis = contour_processor.process_image(thresholded, aug_img)
            contour_output_path = output_base / "4_contour_visual" / class_name
            contour_output_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(contour_output_path / f"{full_name}.png"), contour_vis)
            
            # 5. Masking
            if mask is not None and np.any(mask > 0):
                masked = masker.apply_mask_with_padding(aug_img, mask)
                mask_output_path = output_base / "5_masked" / class_name
                mask_output_path.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_output_path / f"{full_name}.png"), masked)
                
                # 6. Skeleton
                skeleton = skeleton_processor.create_skeleton(mask)
                skel_output_path = output_base / "6_skeleton" / class_name
                skel_output_path.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(skel_output_path / f"{full_name}.png"), skeleton)
        except Exception as e:
            print(f"  Error processing {full_name}: {str(e)}")
            continue

# Fungsi utama untuk preprocessing dataset
def preprocess_dataset(split_path: str, output_base_path: str, config: dict, split_type: str = "train"):
    split_path = Path(split_path)
    output_base = Path(output_base_path)
    
    # Inisialisasi processor
    augmentor = DataAugmentation(config['augmentation'])
    segmentor = ImageSegmentation(config['segmentation'])
    thresholder = ImageThresholding(config['thresholding'])
    contour_processor = ContourProcessor(config['contour'])
    masker = ImageMasking(config['masking'])
    skeleton_processor = SkeletonProcessor(config['skeleton'])
    
    threshold_method = segmentor.get_threshold_method()
    classes = [d for d in split_path.iterdir() if d.is_dir()]
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING {split_type.upper()} DATA")
    print(f"{'='*60}")
    print(f"Ditemukan {len(classes)} kelas\n")
    
    for class_folder in classes:
        class_name = class_folder.name
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(list(class_folder.glob(ext)))
        
        print(f"Memproses kelas '{class_name}' ({len(image_files)} gambar)...")
        
        for img_file in tqdm(image_files, desc=f"  {class_name}"):
            process_image_pipeline(
                img_file, class_name, output_base, 
                augmentor, segmentor, thresholder, contour_processor, 
                masker, skeleton_processor, threshold_method
            )
    
    print(f"\nPreprocessing {split_type} selesai!")


def main():
    print("="*60)
    print("PREPROCESSING PIPELINE - KLASIFIKASI AKSARA SUNDA")
    print("="*60)
    
    config = load_config()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Gunakan absolute path
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    output_base_path = project_root / "output" / f"preprocessing_{timestamp}"
    
    print(f"\nOutput akan disimpan di: {output_base_path}\n")
    
    output_base = Path(output_base_path)
    output_base.mkdir(parents=True, exist_ok=True)
    save_config_to_json(config, output_base)
    
    # Preprocess train data
    train_path = project_root / "data" / "split" / "train"
    if train_path.exists():
        train_output = output_base / "train"
        preprocess_dataset(str(train_path), train_output, config, "train")
    else:
        print(f"Warning: {train_path} tidak ditemukan.")
    
    # Preprocess test data (tanpa augmentasi)
    test_path = project_root / "data" / "split" / "test"
    if test_path.exists():
        test_config = config.copy()
        for key in test_config['augmentation']:
            if key.startswith('enable_'):
                test_config['augmentation'][key] = False
        
        test_output = output_base / "test"
        preprocess_dataset(str(test_path), test_output, test_config, "test")
    else:
        print(f"Warning: {test_path} tidak ditemukan.")
    
    print("\n" + "="*60)
    print("PREPROCESSING SELESAI!")
    print("="*60)
    print(f"Output: {output_base_path}")


if __name__ == "__main__":
    main()


