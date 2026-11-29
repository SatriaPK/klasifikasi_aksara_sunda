"""
02 - Preprocessing Pipeline
Pipeline lengkap untuk preprocessing: Augmentasi -> Segmentasi -> Thresholding -> Cleaning -> Kontur -> Masking -> Skeleton
Support multi-processing untuk parallel execution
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
from multiprocessing import Pool, cpu_count
from functools import partial

# Import modul utils
sys.path.append(str(Path(__file__).parent))
from utils.augmentation import DataAugmentation
from utils.segmentation import ImageSegmentation, ImageThresholding
from utils.contour import ContourProcessor, ImageMasking
from utils.skeleton import SkeletonProcessor
from utils.cleaning import ImageCleaning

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
                           augmentor, segmentor, thresholder, cleaner, contour_processor, 
                           masker, skeleton_processor, threshold_method: str, config: dict):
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
            
            # 3.5. Cleaning (conditional based on config)
            if config['cleaning'].get('enable', True):
                cleaned, _ = cleaner.clean_image(thresholded)
                clean_output_path = output_base / "3.5_cleaned" / class_name
                clean_output_path.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(clean_output_path / f"{full_name}.png"), cleaned)
                
                # Use cleaned image for contour
                image_for_contour = cleaned
            else:
                # Skip cleaning, use thresholded directly
                image_for_contour = thresholded
            
            # 4. Kontur (gunakan appropriate image)
            contours, mask, contour_vis = contour_processor.process_image(image_for_contour, aug_img)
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
    cleaner = ImageCleaning(config['cleaning'])  # NEW!
    contour_processor = ContourProcessor(config['contour'])
    masker = ImageMasking(config['masking'])
    skeleton_processor = SkeletonProcessor(config['skeleton'])
    
    threshold_method = segmentor.get_threshold_method()
    classes = [d for d in split_path.iterdir() if d.is_dir()]
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING {split_type.upper()} DATA")
    print(f"{'='*60}")
    print(f"Ditemukan {len(classes)} kelas")
    print(f"Image Cleaning: {'ENABLED' if cleaner.enable else 'DISABLED'}\n")
    
    for class_folder in classes:
        class_name = class_folder.name
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(list(class_folder.glob(ext)))
        
        print(f"Memproses kelas '{class_name}' ({len(image_files)} gambar)...")
        
        for img_file in tqdm(image_files, desc=f"  {class_name}"):
            process_image_pipeline(
                img_file, class_name, output_base, 
                augmentor, segmentor, thresholder, cleaner, contour_processor, 
                masker, skeleton_processor, threshold_method, config
            )
    
    print(f"\nPreprocessing {split_type} selesai!")


# Wrapper function untuk multiprocessing
def process_single_image_wrapper(args):
    image_path, class_name, output_base, config, threshold_method = args
    
    try:
        # Re-initialize processors di dalam worker
        augmentor = DataAugmentation(config['augmentation'])
        segmentor = ImageSegmentation(config['segmentation'])
        thresholder = ImageThresholding(config['thresholding'])
        cleaner = ImageCleaning(config['cleaning'])
        contour_processor = ContourProcessor(config['contour'])
        masker = ImageMasking(config['masking'])
        skeleton_processor = SkeletonProcessor(config['skeleton'])
        
        # Process image menggunakan existing pipeline
        # Pass config untuk conditional cleaning
        process_image_pipeline(
            image_path, class_name, output_base,
            augmentor, segmentor, thresholder, cleaner, contour_processor,
            masker, skeleton_processor, threshold_method, config
        )
        
        return (True, image_path.stem, None)
        
    except Exception as e:
        return (False, image_path.stem, str(e))


# Fungsi preprocessing dengan multiprocessing support
def preprocess_dataset_parallel(split_path: str, output_base_path: str, config: dict, 
                                split_type: str = "train", n_workers: int = -1):
    split_path = Path(split_path)
    output_base = Path(output_base_path)
    
    # Determine threshold method (dari segmentation config)
    temp_segmentor = ImageSegmentation(config['segmentation'])
    threshold_method = temp_segmentor.get_threshold_method()
    
    # Get all classes
    classes = [d for d in split_path.iterdir() if d.is_dir()]
    
    # Determine optimal worker count
    if n_workers == -1:
        n_workers = cpu_count()
    elif n_workers <= 0:
        n_workers = 1
    
    # For small datasets, limit workers
    total_images = sum(len(list(c.glob('*.[jp][pn][g]*'))) for c in classes)
    n_workers = min(n_workers, max(1, total_images // 10))  # At least 10 images per worker
    
    use_multiprocessing = n_workers > 1
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING {split_type.upper()} DATA - {'PARALLEL' if use_multiprocessing else 'SEQUENTIAL'} MODE")
    print(f"{'='*60}")
    print(f"Ditemukan {len(classes)} kelas")
    print(f"Total images: {total_images}")
    
    # Check cleaning status
    temp_cleaner = ImageCleaning(config['cleaning'])
    print(f"Image Cleaning: {'ENABLED' if temp_cleaner.enable else 'DISABLED'}")
    
    if use_multiprocessing:
        print(f"Workers: {n_workers} (parallel processing)")
    else:
        print(f"Workers: 1 (sequential processing)")
    print()
    
    # Process each class
    total_success = 0
    total_errors = 0
    
    for class_folder in classes:
        class_name = class_folder.name
        
        # Collect all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(list(class_folder.glob(ext)))
        
        if not image_files:
            continue
        
        print(f"Memproses kelas '{class_name}' ({len(image_files)} gambar)...")
        
        # Prepare tasks
        tasks = [
            (img_file, class_name, output_base, config, threshold_method)
            for img_file in image_files
        ]
        
        if use_multiprocessing:
            # Parallel processing dengan Pool
            with Pool(processes=n_workers) as pool:
                results = list(tqdm(
                    pool.imap(process_single_image_wrapper, tasks),
                    total=len(tasks),
                    desc=f"  {class_name}",
                    unit="img"
                ))
        else:
            # Sequential processing (fallback)
            results = []
            for task in tqdm(tasks, desc=f"  {class_name}", unit="img"):
                results.append(process_single_image_wrapper(task))
        
        # Count results
        success = sum(1 for r in results if r[0])
        errors = sum(1 for r in results if not r[0])
        
        total_success += success
        total_errors += errors
        
        # Print errors if any
        if errors > 0:
            print(f"    ⚠ {errors} errors occurred")
            for result in results:
                if not result[0]:
                    print(f"      - {result[1]}: {result[2]}")
    
    print(f"\n{'='*60}")
    print(f"PREPROCESSING {split_type.upper()} SELESAI!")
    print(f"{'='*60}")
    print(f"✓ Success: {total_success} images")
    if total_errors > 0:
        print(f"✗ Errors: {total_errors} images")
    print()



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
    
    # Get n_workers from config
    n_workers = config['general'].get('n_jobs', -1)
    use_multiprocessing = config['general'].get('use_multiprocessing', True)
    
    # Override if explicitly disabled
    if not use_multiprocessing:
        n_workers = 1
    
    print(f"Configuration:")
    print(f"  Multi-processing: {'ENABLED' if n_workers != 1 else 'DISABLED'}")
    print(f"  Workers: {n_workers if n_workers > 0 else 'auto (all cores)'}")
    
    # Preprocess train data
    train_path = project_root / "data" / "split" / "train"
    if train_path.exists():
        train_output = output_base / "train"
        preprocess_dataset_parallel(
            str(train_path), 
            train_output, 
            config, 
            "train", 
            n_workers=n_workers
        )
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
        preprocess_dataset_parallel(
            str(test_path), 
            test_output, 
            test_config, 
            "test", 
            n_workers=n_workers
        )
    else:
        print(f"Warning: {test_path} tidak ditemukan.")
    
    print("\n" + "="*60)
    print("PREPROCESSING SELESAI!")
    print("="*60)
    print(f"Output: {output_base_path}")


if __name__ == "__main__":
    main()


