"""
03 - Feature Extraction
Ekstraksi fitur dari gambar menggunakan ResNet50, GLCM, Contour Geometry, dan Skeleton Topology
"""

import os
import cv2
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from pathlib import Path
from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops
import sys

sys.path.append(str(Path(__file__).parent))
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


# Ekstraktor fitur menggunakan ResNet50 (pretrained)
class ResNet50FeatureExtractor:
    
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load pretrained ResNet50
        self.model = models.resnet50(pretrained=config['pretrained'])
        # Hapus layer terakhir (classifier)
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Transform untuk preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # Ekstraksi fitur dari satu gambar
    def extract(self, image_path: Path) -> np.ndarray:
        # Baca gambar
        img = cv2.imread(str(image_path))
        if img is None:
            return np.zeros(2048)
        
        # Padding untuk menjaga aspect ratio
        if self.config['use_padding']:
            img = self._add_padding(img)
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Transform
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(img_tensor)
        
        # Flatten
        features = features.cpu().numpy().flatten()
        return features

    # Fungsi untuk menambahkan padding agar gambar menjadi square
    def _add_padding(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        target_size = 224
        
        if h > w:
            pad_w = (h - w) // 2
            padded = cv2.copyMakeBorder(image, 0, 0, pad_w, pad_w, 
                                       cv2.BORDER_CONSTANT, 
                                       value=self.config['padding_color'])
        elif w > h:
            pad_h = (w - h) // 2
            padded = cv2.copyMakeBorder(image, pad_h, pad_h, 0, 0, 
                                       cv2.BORDER_CONSTANT, 
                                       value=self.config['padding_color'])
        else:
            padded = image
        
        return padded


# Ekstraktor fitur menggunakan GLCM (Gray Level Co-occurrence Matrix)
class GLCMFeatureExtractor:
    
    def __init__(self, config: dict):
        self.config = config

    # Ekstraksi fitur GLCM dari satu gambar
    def extract(self, image_path: Path) -> np.ndarray:
        # Baca gambar
        img = cv2.imread(str(image_path))
        if img is None:
            return np.zeros(len(self.config['properties']) * len(self.config['distances']) * len(self.config['angles']))
        
        # Convert ke grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Hitung GLCM
        distances = self.config['distances']
        angles = [np.deg2rad(a) for a in self.config['angles']]
        
        glcm = graycomatrix(gray, 
                           distances=distances, 
                           angles=angles,
                           levels=self.config['levels'],
                           symmetric=self.config['symmetric'],
                           normed=self.config['normed'])
        
        # Ekstraksi properties
        features = []
        for prop in self.config['properties']:
            prop_values = graycoprops(glcm, prop).flatten()
            features.extend(prop_values)
        
        return np.array(features)


class ContourGeometryExtractor:

    def __init__(self, config: dict):
        self.config = config

    # Ekstraksi fitur geometri dari satu gambar
    def extract(self, image_path: Path) -> np.ndarray:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros(10)
        
        # Threshold untuk mendapatkan binary image
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Cari kontur
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return np.zeros(10)
        
        # Ambil kontur terbesar
        contour = max(contours, key=cv2.contourArea)
        
        # Ekstraksi fitur geometri
        features = {}
        
        # Area
        features['area'] = cv2.contourArea(contour)
        
        # Perimeter
        features['perimeter'] = cv2.arcLength(contour, True)
        
        # Bounding box
        x, y, w, h = cv2.boundingRect(contour)
        features['aspect_ratio'] = float(w) / h if h > 0 else 0
        
        # Extent
        rect_area = w * h
        features['extent'] = features['area'] / rect_area if rect_area > 0 else 0
        
        # Solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        features['solidity'] = features['area'] / hull_area if hull_area > 0 else 0
        features['convex_hull_area'] = hull_area
        
        # Equivalent diameter
        features['equivalent_diameter'] = np.sqrt(4 * features['area'] / np.pi)
        
        # Moments untuk eccentricity
        moments = cv2.moments(contour)
        if moments['m00'] > 0:
            # Major and minor axis (dari ellipse fitting)
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                (_, _), (MA, ma), _ = ellipse
                features['major_axis'] = max(MA, ma)
                features['minor_axis'] = min(MA, ma)
                
                # Eccentricity
                if features['major_axis'] > 0:
                    features['eccentricity'] = np.sqrt(1 - (features['minor_axis'] / features['major_axis'])**2)
                else:
                    features['eccentricity'] = 0
            else:
                features['major_axis'] = 0
                features['minor_axis'] = 0
                features['eccentricity'] = 0
        else:
            features['major_axis'] = 0
            features['minor_axis'] = 0
            features['eccentricity'] = 0
        
        # Konversi ke array
        feature_array = [features.get(f, 0) for f in self.config['features']]
        return np.array(feature_array)


# Ekstraktor fitur topologi dari skeleton
class SkeletonTopologyExtractor:
    
    def __init__(self, config: dict):
        self.config = config
        self.skeleton_processor = SkeletonProcessor({'method': 'zhang_suen'})
    
    def extract(self, image_path: Path) -> np.ndarray:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros(4)
        
        # Pastikan binary
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        
        # Ekstraksi fitur topologi
        features_dict = self.skeleton_processor.extract_topology_features(binary)
        
        # Konversi ke array sesuai urutan di config
        feature_array = [features_dict.get(f, 0) for f in self.config['features']]
        return np.array(feature_array)


def extract_features_from_folder(masked_folder: Path, skeleton_folder: Path, 
                                 resnet_extractor, glcm_extractor, 
                                 contour_extractor, skeleton_extractor) -> pd.DataFrame:
    
    all_features = []
    
    # Ambil semua kelas
    classes = [d for d in masked_folder.iterdir() if d.is_dir()]
    
    print(f"Mengekstraksi fitur dari {len(classes)} kelas...")
    
    for class_folder in classes:
        class_name = class_folder.name
        
        # Ambil semua gambar
        image_files = list(class_folder.glob("*.png"))
        
        print(f"\nKelas '{class_name}': {len(image_files)} gambar")
        
        for img_file in tqdm(image_files, desc=f"  Ekstraksi {class_name}"):
            try:
                # Path ke skeleton
                skeleton_path = skeleton_folder / class_name / img_file.name
                
                # Ekstraksi fitur dari setiap jalur
                resnet_features = resnet_extractor.extract(img_file)
                glcm_features = glcm_extractor.extract(img_file)
                contour_features = contour_extractor.extract(img_file)
                
                if skeleton_path.exists():
                    skeleton_features = skeleton_extractor.extract(skeleton_path)
                else:
                    skeleton_features = np.zeros(4)
                
                # Gabungkan semua fitur
                combined_features = np.concatenate([
                    resnet_features,
                    glcm_features,
                    contour_features,
                    skeleton_features
                ])
                
                # Simpan dengan label
                feature_dict = {
                    'filename': img_file.name,
                    'class': class_name,
                    'features': combined_features
                }
                
                all_features.append(feature_dict)
                
            except Exception as e:
                print(f"    Error pada {img_file.name}: {str(e)}")
                continue
    
    # Konversi ke DataFrame
    df = pd.DataFrame(all_features)
    
    # Expand fitur array menjadi kolom terpisah
    if len(df) > 0:
        features_expanded = pd.DataFrame(
            df['features'].tolist(),
            columns=[f'feature_{i}' for i in range(len(df['features'].iloc[0]))]
        )
        df = pd.concat([df[['filename', 'class']], features_expanded], axis=1)
    
    return df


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
    print("FEATURE EXTRACTION - KLASIFIKASI AKSARA SUNDA")
    print("="*60)
    
    # Load konfigurasi
    config = load_config()
    
    # Coba ambil folder preprocessing terbaru otomatis
    latest_folder = get_latest_preprocessing_folder()
    
    if latest_folder:
        print(f"\nDitemukan folder preprocessing terbaru: {latest_folder.name}")
        use_latest = input("Gunakan folder ini? (Y/n): ").strip().lower()
        
        if use_latest == '' or use_latest == 'y':
            preprocessing_output = str(latest_folder)
        else:
            preprocessing_output = input("Masukkan path ke folder hasil preprocessing: ").strip()
    else:
        print("\nFolder preprocessing tidak ditemukan di output/")
        preprocessing_output = input("Masukkan path ke folder hasil preprocessing (misal: output/preprocessing_20241127_120000): ").strip()
    
    if not Path(preprocessing_output).exists():
        print(f"Error: Path {preprocessing_output} tidak ditemukan!")
        return
    
    # Inisialisasi extractors
    print("\nInisialisasi feature extractors...")
    resnet_extractor = ResNet50FeatureExtractor(config['feature_extraction']['resnet50'])
    glcm_extractor = GLCMFeatureExtractor(config['feature_extraction']['glcm'])
    contour_extractor = ContourGeometryExtractor(config['feature_extraction']['contour_geometry'])
    skeleton_extractor = SkeletonTopologyExtractor(config['feature_extraction']['skeleton_topology'])
    
    # Extract train features
    print("\n" + "="*60)
    print("EKSTRAKSI FITUR TRAIN DATA")
    print("="*60)
    
    train_masked = Path(preprocessing_output) / "train" / "5_masked"
    train_skeleton = Path(preprocessing_output) / "train" / "6_skeleton"
    
    if train_masked.exists():
        train_df = extract_features_from_folder(
            train_masked, train_skeleton,
            resnet_extractor, glcm_extractor, contour_extractor, skeleton_extractor
        )
        
        # Simpan ke CSV
        output_path = Path(preprocessing_output) / "features_train.csv"
        train_df.to_csv(output_path, index=False)
        print(f"\n✓ Fitur train disimpan ke: {output_path}")
        print(f"  Shape: {train_df.shape}")
    
    # Extract test features
    print("\n" + "="*60)
    print("EKSTRAKSI FITUR TEST DATA")
    print("="*60)
    
    test_masked = Path(preprocessing_output) / "test" / "5_masked"
    test_skeleton = Path(preprocessing_output) / "test" / "6_skeleton"
    
    if test_masked.exists():
        test_df = extract_features_from_folder(
            test_masked, test_skeleton,
            resnet_extractor, glcm_extractor, contour_extractor, skeleton_extractor
        )
        
        # Simpan ke CSV
        output_path = Path(preprocessing_output) / "features_test.csv"
        test_df.to_csv(output_path, index=False)
        print(f"\n✓ Fitur test disimpan ke: {output_path}")
        print(f"  Shape: {test_df.shape}")
    
    print("\n" + "="*60)
    print("FEATURE EXTRACTION SELESAI!")
    print("="*60)


if __name__ == "__main__":
    main()

