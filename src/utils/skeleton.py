"""
Modul Skeletonisasi
Menyediakan fungsi untuk membuat skeleton dari gambar binary
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize, thin
from typing import Dict, Tuple


# Kelas untuk membuat skeleton dari gambar binary
class SkeletonProcessor:
    
    def __init__(self, config: Dict):
        self.config = config
        self.method = config.get('method', 'zhang_suen').lower()

    # Fungsi untuk skeletonisasi menggunakan algoritma Zhang-Suen
    def zhang_suen_skeleton(self, binary_image: np.ndarray) -> np.ndarray:
        # Konversi ke boolean (skimage butuh boolean)
        binary_bool = binary_image > 0
        
        # Skeletonisasi
        skeleton = skeletonize(binary_bool)
        
        # Konversi kembali ke uint8
        skeleton_uint8 = (skeleton * 255).astype(np.uint8)
        
        return skeleton_uint8

    # Fungsi untuk skeletonisasi menggunakan metode thinning
    def thinning_skeleton(self, binary_image: np.ndarray) -> np.ndarray:
        # Konversi ke boolean
        binary_bool = binary_image > 0
        
        # Thinning
        thinned = thin(binary_bool)
        
        # Konversi kembali ke uint8
        thinned_uint8 = (thinned * 255).astype(np.uint8)
        
        return thinned_uint8

    # Fungsi untuk skeletonisasi menggunakan OpenCV morphology
    def opencv_skeleton(self, binary_image: np.ndarray) -> np.ndarray:
        # Pastikan binary (0 dan 255)
        _, binary = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
        
        skeleton = np.zeros_like(binary)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        
        while True:
            # Erosi
            eroded = cv2.erode(binary, element)
            
            # Opening
            temp = cv2.dilate(eroded, element)
            
            # Subtract
            temp = cv2.subtract(binary, temp)
            
            # Union
            skeleton = cv2.bitwise_or(skeleton, temp)
            
            binary = eroded.copy()
            
            if cv2.countNonZero(binary) == 0:
                break
        
        return skeleton

    # Fungsi utama untuk membuat skeleton sesuai metode yang dipilih
    def create_skeleton(self, binary_image: np.ndarray) -> np.ndarray:
        if self.method == 'zhang_suen':
            return self.zhang_suen_skeleton(binary_image)
        elif self.method == 'thinning':
            return self.thinning_skeleton(binary_image)
        elif self.method == 'opencv':
            return self.opencv_skeleton(binary_image)
        else:
            # Default ke Zhang-Suen
            return self.zhang_suen_skeleton(binary_image)

    # Fungsi untuk mengekstraksi fitur topologi dari skeleton
    def extract_topology_features(self, skeleton: np.ndarray) -> Dict[str, float]:
        features = {}
        
        # Pastikan binary
        skeleton_bin = (skeleton > 0).astype(np.uint8)
        
        # 1. Branch points (titik percabangan)
        features['branch_points'] = self._count_branch_points(skeleton_bin)
        
        # 2. End points (titik ujung)
        features['end_points'] = self._count_end_points(skeleton_bin)
        
        # 3. Total length (panjang total skeleton)
        features['total_length'] = np.sum(skeleton_bin > 0)
        
        # 4. Branch ratio
        if features['total_length'] > 0:
            features['branch_ratio'] = features['branch_points'] / features['total_length']
        else:
            features['branch_ratio'] = 0
        
        return features

    # Fungsi untuk menghitung jumlah titik percabangan (branch points)
    def _count_branch_points(self, skeleton: np.ndarray) -> int:
        # Kernel 3x3 untuk menghitung neighbors
        kernel = np.array([[1, 1, 1],
                          [1, 0, 1],
                          [1, 1, 1]], dtype=np.uint8)
        
        # Hitung neighbors untuk setiap pixel
        neighbor_count = cv2.filter2D(skeleton, -1, kernel)
        
        # Branch point = pixel dengan 3 atau lebih neighbors
        branch_points = np.sum((skeleton > 0) & (neighbor_count >= 3))
        
        return int(branch_points)

    # Fungsi untuk menghitung jumlah titik ujung (end points)
    def _count_end_points(self, skeleton: np.ndarray) -> int:
        # Kernel 3x3 untuk menghitung neighbors
        kernel = np.array([[1, 1, 1],
                          [1, 0, 1],
                          [1, 1, 1]], dtype=np.uint8)
        
        # Hitung neighbors untuk setiap pixel
        neighbor_count = cv2.filter2D(skeleton, -1, kernel)
        
        # End point = pixel dengan 1 neighbor
        end_points = np.sum((skeleton > 0) & (neighbor_count == 1))
        
        return int(end_points)
