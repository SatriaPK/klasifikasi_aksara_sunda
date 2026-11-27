"""
Modul Augmentasi Data
Menyediakan berbagai teknik augmentasi gambar dengan sistem kombinatorial
"""

import cv2
import numpy as np
from itertools import combinations
from typing import List, Tuple, Dict
import os

# Kelas untuk augmentasi data
class DataAugmentation:

    # Initialisasi dengan konfigurasi augmentasi
    def __init__(self, config: Dict):
        self.config = config
        self.enabled_augmentations = self._get_enabled_augmentations()

    # Fungsi untuk mendapatkan daftar augmentasi yang diaktifkan
    def _get_enabled_augmentations(self) -> List[str]:
        enabled = []
        if self.config.get('enable_rotation', False):
            enabled.append('rotation')
        if self.config.get('enable_shift', False):
            enabled.append('shift')
        if self.config.get('enable_zoom_in', False):
            enabled.append('zoom_in')
        if self.config.get('enable_zoom_out', False):
            enabled.append('zoom_out')
        if self.config.get('enable_shear', False):
            enabled.append('shear')
        if self.config.get('enable_dilation', False):
            enabled.append('dilation')
        if self.config.get('enable_erosion', False):
            enabled.append('erosion')
        if self.config.get('enable_contrast', False):
            enabled.append('contrast')
        return enabled

    # Fungsi untuk melakukan rotasi gambar
    def rotate(self, image: np.ndarray, angle: float) -> np.ndarray:
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # Matriks rotasi
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Hitung ukuran baru untuk menghindari cropping
        cos = np.abs(matrix[0, 0])
        sin = np.abs(matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))
        
        # Sesuaikan matriks translasi
        matrix[0, 2] += (new_width / 2) - center[0]
        matrix[1, 2] += (new_height / 2) - center[1]
        
        # Rotasi dengan background putih
        rotated = cv2.warpAffine(image, matrix, (new_width, new_height),
                                  borderValue=(255, 255, 255))
        return rotated

    # Fungsi untuk melakukan pergeseran gambar
    def shift(self, image: np.ndarray, x_shift: float, y_shift: float) -> np.ndarray:
        height, width = image.shape[:2]
        
        # Konversi proporsi ke pixel
        tx = int(width * x_shift)
        ty = int(height * y_shift)
        
        # Matriks translasi
        matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        
        # Shift dengan background putih
        shifted = cv2.warpAffine(image, matrix, (width, height),
                                  borderValue=(255, 255, 255))
        return shifted

    # Fungsi untuk melakukan zoom in/out pada gambar
    def zoom(self, image: np.ndarray, scale: float) -> np.ndarray:
        height, width = image.shape[:2]
        new_height, new_width = int(height * scale), int(width * scale)
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        if scale > 1:  # Zoom in - crop ke ukuran asli
            start_y = (new_height - height) // 2
            start_x = (new_width - width) // 2
            cropped = resized[start_y:start_y+height, start_x:start_x+width]
            return cropped
        else:  # Zoom out - tambah padding
            canvas = np.full((height, width, 3), 255, dtype=np.uint8)
            start_y = (height - new_height) // 2
            start_x = (width - new_width) // 2
            canvas[start_y:start_y+new_height, start_x:start_x+new_width] = resized
            return canvas

    # Fungsi untuk melakukan shear pada gambar
    def shear(self, image: np.ndarray, shear_factor: float) -> np.ndarray:
        height, width = image.shape[:2]
        matrix = np.float32([[1, shear_factor, 0], [0, 1, 0]])
        new_width = int(width + abs(shear_factor * height))
        sheared = cv2.warpAffine(image, matrix, (new_width, height), borderValue=(255, 255, 255))
        return sheared

    # Fungsi untuk melakukan dilasi pada gambar
    def dilate(self, image: np.ndarray, kernel_size: int, iterations: int = 1) -> np.ndarray:
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.dilate(image, kernel, iterations=iterations)

    # Fungsi untuk melakukan erosi pada gambar
    def erode(self, image: np.ndarray, kernel_size: int, iterations: int = 1) -> np.ndarray:
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.erode(image, kernel, iterations=iterations)

    # Fungsi untuk menyesuaikan kontras gambar
    def adjust_contrast(self, image: np.ndarray, alpha: float) -> np.ndarray:
        return cv2.convertScaleAbs(image, alpha=alpha, beta=0)

    # Fungsi untuk menghasilkan semua kombinasi augmentasi yang mungkin
    def generate_combinations(self) -> List[List[str]]:
        all_combinations = [[]]  # Original tanpa augmentasi
        for r in range(1, len(self.enabled_augmentations) + 1):
            for combo in combinations(self.enabled_augmentations, r):
                all_combinations.append(list(combo))
        return all_combinations

    # Fungsi untuk menerapkan pipeline augmentasi pada gambar
    def apply_augmentation_pipeline(self, image: np.ndarray, augmentation_list: List[str]) -> List[Tuple[np.ndarray, str]]:
        results = []
        if not augmentation_list:
            results.append((image.copy(), "original"))
            return results
        
        if 'rotation' in augmentation_list:
            for angle in self.config['rotation']['angles']:
                results.append((self.rotate(image, angle), f"rotation_{angle}"))
        
        if 'shift' in augmentation_list:
            x_range = self.config['shift']['x_range']
            y_range = self.config['shift']['y_range']
            num_vars = self.config['shift']['num_variations']
            x_values = np.linspace(x_range[0], x_range[1], num_vars)
            y_values = np.linspace(y_range[0], y_range[1], num_vars)
            for x_shift in x_values:
                for y_shift in y_values:
                    if abs(x_shift) > 0.01 or abs(y_shift) > 0.01:
                        results.append((self.shift(image, x_shift, y_shift), f"shift_x{x_shift:.2f}_y{y_shift:.2f}"))
        
        if 'zoom_in' in augmentation_list:
            for scale in self.config['zoom_in']['scale_factors']:
                results.append((self.zoom(image, scale), f"zoom_in_{scale}"))
        
        if 'zoom_out' in augmentation_list:
            for scale in self.config['zoom_out']['scale_factors']:
                results.append((self.zoom(image, scale), f"zoom_out_{scale}"))
        
        if 'shear' in augmentation_list:
            for factor in self.config['shear']['factors']:
                results.append((self.shear(image, factor), f"shear_{factor}"))
        
        if 'dilation' in augmentation_list:
            kernel_sizes = self.config['dilation']['kernel_sizes']
            iterations = self.config['dilation']['iterations']
            for ks in kernel_sizes:
                results.append((self.dilate(image, ks, iterations), f"dilation_k{ks}_i{iterations}"))
        
        if 'erosion' in augmentation_list:
            kernel_sizes = self.config['erosion']['kernel_sizes']
            iterations = self.config['erosion']['iterations']
            for ks in kernel_sizes:
                results.append((self.erode(image, ks, iterations), f"erosion_k{ks}_i{iterations}"))
        
        if 'contrast' in augmentation_list:
            alpha_range = self.config['contrast']['alpha_range']
            num_vars = self.config['contrast']['num_variations']
            alphas = np.linspace(alpha_range[0], alpha_range[1], num_vars)
            for alpha in alphas:
                if abs(alpha - 1.0) > 0.05:
                    results.append((self.adjust_contrast(image, alpha), f"contrast_{alpha:.2f}"))
        
        return results

    # Fungsi untuk augmentasi dataset dengan semua kombinasi yang diaktifkan
    def augment_dataset(self, image: np.ndarray) -> List[Tuple[np.ndarray, str]]:
        all_results = []
        combinations_list = self.generate_combinations()
        
        for combo in combinations_list:
            if not combo:
                all_results.append((image.copy(), "original"))
            else:
                combo_name = "+".join(combo)
                augmented_images = self.apply_augmentation_pipeline(image, combo)
                for aug_img, desc in augmented_images:
                    full_desc = f"{combo_name}_{desc}" if desc != "original" else combo_name
                    all_results.append((aug_img, full_desc))
        
        return all_results

