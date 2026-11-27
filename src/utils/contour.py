"""
Modul Kontur dan Masking - Part 1
Menyediakan fungsi untuk deteksi kontur
"""

import cv2
import numpy as np
from typing import Dict, Tuple, List

# Pemrosesan kontur
class ContourProcessor:

    # Inisialisasi dengan konfigurasi
    def __init__(self, config: Dict):
        self.config = config

    # Fungsi untuk menemukan kontur dalam gambar binary
    def find_contours(self, binary_image: np.ndarray) -> Tuple[List, np.ndarray]:
        # Tentukan mode kontur
        mode_str = self.config.get('mode', 'external').upper()
        if mode_str == 'EXTERNAL':
            mode = cv2.RETR_EXTERNAL
        elif mode_str == 'TREE':
            mode = cv2.RETR_TREE
        else:
            mode = cv2.RETR_EXTERNAL
        
        # Tentukan metode approximation
        method_str = self.config.get('method', 'simple').upper()
        if method_str == 'SIMPLE':
            method = cv2.CHAIN_APPROX_SIMPLE
        elif method_str == 'NONE':
            method = cv2.CHAIN_APPROX_NONE
        else:
            method = cv2.CHAIN_APPROX_SIMPLE
        
        # Cari kontur
        contours, hierarchy = cv2.findContours(binary_image, mode, method)
        
        return contours, hierarchy

    # Fungsi untuk memfilter kontur berdasarkan area minimum
    def filter_contours(self, contours: List) -> List:
        min_area = self.config.get('min_area', 100)
        filtered = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
        return filtered

    # Fungsi untuk mendapatkan kontur terbesar
    def get_largest_contour(self, contours: List):
        if not contours:
            return None
        
        largest = max(contours, key=cv2.contourArea)
        return largest

    # Fungsi untuk membuat mask dari kontur
    def create_contour_mask(self, image_shape: Tuple, contour) -> np.ndarray:
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        

    # Fungsi untuk memvisualisasikan kontur pada gambar
    def visualize_contours(self, image: np.ndarray, contours: List) -> np.ndarray:
        vis_image = image.copy()
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(vis_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
        return vis_image

    # Proses lengkap: cari kontur, filter, dan buat mask
    def process_image(self, binary_image: np.ndarray, 
                      original_image: np.ndarray = None) -> Tuple[List, np.ndarray, np.ndarray]:
        contours, hierarchy = self.find_contours(binary_image)
        filtered_contours = self.filter_contours(contours)
        largest_contour = self.get_largest_contour(filtered_contours)
        mask = self.create_contour_mask(binary_image.shape, largest_contour)
        
        if original_image is not None:
            visualization = self.visualize_contours(original_image, filtered_contours)
        else:
            visualization = self.visualize_contours(binary_image, filtered_contours)
        
        return filtered_contours, mask, visualization


# Kelas untuk masking gambar menggunakan kontur
class ImageMasking:
    
    def __init__(self, config: Dict):
        self.config = config

    # Fungsi untuk menerapkan mask pada gambar
    def apply_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
        result = np.full_like(image, 255)
        result[mask > 0] = image[mask > 0]
        return result

    # Fungsi untuk menerapkan mask dengan padding
    def apply_mask_with_padding(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        padding = self.config.get('padding', 10)
        coords = cv2.findNonZero(mask)
        if coords is None:
            return np.full_like(image, 255)
        
        x, y, w, h = cv2.boundingRect(coords)
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        cropped = image[y:y+h, x:x+w]
        cropped_mask = mask[y:y+h, x:x+w]
        
        result = np.full_like(cropped, 255)
        result[cropped_mask > 0] = cropped[cropped_mask > 0]
        return result

        if contour is not None:
            cv2.drawContours(mask, [contour], -1, 255, -1)
        
        return mask
