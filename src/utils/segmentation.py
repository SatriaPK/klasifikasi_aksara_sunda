"""
Modul Segmentasi
Menyediakan metode segmentasi Grayscale dan HSV
"""

import cv2
import numpy as np
from typing import Dict, Tuple


# Kelas untuk segmentasi gambar
class ImageSegmentation:

    # Inisialisasi dengan konfigurasi
    def __init__(self, config: Dict):
        self.config = config
        self.method = config.get('method', 'grayscale').lower()

    # Fungsi untuk segmentasi menggunakan metode Grayscale
    def segment_grayscale(self, image: np.ndarray) -> np.ndarray:
        # Konversi ke grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur untuk mengurangi noise
        blur_kernel = self.config['grayscale']['blur_kernel']
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
        
        return blurred

    # Fungsi untuk segmentasi menggunakan metode HSV
    def segment_hsv(self, image: np.ndarray) -> np.ndarray:
        # Konversi ke HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Ambil bound dari config
        lower_bound = np.array(self.config['hsv']['lower_bound'])
        upper_bound = np.array(self.config['hsv']['upper_bound'])
        
        # Buat mask
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        
        # Inversi mask (asumsi: teks hitam di background putih)
        mask = cv2.bitwise_not(mask)
        
        return mask

    # Fungsi untuk segmentasi gambar sesuai metode yang dipilih
    def segment(self, image: np.ndarray) -> Tuple[np.ndarray, str]:
        if self.method == 'grayscale':
            return self.segment_grayscale(image), 'grayscale'
        elif self.method == 'hsv':
            return self.segment_hsv(image), 'hsv'
        else:
            raise ValueError(f"Unknown segmentation method: {self.method}")

    # Fungsi untuk mendapatkan metode thresholding yang sesuai dengan segmentasi
    def get_threshold_method(self) -> str:
        if self.method == 'grayscale':
            return 'otsu'
        elif self.method == 'hsv':
            return 'color'
        else:
            return 'otsu'


# Kelas untuk thresholding gambar
class ImageThresholding:
    
    def __init__(self, config: Dict):
        self.config = config

    # Fungsi untuk thresholding menggunakan metode Otsu
    def threshold_otsu(self, image: np.ndarray) -> np.ndarray:
        # Blur jika diperlukan
        blur_kernel = self.config['otsu']['blur_kernel']
        if blur_kernel > 1:
            blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
        else:
            blurred = image
        
        # Otsu thresholding
        _, binary = cv2.threshold(blurred, 0, 255, 
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        return binary

    # Fungsi untuk thresholding menggunakan metode Color (HSV)
    def threshold_color(self, image: np.ndarray, original_bgr: np.ndarray) -> np.ndarray:
        # Konversi ke HSV
        hsv = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV)
        
        # Ambil bound dari config
        lower_bound = np.array(self.config['color']['lower_bound'])
        upper_bound = np.array(self.config['color']['upper_bound'])
        
        # Buat mask
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        
        # Inversi mask
        binary = cv2.bitwise_not(mask)
        
        return binary

    # Fungsi untuk thresholding gambar sesuai metode yang dipilih
    def threshold(self, image: np.ndarray, method: str, 
                  original_bgr: np.ndarray = None) -> np.ndarray:
        if method == 'otsu':
            return self.threshold_otsu(image)
        elif method == 'color':
            if original_bgr is None:
                raise ValueError("original_bgr is required for color thresholding")
            return self.threshold_color(image, original_bgr)
        else:
            raise ValueError(f"Unknown thresholding method: {method}")
