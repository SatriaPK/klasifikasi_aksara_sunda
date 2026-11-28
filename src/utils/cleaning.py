"""
Modul Image Cleaning
Menyediakan fungsi untuk pembersihan gambar dari noise, border lines, dan artifacts
"""

import cv2
import numpy as np
from typing import Dict, Tuple, List


# Fungsi untuk pembersihan gambar
class ImageCleaning:
    
    def __init__(self, config: Dict):
        self.config = config
        self.enable = config.get('enable', True)

    # Fungsi untuk menghapus garis tepi (border lines) dari gambar
    def remove_border_lines(self, binary_image: np.ndarray) -> np.ndarray:
        if not self.config.get('remove_border_lines', True):
            return binary_image
        
        margin = self.config.get('border_margin', 15)
        min_line_ratio = self.config.get('min_line_length_ratio', 0.5)
        
        height, width = binary_image.shape
        result = binary_image.copy()
        
        # Detect lines menggunakan Hough Line Transform
        lines = cv2.HoughLinesP(
            binary_image,
            rho=1,
            theta=np.pi/180,
            threshold=50,
            minLineLength=int(min(width, height) * min_line_ratio),
            maxLineGap=10
        )
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Check if line is near border
                near_top = y1 < margin and y2 < margin
                near_bottom = y1 > height - margin and y2 > height - margin
                near_left = x1 < margin and x2 < margin
                near_right = x1 > width - margin and x2 > width - margin
                
                # Check if line is horizontal or vertical
                is_horizontal = abs(y2 - y1) < 5
                is_vertical = abs(x2 - x1) < 5
                
                # Check line length
                line_length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                is_long_horizontal = is_horizontal and line_length > width * min_line_ratio
                is_long_vertical = is_vertical and line_length > height * min_line_ratio
                
                # Remove border lines
                if (near_top or near_bottom) and is_long_horizontal:
                    cv2.line(result, (x1, y1), (x2, y2), 0, 3)
                elif (near_left or near_right) and is_long_vertical:
                    cv2.line(result, (x1, y1), (x2, y2), 0, 3)
        
        return result

    # Fungsi untuk menghapus garis tipis menggunakan morphological operations
    def remove_thin_lines(self, binary_image: np.ndarray) -> np.ndarray:
        if not self.config.get('remove_thin_lines', True):
            return binary_image
        
        max_thickness = self.config.get('max_line_thickness', 3)
        
        # Create kernel for morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max_thickness, max_thickness))
        
        # Morphological opening: erode then dilate
        opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=1)
        
    # Fungsi untuk menghapus komponen kecil yang dekat dengan tepi gambar
    def remove_edge_components(self, binary_image: np.ndarray) -> np.ndarray:
        if not self.config.get('edge_component_removal', True):
            return binary_image
        
        margin = self.config.get('border_margin', 15)
        min_area = self.config.get('min_component_area', 50)
        
        height, width = binary_image.shape
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        # Create output image
        result = np.zeros_like(binary_image)
        
        # Process each component (skip background label 0)
        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            # Check if component is near edge
            near_edge = (
                x < margin or 
                y < margin or 
                x + w > width - margin or 
                y + h > height - margin
            )
            
            # Keep component if:
            # 1. Not near edge, OR
            # 2. Near edge but area is large enough (likely part of aksara)
            if not near_edge or area >= min_area * 2:
                result[labels == i] = 255
        
        return result

    # Fungsi untuk menghapus komponen dengan aspect ratio yang tidak normal
    def remove_noise_by_aspect_ratio(self, binary_image: np.ndarray) -> np.ndarray:
        if not self.config.get('aspect_ratio_filtering', True):
            return binary_image
        
        max_aspect_ratio = self.config.get('max_aspect_ratio', 10)
        min_area = self.config.get('min_component_area', 50)
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        # Create output image
        result = np.zeros_like(binary_image)
        
        # Process each component (skip background label 0)
        for i in range(1, num_labels):
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            # Calculate aspect ratio (longer side / shorter side)
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            
            # Keep component if:
            # 1. Aspect ratio is reasonable, OR
            # 2. Area is large enough (might be part of aksara even if thin)
            if aspect_ratio <= max_aspect_ratio or area >= min_area * 3:
                result[labels == i] = 255
        
        return result

    # Fungsi untuk pembersihan lanjutan menggunakan connected component analysis
    def clean_advanced(self, binary_image: np.ndarray) -> np.ndarray:
        if not self.config.get('advanced_noise_removal', True):
            return binary_image
        
        min_area = self.config.get('min_component_area', 50)
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        # Create output image
        result = np.zeros_like(binary_image)
        
        # Find largest component area for reference
        if num_labels > 1:
            areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
            max_area = max(areas) if areas else 0
            
            # Process each component (skip background label 0)
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                
                # Keep component if area >= min_area OR significant compared to largest
                if area >= min_area or (max_area > 0 and area >= max_area * 0.05):
                    result[labels == i] = 255
        
        return result

    # Fungsi utama untuk membersihkan gambar biner
    def clean_image(self, binary_image: np.ndarray, 
                    visualize: bool = False) -> Tuple[np.ndarray, Dict]:
        if not self.enable:
            return binary_image, {}
        
        intermediate = {}
        result = binary_image.copy()
        
        # Store original
        if visualize:
            intermediate['0_original'] = result.copy()
        
        # Step 1: Remove border lines
        result = self.remove_border_lines(result)
        if visualize:
            intermediate['1_border_removed'] = result.copy()
        
        # Step 2: Remove thin lines
        result = self.remove_thin_lines(result)
        if visualize:
            intermediate['2_thin_removed'] = result.copy()
        
        # Step 3: Remove edge components
        result = self.remove_edge_components(result)
        if visualize:
            intermediate['3_edge_removed'] = result.copy()
        
        # Step 4: Remove by aspect ratio
        result = self.remove_noise_by_aspect_ratio(result)
        if visualize:
            intermediate['4_aspect_filtered'] = result.copy()
        
        # Step 5: Advanced noise removal
        result = self.clean_advanced(result)
        if visualize:
            intermediate['5_final_cleaned'] = result.copy()
        
        return result, intermediate

