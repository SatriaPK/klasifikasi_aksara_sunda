"""
Predictor Pipeline for Web App
Reuses preprocessing and feature extraction from main project
"""

import sys
import pickle
import yaml
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
import io

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.segmentation import ImageSegmentation, ImageThresholding
from src.utils.contour import ContourProcessor, ImageMasking
from src.utils.skeleton import SkeletonProcessor

# Import feature extractors
from torchvision import models, transforms
from skimage.feature import graycomatrix, graycoprops


# Feature Extractors
class ResNet50FeatureExtractor:
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load pretrained ResNet50
        self.model = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # Extract features from image
    def extract(self, image):
        if image is None or image.size == 0:
            return np.zeros(2048)
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Transform
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(img_tensor)
        
        return features.cpu().numpy().flatten()


# GLCM Feature Extractor
class GLCMFeatureExtractor:
    
    def __init__(self, config):
        self.config = config

    # Extract GLCM features from image
    def extract(self, image):
        if image is None or image.size == 0:
            return np.zeros(72)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate GLCM
        distances = self.config['distances']
        angles = [np.deg2rad(a) for a in self.config['angles']]
        
        glcm = graycomatrix(gray, 
                           distances=distances, 
                           angles=angles,
                           levels=self.config['levels'],
                           symmetric=self.config['symmetric'],
                           normed=self.config['normed'])
        
        # Extract properties
        features = []
        for prop in self.config['properties']:
            prop_values = graycoprops(glcm, prop).flatten()
            features.extend(prop_values)
        
        return np.array(features)



# Contour Geometry Feature Extractor
class ContourGeometryExtractor:
    
    def __init__(self, config):
        self.config = config

    # Extract geometry features from contour
    def extract(self, image):
        if image is None or image.size == 0:
            return np.zeros(10)
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Threshold
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return np.zeros(10)
        
        # Get largest contour
        contour = max(contours, key=cv2.contourArea)
        
        # Extract features
        features = {}
        features['area'] = cv2.contourArea(contour)
        features['perimeter'] = cv2.arcLength(contour, True)
        
        x, y, w, h = cv2.boundingRect(contour)
        features['aspect_ratio'] = float(w) / h if h > 0 else 0
        
        rect_area = w * h
        features['extent'] = features['area'] / rect_area if rect_area > 0 else 0
        
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        features['solidity'] = features['area'] / hull_area if hull_area > 0 else 0
        features['convex_hull_area'] = hull_area
        
        features['equivalent_diameter'] = np.sqrt(4 * features['area'] / np.pi)
        
        # Ellipse fitting
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (_, _), (MA, ma), _ = ellipse
            features['major_axis'] = max(MA, ma)
            features['minor_axis'] = min(MA, ma)
            features['eccentricity'] = np.sqrt(1 - (features['minor_axis'] / features['major_axis'])**2) if features['major_axis'] > 0 else 0
        else:
            features['major_axis'] = 0
            features['minor_axis'] = 0
            features['eccentricity'] = 0
        
        feature_array = [features.get(f, 0) for f in self.config['features']]
        return np.array(feature_array)


# Skeleton Topology Feature Extractor
class SkeletonTopologyExtractor:
    
    def __init__(self, config):
        self.config = config
        self.skeleton_processor = SkeletonProcessor({'method': 'zhang_suen'})
    
    def extract(self, skeleton_image):
        """Extract topology features from skeleton"""
        if skeleton_image is None or skeleton_image.size == 0:
            return np.zeros(4)
        
        # Threshold to binary
        if len(skeleton_image.shape) == 3:
            skeleton_image = cv2.cvtColor(skeleton_image, cv2.COLOR_BGR2GRAY)
        
        _, binary = cv2.threshold(skeleton_image, 127, 255, cv2.THRESH_BINARY)
        
        # Extract topology features
        features_dict = self.skeleton_processor.extract_topology_features(binary)
        
        # Convert to array
        feature_array = [features_dict.get(f, 0) for f in self.config['features']]
        return np.array(feature_array)


# Predictor Pipeline
class PredictorPipeline:
    
    def __init__(self, model_dir, config_path):
        
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load models
        with open(model_dir / 'svm_model.pkl', 'rb') as f:
            self.svm_model = pickle.load(f)
        
        with open(model_dir / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        with open(model_dir / 'model_metadata.pkl', 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Initialize processors
        self.segmentor = ImageSegmentation(self.config['segmentation'])
        self.thresholder = ImageThresholding(self.config['thresholding'])
        self.contour_processor = ContourProcessor(self.config['contour'])
        self.masker = ImageMasking(self.config['masking'])
        self.skeleton_processor = SkeletonProcessor(self.config['skeleton'])
        
        # Initialize feature extractors
        self.resnet_extractor = ResNet50FeatureExtractor(self.config['feature_extraction']['resnet50'])
        self.glcm_extractor = GLCMFeatureExtractor(self.config['feature_extraction']['glcm'])
        self.contour_extractor = ContourGeometryExtractor(self.config['feature_extraction']['contour_geometry'])
        self.skeleton_extractor = SkeletonTopologyExtractor(self.config['feature_extraction']['skeleton_topology'])
        
        print("Predictor pipeline initialized!")

    # Preprocess image (NO AUGMENTATION)
    def preprocess_image(self, image):
        segmented, _ = self.segmentor.segment(image)
        threshold_method = self.segmentor.get_threshold_method()
        thresholded = self.thresholder.threshold(segmented, threshold_method, image)
        contours, mask, _ = self.contour_processor.process_image(thresholded, image)
        
        if mask is None or not np.any(mask > 0):
            return None, None
        
        masked = self.masker.apply_mask_with_padding(image, mask)
        skeleton = self.skeleton_processor.create_skeleton(mask)
        
        return masked, skeleton

    # Extract features from masked and skeleton images
    def extract_features(self, masked_image, skeleton_image):
        resnet_features = self.resnet_extractor.extract(masked_image)
        glcm_features = self.glcm_extractor.extract(masked_image)
        contour_features = self.contour_extractor.extract(masked_image)
        skeleton_features = self.skeleton_extractor.extract(skeleton_image)
        
        combined_features = np.concatenate([
            resnet_features, glcm_features, contour_features, skeleton_features
        ])
        
        return combined_features

    # Full prediction pipeline
    def predict(self, image):
        try:
            masked, skeleton = self.preprocess_image(image)
            
            if masked is None:
                return {'success': False, 'error': 'Preprocessing gagal'}
            
            features = self.extract_features(masked, skeleton)
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            prediction = self.svm_model.predict(features_scaled)[0]
            
            # Get probability scores
            if hasattr(self.svm_model, 'predict_proba'):
                probabilities = self.svm_model.predict_proba(features_scaled)[0]
            else:
                decision = self.svm_model.decision_function(features_scaled)[0]
                probabilities = np.exp(decision) / np.sum(np.exp(decision))
            
            # Get top 3
            top3_indices = np.argsort(probabilities)[-3:][::-1]
            top3_classes = [self.metadata['classes'][i] for i in top3_indices]
            top3_probs = [probabilities[i] for i in top3_indices]
            
            return {
                'success': True,
                'predicted_class': prediction,
                'confidence': float(probabilities[self.metadata['classes'].index(prediction)]),
                'top3': [{'class': cls, 'confidence': float(prob)} for cls, prob in zip(top3_classes, top3_probs)]
            }
            
        except Exception as e:
            return {'success': False, 'error': f'Error: {str(e)}'}
