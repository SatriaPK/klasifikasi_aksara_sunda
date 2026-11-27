# Changelog & Version History

## Version 1.0.0 (2026-11-27)

### ✨ Initial Release

#### Features Implemented
- **Data Splitting**: Automatic train/test split with configurable ratio
- **Augmentation System**: 
  - 8 augmentation techniques (rotation, shift, zoom in/out, shear, dilation, erosion, contrast)
  - Combinatorial system for generating all possible combinations
  - Easy toggle and parameter tuning via YAML config
- **Preprocessing Pipeline**:
  - Grayscale and HSV segmentation
  - Otsu and Color thresholding
  - Contour detection and masking
  - Skeletonization (Zhang-Suen, Thinning, OpenCV methods)
- **Feature Extraction**:
  - ResNet50 (2048 features)
  - GLCM texture features (6 properties)
  - Contour geometry (10 features)
  - Skeleton topology (4 features)
- **Model Training**: SVM classifier with configurable parameters
- **Evaluation**: Comprehensive metrics export to Excel

#### Project Structure
```
klasifikasi_aksara_sunda/
├── config/config.yaml
├── src/
│   ├── 01_data_splitting.py
│   ├── 02_preprocessing.py
│   ├── 03_feature_extraction.py
│   ├── 04_feature_fusion.py
│   ├── 05_train_model.py
│   ├── 06_evaluate_model.py
│   └── utils/
│       ├── augmentation.py
│       ├── segmentation.py
│       ├── contour.py
│       └── skeleton.py
├── data/
├── output/
├── models/
├── requirements.txt
├── README.md
└── QUICK_START.md
```

#### Dependencies
- Python >= 3.8
- PyTorch >= 2.0.0
- OpenCV >= 4.8.0
- scikit-learn >= 1.3.0
- scikit-image >= 0.21.0
- pandas >= 2.0.0
- And more (see requirements.txt)

#### Known Limitations
- Large augmentation combinations can produce many files
- GPU memory intensive for ResNet50 on large datasets
- Test data should not be augmented (by design)

#### Notes
- All configurations are saved in JSON for reproducibility
- Each preprocessing run is timestamped
- Excel output includes confusion matrix and per-class metrics

---

## Future Enhancements (Planned)

### Version 1.1.0 (Planned)
- [ ] Add data augmentation preview tool
- [ ] Implement batch processing for large datasets
- [ ] Add cross-validation support
- [ ] GUI for configuration management

### Version 1.2.0 (Planned)
- [ ] Support for other classifiers (Random Forest, XGBoost)
- [ ] Hyperparameter optimization (GridSearch, RandomSearch)
- [ ] Real-time prediction script
- [ ] Model comparison tool

### Version 2.0.0 (Planned)
- [ ] End-to-end deep learning option
- [ ] Data visualization dashboard
- [ ] Automated report generation
- [ ] Docker containerization

---

## Bug Reports & Feature Requests

Silakan catat bug atau request fitur baru di Issues section.

**Format Bug Report:**
```
**Environment:**
- OS: Windows/Linux/Mac
- Python version:
- Error message:

**Steps to Reproduce:**
1. ...
2. ...

**Expected Behavior:**
...

**Actual Behavior:**
...
```

**Format Feature Request:**
```
**Feature Description:**
...

**Use Case:**
...

**Priority:**
Low/Medium/High
```
