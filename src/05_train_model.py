"""
05 - Train Model
Training model SVM menggunakan fitur yang sudah diproses
Support Grid Search dengan CPU (scikit-learn) atau CUDA (cuML)
"""

import numpy as np
import yaml
import pickle
from pathlib import Path
from sklearn.metrics import accuracy_score
import time
import torch

# Base scikit-learn imports
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# Try importing GPU libraries
GPU_LIBRARIES = {}
CUDA_AVAILABLE = torch.cuda.is_available()

try:
    import cuml
    from cuml.svm import SVC as cuSVC
    from cuml.model_selection import GridSearchCV as cuGridSearchCV
    import cupy as cp
    GPU_LIBRARIES['cuml'] = True
    CUML_VERSION = cuml.__version__
    print(f"✓ cuML available: version {CUML_VERSION}")
except ImportError as e:
    GPU_LIBRARIES['cuml'] = False
    CUML_VERSION = None
    print(f"✗ cuML not available: {e}")

try:
    from thundersvm import SVC as ThunderSVC
    GPU_LIBRARIES['thundersvm'] = True
    print("✓ ThunderSVM available")
except ImportError:
    GPU_LIBRARIES['thundersvm'] = False
    print("✗ ThunderSVM not available")


# Fungsi untuk menentukan device yang akan digunakan
def determine_device(config):
    device_config = config['model'].get('device', 'auto').lower()
    
    print("\n" + "="*60)
    print("DEVICE SELECTION")
    print("="*60)
    print(f"Config setting: {device_config}")
    print(f"CUDA available (torch): {CUDA_AVAILABLE}")
    print(f"cuML available: {GPU_LIBRARIES['cuml']}")
    
    use_cuda = False
    device_name = "cpu"
    
    if device_config == "cuda":
        # Force CUDA
        if not CUDA_AVAILABLE:
            print("\n⚠ WARNING: CUDA requested but not available!")
            print("Falling back to CPU (scikit-learn)")
        elif not GPU_LIBRARIES['cuml']:
            print("\n⚠ WARNING: CUDA available but cuML not installed!")
            print("Falling back to CPU (scikit-learn)")
        else:
            use_cuda = True
            device_name = "cuda"
            print(f"\n✓ Using CUDA with cuML {CUML_VERSION}")
            
    elif device_config == "cpu":
        # Force CPU
        print("\n✓ Using CPU (scikit-learn)")
        use_cuda = False
        device_name = "cpu"
        
    else:  # auto
        # Auto-detect
        if CUDA_AVAILABLE and GPU_LIBRARIES['cuml']:
            use_cuda = True
            device_name = "cuda"
            print(f"\n✓ Auto-detected: Using CUDA with cuML {CUML_VERSION}")
        else:
            use_cuda = False
            device_name = "cpu"
            if not CUDA_AVAILABLE:
                print("\n✓ Auto-detected: Using CPU (CUDA not available)")
            else:
                print("\n✓ Auto-detected: Using CPU (cuML not installed)")
    
    print("="*60)
    
    # Return device info and appropriate classes
    if use_cuda:
        return device_name, use_cuda, cuSVC, cuGridSearchCV
    else:
        return device_name, use_cuda, SVC, GridSearchCV


# Fungsi untuk load konfigurasi dari file YAML
def load_config(config_path: str = None):
    if config_path is None:
        # Gunakan absolute path berdasarkan lokasi script
        script_dir = Path(__file__).parent
        config_path = script_dir.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# Fungsi untuk load data yang sudah diproses
def load_processed_data(data_dir: str):
    data_path = Path(data_dir)
    
    X_train = np.load(data_path / 'X_train.npy')
    y_train = np.load(data_path / 'y_train.npy', allow_pickle=True)
    X_test = np.load(data_path / 'X_test.npy')
    y_test = np.load(data_path / 'y_test.npy', allow_pickle=True)
    
    with open(data_path / 'scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print(f"Data loaded")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  Jumlah kelas: {len(np.unique(y_train))}")
    
    return X_train, y_train, X_test, y_test, scaler


# Train SVM model dengan support CPU/CUDA
def train_svm(X_train, y_train, config):
    svm_config = config['model']['svm']
    grid_search_config = config['model'].get('grid_search', {})
    
    # Determine device
    device_name, use_cuda, SVCClass, GridSearchCVClass = determine_device(config)
    
    # Convert data to appropriate format
    if use_cuda:
        print("\nConverting data to CuPy arrays for GPU processing...")
        try:
            X_train_processed = cp.asarray(X_train, dtype=cp.float32)
            y_train_processed = cp.asarray(y_train)
            print(f"✓ Data converted to GPU: {X_train_processed.shape}")
        except Exception as e:
            print(f"✗ Error converting to GPU: {e}")
            print("Falling back to CPU...")
            use_cuda = False
            device_name = "cpu"
            SVCClass, GridSearchCVClass = SVC, GridSearchCV
            X_train_processed = X_train
            y_train_processed = y_train
    else:
        X_train_processed = X_train
        y_train_processed = y_train
    
    # Cek apakah grid search enabled
    if grid_search_config.get('enable', False):
        print("\n" + "="*60)
        print(f"GRID SEARCH MODE - {device_name.upper()}")
        print("="*60)
        
        param_grid = grid_search_config['param_grid']
        cv_folds = grid_search_config.get('cv_folds', 3)
        scoring = grid_search_config.get('scoring', 'accuracy')
        n_jobs = grid_search_config.get('n_jobs', -1) if not use_cuda else 1
        verbose = grid_search_config.get('verbose', 2)
        
        # cuML doesn't support n_jobs parameter
        if use_cuda:
            print(f"\n⚠ Note: n_jobs is ignored when using CUDA (GPU handles parallelism)")
        
        print(f"\nParameter Grid:")
        for param, values in param_grid.items():
            print(f"  {param}: {values}")
        print(f"\nCross-Validation: {cv_folds} folds")
        print(f"Scoring Metric: {scoring}")
        if not use_cuda:
            print(f"Parallel Jobs: {n_jobs} ({'all cores' if n_jobs == -1 else f'{n_jobs} core(s)'})")
        
        # Hitung total kombinasi
        total_combinations = 1
        for values in param_grid.values():
            total_combinations *= len(values)
        total_fits = total_combinations * cv_folds
        
        print(f"\nTotal Combinations: {total_combinations}")
        print(f"Total Model Fits: {total_fits}")
        print("Ini akan memakan waktu lebih lama...")
        print("\nMemulai Grid Search...\n")
        
        # Base estimator dengan fixed parameters
        base_svm_params = {
            'kernel': svm_config.get('kernel', 'rbf'),
            'max_iter': svm_config.get('max_iter', -1),
            'random_state': svm_config.get('random_state', 42),
            'probability': True
        }
        
        # class_weight only for sklearn
        if not use_cuda:
            base_svm_params['class_weight'] = svm_config.get('class_weight', 'balanced')
        else:
            if svm_config.get('class_weight') == 'balanced':
                print("⚠ Note: cuML SVC doesn't support class_weight='balanced', using default")
        
        base_svm = SVCClass(**base_svm_params)
        
        # Grid Search
        grid_search_params = {
            'estimator': base_svm,
            'param_grid': param_grid,
            'cv': cv_folds,
            'scoring': scoring,
            'verbose': verbose,
            'return_train_score': True
        }
        
        # n_jobs only for sklearn
        if not use_cuda:
            grid_search_params['n_jobs'] = n_jobs
        
        grid_search = GridSearchCVClass(**grid_search_params)
        
        start_time = time.time()
        grid_search.fit(X_train_processed, y_train_processed)
        training_time = time.time() - start_time
        
        # Best model
        clf = grid_search.best_estimator_
        
        print("\n" + "="*60)
        print("GRID SEARCH SELESAI!")
        print("="*60)
        print(f"Device Used: {device_name.upper()}")
        print(f"\nBest Parameters:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"\nBest CV Score: {grid_search.best_score_:.4f} ({grid_search.best_score_*100:.2f}%)")
        print(f"Training Time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        
        # Simpan grid search results untuk analisis
        grid_results = {
            'best_params': grid_search.best_params_,
            'best_score': float(grid_search.best_score_),
            'cv_results': grid_search.cv_results_,
            'device': device_name
        }
        
        return clf, training_time, grid_results
        
    else:
        # Original single-parameter training
        print("\n" + "="*60)
        print(f"SINGLE PARAMETER MODE - {device_name.upper()}")
        print("="*60)
        print("\nMemulai training SVM...")
        print(f"  Kernel: {svm_config['kernel']}")
        print(f"  C: {svm_config['C']}")
        print(f"  Gamma: {svm_config['gamma']}")
        if not use_cuda:
            print(f"  Class Weight: {svm_config.get('class_weight', 'balanced')}")
        
        svm_params = {
            'kernel': svm_config['kernel'],
            'C': svm_config['C'],
            'gamma': svm_config['gamma'],
            'max_iter': svm_config.get('max_iter', -1),
            'random_state': svm_config.get('random_state', 42),
            'probability': True,
            'verbose': True
        }
        
        # class_weight only for sklearn
        if not use_cuda:
            svm_params['class_weight'] = svm_config.get('class_weight', 'balanced')
        else:
            if svm_config.get('class_weight') == 'balanced':
                print("⚠ Note: cuML SVC doesn't support class_weight='balanced', using default")
        
        clf = SVCClass(**svm_params)
        
        start_time = time.time()
        clf.fit(X_train_processed, y_train_processed)
        training_time = time.time() - start_time
        
        print(f"\nTraining selesai dalam {training_time:.2f} detik")
        print(f"Device Used: {device_name.upper()}")
        print("  Skipping training accuracy check (akan dievaluasi di test set)")
        
        return clf, training_time, None


# Simpan model, scaler, dan metadata
def save_model(model, scaler, output_dir, metadata):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Simpan model
    model_path = output_path / 'svm_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Simpan scaler (untuk prediksi baru nanti)
    scaler_path = output_path / 'scaler.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    # Simpan metadata
    metadata_path = output_path / 'model_metadata.pkl'
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\nModel tersimpan di: {output_path}")
    print(f"  - svm_model.pkl")
    print(f"  - scaler.pkl")
    print(f"  - model_metadata.pkl")
    
    return model_path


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
    print("MODEL TRAINING - KLASIFIKASI AKSARA SUNDA")
    print("="*60)
    
    # Load konfigurasi
    config = load_config()
    
    # Coba ambil folder preprocessing terbaru otomatis
    latest_folder = get_latest_preprocessing_folder()
    
    if latest_folder:
        print(f"\nMenggunakan folder preprocessing: {latest_folder.name}")
        preprocessing_output = str(latest_folder)
    else:
        print("\nError: Folder preprocessing tidak ditemukan di output/")
        print("Jalankan 02_preprocessing.py dan 04_feature_fusion.py terlebih dahulu.")
        return
    
    data_dir = Path(preprocessing_output) / "processed_data"
    
    if not data_dir.exists():
        print(f"Error: {data_dir} tidak ditemukan!")
        print("Jalankan 04_feature_fusion.py terlebih dahulu.")
        return
    
    # Load data
    print("\nMemuat data...")
    X_train, y_train, X_test, y_test, scaler = load_processed_data(data_dir)
    
    # Training
    training_result = train_svm(X_train, y_train, config)
    
    # Handle hasil training (bisa 2 atau 3 return values tergantung mode)
    if len(training_result) == 3:
        model, training_time, grid_results = training_result
    else:
        model, training_time = training_result
        grid_results = None
    
    # Metadata
    metadata = {
        'training_time': training_time,
        'n_samples_train': len(X_train),
        'n_features': X_train.shape[1],
        'n_classes': len(np.unique(y_train)),
        'classes': sorted(np.unique(y_train).tolist()),
        'config': config['model']['svm']
    }
    
    # Tambahkan grid search results ke metadata jika ada
    if grid_results is not None:
        metadata['grid_search'] = {
            'enabled': True,
            'best_params': grid_results['best_params'],
            'best_cv_score': float(grid_results['best_score']),
            'device': grid_results.get('device', 'unknown')
        }
    else:
        metadata['grid_search'] = {
            'enabled': False
        }
    
    # Add device info to metadata
    metadata['device'] = config['model'].get('device', 'auto')
    metadata['cuda_available'] = CUDA_AVAILABLE
    metadata['cuml_available'] = GPU_LIBRARIES['cuml']
    if GPU_LIBRARIES['cuml']:
        metadata['cuml_version'] = CUML_VERSION
    
    # Extract timestamp dari preprocessing folder
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    preprocessing_folder_name = Path(preprocessing_output).name
    timestamp = preprocessing_folder_name.replace("preprocessing_", "")
    
    # Simpan model dengan timestamp yang sama
    model_output_dir = project_root / "output" / f"model_{timestamp}"
    model_path = save_model(model, scaler, str(model_output_dir), metadata)
    
    print(f"\n✓ Model disimpan di: output/model_{timestamp}/")
    print(f"  Matching dengan preprocessing: {preprocessing_folder_name}")
    
    print("\n" + "="*60)
    print("TRAINING SELESAI!")
    print("="*60)
    print(f"Model: {model_path}")


if __name__ == "__main__":
    main()
