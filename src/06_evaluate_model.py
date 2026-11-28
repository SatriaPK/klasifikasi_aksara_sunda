"""
06 - Evaluate Model
Evaluasi model dan export hasil ke Excel
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


# Load Model dan Data
def load_model_and_data(model_dir: str, data_dir: str):
    model_path = Path(model_dir)
    data_path = Path(data_dir)
    
    # Load model
    with open(model_path / 'svm_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Load metadata
    with open(model_path / 'model_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    # Load test data
    X_test = np.load(data_path / 'X_test.npy')
    y_test = np.load(data_path / 'y_test.npy', allow_pickle=True)  # Tambahkan allow_pickle=True
    
    print("Model dan data loaded")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Classes: {metadata['n_classes']}")
    
    return model, X_test, y_test, metadata


# Evaluasi model
def evaluate_model(model, X_test, y_test):
    print("\nMelakukan prediksi pada test data...")
    y_pred = model.predict(X_test)
    
    # Hitung metrik
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    
    print("\n" + "="*60)
    print("HASIL EVALUASI")
    print("="*60)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'y_true': y_test,
        'y_pred': y_pred
    }


# Simpan confusion matrix sebagai plot
def save_confusion_matrix_plot(cm, classes, output_path):
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix plot saved: {output_path}")


# Export hasil evaluasi ke Excel
def export_to_excel(results, metadata, output_path):
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Sheet 1: Summary
        summary_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 
                      'Training Time (s)', 'Train Samples', 'Test Samples', 
                      'Number of Features', 'Number of Classes'],
            'Value': [
                f"{results['accuracy']:.4f}",
                f"{results['precision']:.4f}",
                f"{results['recall']:.4f}",
                f"{results['f1_score']:.4f}",
                f"{metadata['training_time']:.2f}",
                metadata['n_samples_train'],
                len(results['y_true']),
                metadata['n_features'],
                metadata['n_classes']
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Sheet 2: Per-class metrics
        report = results['classification_report']
        per_class_data = []
        for class_name, metrics in report.items():
            if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
                per_class_data.append({
                    'Class': class_name,
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1-score'],
                    'Support': metrics['support']
                })
        
        # Tambahkan averages
        for avg_type in ['macro avg', 'weighted avg']:
            if avg_type in report:
                per_class_data.append({
                    'Class': avg_type,
                    'Precision': report[avg_type]['precision'],
                    'Recall': report[avg_type]['recall'],
                    'F1-Score': report[avg_type]['f1-score'],
                    'Support': report[avg_type]['support']
                })
        
        per_class_df = pd.DataFrame(per_class_data)
        per_class_df.to_excel(writer, sheet_name='Per-Class Metrics', index=False)
        
        # Sheet 3: Confusion Matrix
        classes = metadata['classes']
        cm_df = pd.DataFrame(results['confusion_matrix'], 
                            index=[f'True_{c}' for c in classes],
                            columns=[f'Pred_{c}' for c in classes])
        cm_df.to_excel(writer, sheet_name='Confusion Matrix')
        
        # Sheet 4: Model Configuration
        config_data = {
            'Parameter': list(metadata['config'].keys()),
            'Value': [str(v) for v in metadata['config'].values()]
        }
        config_df = pd.DataFrame(config_data)
        config_df.to_excel(writer, sheet_name='Model Config', index=False)
    
    print(f"Hasil evaluasi disimpan di: {output_path}")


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
    print("MODEL EVALUATION - KLASIFIKASI AKSARA SUNDA")
    print("="*60)
    
    # Input paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Coba ambil folder preprocessing terbaru otomatis
    latest_folder = get_latest_preprocessing_folder()
    
    if latest_folder:
        print(f"\nMenggunakan folder preprocessing: {latest_folder.name}")
        preprocessing_output = str(latest_folder)
    else:
        print("\nError: Folder preprocessing tidak ditemukan di output/")
        print("Jalankan 02_preprocessing.py dan 04_feature_fusion.py terlebih dahulu.")
        return
    
    # Extract timestamp dari preprocessing folder untuk cari model matching
    preprocessing_folder_name = Path(preprocessing_output).name
    timestamp = preprocessing_folder_name.replace("preprocessing_", "")
    
    # Cari model dengan timestamp yang sama
    model_dir = project_root / "output" / f"model_{timestamp}"
    
    # Fallback ke models/ lama jika tidak ada
    if not model_dir.exists():
        print(f"\nWarning: {model_dir} tidak ditemukan.")
        print("Mencari di folder models/ lama...")
        model_dir = project_root / "models"
    
    data_dir = Path(preprocessing_output) / "processed_data"
    
    if not model_dir.exists():
        print(f"Error: {model_dir} tidak ditemukan!")
        print("Jalankan 05_train_model.py terlebih dahulu.")
        return
    
    if not data_dir.exists():
        print(f"Error: {data_dir} tidak ditemukan!")
        print("Jalankan 04_feature_fusion.py terlebih dahulu.")
        return
    
    print(f"Model directory: {model_dir}")
    
    # Load model dan data
    print("\nMemuat model dan data...")
    model, X_test, y_test, metadata = load_model_and_data(str(model_dir), data_dir)
    
    # Evaluasi
    results = evaluate_model(model, X_test, y_test)
    
    # Extract timestamp dari preprocessing folder
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    preprocessing_folder_name = Path(preprocessing_output).name
    timestamp = preprocessing_folder_name.replace("preprocessing_", "")
    
    # Save evaluation dengan timestamp yang sama
    eval_output_dir = project_root / "output" / f"evaluation_{timestamp}"
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    
    cm_plot_path = eval_output_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(results['confusion_matrix'], metadata['classes'], cm_plot_path)
    
    # Export ke Excel (tidak perlu timestamp di filename lagi)
    excel_path = eval_output_dir / "evaluation_results.xlsx"
    export_to_excel(results, metadata, excel_path)
    
    print("\n" + "="*60)
    print("EVALUATION SELESAI!")
    print("="*60)
    print(f"Output directory: output/evaluation_{timestamp}/")
    print(f"  Matching dengan preprocessing: {preprocessing_folder_name}")


if __name__ == "__main__":
    main()

