"""
RUN ALL - Master Script untuk Menjalankan Full Pipeline
Menjalankan semua proses dari data splitting hingga evaluasi secara otomatis
"""

import sys
import subprocess
from pathlib import Path
import time
from datetime import datetime


# Fungsi untuk mencetak header yang menarik
def print_header(title):
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


# Fungsi untuk menjalankan script Python dan menampilkan output
def run_script(script_name, description):
    print_header(f"STEP: {description}")
    print(f"Running: {script_name}")
    print(f"Started at: {datetime.now().strftime('%H:%M:%S')}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            cwd=Path(__file__).parent,
            check=True,
            capture_output=False,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        print(f"\n{description} SELESAI!")
        print(f"  Waktu: {elapsed_time:.2f} detik ({elapsed_time/60:.2f} menit)")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        print(f"\n✗ ERROR di {description}!")
        print(f"  Waktu: {elapsed_time:.2f} detik")
        return False
    except KeyboardInterrupt:
        print(f"\n\nDibatalkan oleh user")
        return False


def main():
    print("\n" + "="*70)
    print("   KLASIFIKASI AKSARA SUNDA - FULL PIPELINE AUTOMATION")
    print("   ResNet50 + GLCM + Contour Geometry + Skeleton + SVM")
    print("="*70)
    
    print("\nPipeline akan menjalankan 6 step:")
    print("  1. Data Splitting")
    print("  2. Preprocessing") 
    print("  3. Feature Extraction")
    print("  4. Feature Fusion")
    print("  5. Model Training")
    print("  6. Model Evaluation")
    
    print("\nPastikan dataset ada di data/raw/ dan config sudah disesuaikan")
    
    confirm = input("\nLanjutkan? (Y/n): ").strip().lower()
    if confirm and confirm != 'y':
        print("Pipeline dibatalkan.")
        return
    
    total_start = time.time()
    
    pipeline_steps = [
        ("01_data_splitting.py", "Data Splitting"),
        ("02_preprocessing.py", "Preprocessing"),
        ("03_feature_extraction.py", "Feature Extraction"),
        ("04_feature_fusion.py", "Feature Fusion"),
        ("05_train_model.py", "Model Training"),
        ("06_evaluate_model.py", "Model Evaluation")
    ]
    
    results = []
    
    for i, (script, desc) in enumerate(pipeline_steps, 1):
        print(f"\n{'='*70}")
        print(f"PROGRESS: Step {i}/{len(pipeline_steps)}")
        print(f"{'='*70}")
        
        success = run_script(script, desc)
        results.append((desc, success))
        
        if not success:
            print(f"\nPIPELINE STOPPED di: {desc}")
            break
        
        if i < len(pipeline_steps):
            time.sleep(1)
    else:
        total = time.time() - total_start
        print("\n" + "="*70)
        print("PIPELINE SELESAI!")
        print("="*70)
        print(f"\nTotal: {total:.2f} detik ({total/60:.2f} menit)")
        print(f"\nOutput: output/evaluation/")
        print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDibatalkan")
        sys.exit(1)

