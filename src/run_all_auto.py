"""
RUN ALL (Silent Mode) - Master Script dengan Auto-Confirm
Menjalankan semua proses otomatis tanpa perlu konfirmasi manual di setiap step
"""

import sys
import subprocess
from pathlib import Path
import time
from datetime import datetime
import os

# Fungsi untuk mencetak header yang menarik
def print_header(title):
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


# Fungsi untuk menjalankan script dengan auto-confirm
def run_script_auto(script_name, description):
    print_header(f"STEP: {description}")
    print(f"Running: {script_name}")
    print(f"Started at: {datetime.now().strftime('%H:%M:%S')}\n")
    
    start_time = time.time()
    
    try:
        # Jalankan script dengan auto-input (Enter untuk semua prompt)
        # Menggunakan echo "" | untuk Windows atau yes "" untuk Unix
        if sys.platform == "win32":
            # Windows: echo. akan mengirim Enter
            cmd = f'echo. | python "{script_name}"'
        else:
            # Unix/Linux: yes "" akan mengirim Enter terus menerus
            cmd = f'yes "" | python "{script_name}"'
        
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=Path(__file__).parent,
            check=True,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        
        print(f"\n{description} SELESAI!")
        print(f"  Waktu: {elapsed_time:.2f} detik ({elapsed_time/60:.2f} menit)")
        
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        
        print(f"\nERROR di {description}!")
        print(f"  Waktu sebelum error: {elapsed_time:.2f} detik")
        print(f"  Error code: {e.returncode}")
        
        return False
    except KeyboardInterrupt:
        print(f"\n\nProses dibatalkan oleh user (Ctrl+C)")
        return False


def main():
    # Banner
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
    
    # Konfirmasi awal
    confirm = input("\nMulai full pipeline? (Y/n): ").strip().lower()
    if confirm and confirm != 'y':
        print("Pipeline dibatalkan.")
        return
    
    total_start_time = time.time()
    
    # Pipeline steps
    pipeline_steps = [
        ("01_data_splitting.py", "Data Splitting"),
        ("02_preprocessing.py", "Preprocessing"),
        ("03_feature_extraction.py", "Feature Extraction"),
        ("04_feature_fusion.py", "Feature Fusion"),
        ("05_train_model.py", "Model Training"),
        ("06_evaluate_model.py", "Model Evaluation")
    ]
    
    results = []
    
    # Jalankan setiap step
    for i, (script_name, description) in enumerate(pipeline_steps, 1):
        print(f"\n{'='*70}")
        print(f"PROGRESS: Step {i}/{len(pipeline_steps)}")
        print(f"{'='*70}")
        
        success = run_script_auto(script_name, description)
        results.append((description, success))
        
        if not success:
            print("\n" + "="*70)
            print("PIPELINE STOPPED")
            print("="*70)
            print(f"\nError di: {description}")
            print(f"Script: {script_name}")
            break
        
        if i < len(pipeline_steps):
            print("\nMelanjutkan ke step berikutnya...")
            time.sleep(1)
    
    else:  # Semua berhasil
        total_elapsed = time.time() - total_start_time
        
        print("\n" + "="*70)
        print("PIPELINE SELESAI!")
        print("="*70)
        
        print(f"\nTotal waktu: {total_elapsed:.2f} detik ({total_elapsed/60:.2f} menit)")
        print(f"Selesai: {datetime.now().strftime('%H:%M:%S')}")
        
        print("\nSummary:")
        for desc, success in results:
            print(f"  {'✓' if success else '✗'} {desc}")
        
        print("\nCheck hasil di:")
        print("  - output/evaluation/evaluation_results_*.xlsx")
        print("  - output/evaluation/confusion_matrix.png")
        print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline dibatalkan")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {str(e)}")
        sys.exit(1)
