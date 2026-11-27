"""
Flask Web App for Aksara Sunda Classification
"""

from flask import Flask, render_template, request, jsonify
import sys
import cv2
import numpy as np
import base64
from pathlib import Path
from predictor import PredictorPipeline
import io
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Initialize predictor (load models at startup)
def get_latest_model_dir():
    """Cari folder model_* terbaru dari output"""
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "output"
    
    if not output_dir.exists():
        # Fallback ke models/ lama jika ada
        old_model_dir = project_root / "models"
        if old_model_dir.exists():
            return old_model_dir
        return None
    
    # Cari folder model_* terbaru
    model_folders = sorted(
        [d for d in output_dir.iterdir() 
         if d.is_dir() and d.name.startswith("model_")],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )
    
    if model_folders:
        model_dir = model_folders[0]
        # Verifikasi file model ada
        if (model_dir / "svm_model.pkl").exists():
            return model_dir
    
    # Fallback ke models/ lama
    old_model_dir = project_root / "models"
    if old_model_dir.exists() and (old_model_dir / "svm_model.pkl").exists():
        return old_model_dir
    
    return None

MODEL_DIR = get_latest_model_dir()
CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"

if MODEL_DIR is None:
    raise FileNotFoundError("Model tidak ditemukan! Jalankan training terlebih dahulu.")

print(f"Loading model from: {MODEL_DIR}")
print("Loading models...")
predictor = PredictorPipeline(MODEL_DIR, CONFIG_PATH)
print("Models loaded successfully!")


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

# API endpoint for predicting from canvas or uploaded file
@app.route('/predict/canvas', methods=['POST'])
def predict_canvas():
    try:
        # Get base64 image from canvas
        image_data = request.form.get('image')
        
        if not image_data:
            return jsonify({'success': False, 'error': 'Tidak ada gambar'})
        
        # Remove data:image/png;base64, prefix
        if 'base64,' in image_data:
            image_data = image_data.split('base64,')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to numpy array (BGR for OpenCV)
        image_np = np.array(image.convert('RGB'))
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Predict
        result = predictor.predict(image_bgr)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': f'Error: {str(e)}'})

# API endpoint for predicting from uploaded file
@app.route('/predict/upload', methods=['POST'])
def predict_upload():
    try:
        # Get uploaded file
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'Tidak ada file'})
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'File kosong'})
        
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to numpy array (BGR for OpenCV)
        image_np = np.array(image.convert('RGB'))
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Predict
        result = predictor.predict(image_bgr)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': f'Error: {str(e)}'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
