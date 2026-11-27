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
MODEL_DIR = Path(__file__).parent.parent / "models"
CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"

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
