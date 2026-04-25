"""
app.py — Flask Web Application for Bone Fracture Detection
===========================================================
Provides a web interface where users can:
1. Upload an X-ray image
2. Get instant Fractured/Normal prediction
3. View Grad-CAM heatmap showing the fracture region

Run with: python app.py
Then open: http://127.0.0.1:5000
"""

import os
import uuid
import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import cv2
import base64

from gradcam import make_gradcam_heatmap, overlay_heatmap_on_image

# ─────────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────────

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size
app.config['UPLOAD_FOLDER'] = 'static/uploads'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
MODEL_PATH = "models/fracture_model.h5"
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.5   # Standard threshold: model output > 0.5 → Fractured (class index 1)
LAST_CONV_LAYER = 'conv5_block3_out'   # Last conv layer in ResNet50

os.makedirs('static/uploads', exist_ok=True)
os.makedirs('static/results', exist_ok=True)

# ─────────────────────────────────────────────
# LOAD MODEL AT STARTUP (once, not per-request)
# ─────────────────────────────────────────────

print("📂 Loading fracture detection model...")
try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("⚠️  Run train.py first to create the model.")
    model = None


def allowed_file(filename):
    """Check if uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(img_path):
    """Load and preprocess image for model prediction."""
    img = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode='rgb')
    img_array = image.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


def image_to_base64(img_path_or_array, is_array=False):
    """Convert image to base64 string for embedding in HTML."""
    if is_array:
        # OpenCV array → encode to JPEG bytes → base64
        _, buffer = cv2.imencode('.jpg', img_path_or_array)
        img_bytes = buffer.tobytes()
    else:
        with open(img_path_or_array, 'rb') as f:
            img_bytes = f.read()
    return base64.b64encode(img_bytes).decode('utf-8')


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    """Render the main upload page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle X-ray image upload and return prediction + Grad-CAM.

    Request: multipart/form-data with 'file' field
    Response: JSON with prediction, confidence, and base64 Grad-CAM image
    """

    # Validate model is loaded
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please run train.py first.',
            'status': 'error'
        }), 500

    # Validate file upload
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided', 'status': 'error'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected', 'status': 'error'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}',
            'status': 'error'
        }), 400

    try:
        # Save uploaded file with unique name (prevents conflicts)
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        # ── Prediction ──────────────────────────────
        img_array = preprocess_image(filepath)
        raw_output = float(model.predict(img_array, verbose=0)[0][0])
        # Invert: existing model was trained with fractured=0, normal=1 (inverted labels)
        probability = 1.0 - raw_output  # fracture_score: high = more likely fractured
        label = "Fractured" if probability > THRESHOLD else "Normal"
        confidence = probability if label == "Fractured" else (1 - probability)

        # ── Grad-CAM ────────────────────────────────
        heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER)
        gradcam_overlay = overlay_heatmap_on_image(filepath, heatmap, alpha=0.4)

        # ── Convert images to base64 for JSON response ──
        original_b64 = image_to_base64(filepath)
        gradcam_b64 = image_to_base64(gradcam_overlay, is_array=True)

        # ── Build response ───────────────────────────
        response = {
            'status': 'success',
            'label': label,
            'confidence': round(confidence * 100, 2),
            'probability': round(probability, 4),
            'threshold': THRESHOLD,
            'original_image': original_b64,
            'gradcam_image': gradcam_b64,
            'alert': label == 'Fractured',
            'message': (
                '⚠️ Potential fracture detected. Please consult a radiologist immediately.'
                if label == 'Fractured'
                else '✅ No fracture detected. Results should always be verified by a medical professional.'
            )
        }

        # Clean up uploaded file
        os.remove(filepath)

        return jsonify(response)

    except Exception as e:
        return jsonify({
            'error': f'Processing failed: {str(e)}',
            'status': 'error'
        }), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'threshold': THRESHOLD
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)