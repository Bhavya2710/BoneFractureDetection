"""
predict.py — Standalone Prediction Script
==========================================
Use this to quickly test any X-ray image from the command line.
Usage: python predict.py path/to/xray.jpg
"""

import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import cv2

# Configuration
MODEL_PATH = "models/fracture_model.h5"
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.5   # Standard threshold: fracture_score > 0.5 → Fractured


def predict_fracture(img_path, model, threshold=THRESHOLD):
    """
    Predict whether an X-ray shows a fracture.

    Parameters:
    -----------
    img_path  : path to X-ray image (.jpg, .png)
    model     : loaded Keras model
    threshold : probability cutoff for 'Fractured' classification

    Returns:
    --------
    dict with keys: label, confidence, probability, threshold_used
    """
    # Load and preprocess image
    img = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode='rgb')
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    raw_output = model.predict(img_array, verbose=0)[0][0]

    # The existing model was trained with inverted labels (fractured=0, normal=1)
    # so we invert the output: high raw_output = normal, low raw_output = fractured
    probability = 1.0 - raw_output  # fracture_score: high = more likely fractured

    # Apply threshold
    label = "Fractured" if probability > threshold else "Normal"
    confidence = probability if label == "Fractured" else (1 - probability)

    return {
        "label": label,
        "confidence": float(confidence),
        "probability": float(probability),
        "threshold_used": threshold
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Please provide an image path.")
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]

    print(f"📂 Loading model...")
    model = load_model(MODEL_PATH)
    print(f"✅ Model loaded.\n")

    result = predict_fracture(img_path, model)

    print("─" * 40)
    print(f"🦴 X-Ray Analysis Result")
    print("─" * 40)
    print(f"📁 Image     : {img_path}")
    print(f"🏷️  Label     : {result['label']}")
    print(f"📊 Confidence: {result['confidence']:.1%}")
    print(f"📈 Raw Prob  : {result['probability']:.4f}")
    print(f"⚖️  Threshold : {result['threshold_used']}")
    print("─" * 40)

    if result['label'] == 'Fractured':
        print("⚠️  ALERT: Potential fracture detected. Please consult a radiologist.")
    else:
        print("✅ No fracture detected. Always verify with a medical professional.")