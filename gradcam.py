"""
gradcam.py — Grad-CAM Visualization for Fracture Detection
===========================================================
Grad-CAM (Gradient-weighted Class Activation Mapping) highlights
WHICH PART of the X-ray caused the model to predict "Fractured".

How it works:
1. Run a forward pass through the model
2. Get the gradients of the output w.r.t. the last conv layer
3. Weight the feature maps by these gradients
4. Overlay the heatmap on the original X-ray image
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def load_and_preprocess(img_path, target_size=(224, 224)):
    """Load and preprocess an X-ray image for model input."""
    img = image.load_img(img_path, target_size=target_size, color_mode='rgb')
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0              # Normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension → (1, 224, 224, 3)
    return img_array


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate Grad-CAM heatmap.

    Parameters:
    -----------
    img_array : numpy array of shape (1, 224, 224, 3)
    model : trained Keras model
    last_conv_layer_name : name of the last convolutional layer in the model
    pred_index : class index to visualize (None = use predicted class)

    Returns:
    --------
    heatmap : 2D numpy array of shape (H, W) with values in [0, 1]
    """

    # Create a model that outputs:
    # 1. The activations of the last conv layer
    # 2. The final prediction
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,  # Feature maps
            model.output                                     # Final prediction
        ]
    )

    # Record operations for automatic differentiation
    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        # For binary classification, get the score of the predicted class
        class_channel = predictions[:, 0]

    # Compute the gradient of the class score w.r.t. the conv layer outputs
    # This tells us: "how much does each feature map pixel affect the prediction?"
    grads = tape.gradient(class_channel, conv_outputs)

    # Pool the gradients over the spatial dimensions (average over height & width)
    # Shape: (num_filters,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each feature map by its corresponding gradient
    # Then sum across all feature maps → heatmap
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize the heatmap to [0, 1] for visualization
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap_on_image(img_path, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Superimpose the Grad-CAM heatmap onto the original X-ray.

    Parameters:
    -----------
    img_path : path to original image
    heatmap   : 2D array from make_gradcam_heatmap()
    alpha     : transparency of the heatmap overlay (0=invisible, 1=fully opaque)
    colormap  : OpenCV colormap (JET = blue→green→red)

    Returns:
    --------
    superimposed_img : BGR image with heatmap overlay
    """
    # Load original image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))

    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    # Convert heatmap to 0–255 range and apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)

    # Blend original image with heatmap
    # alpha = weight of heatmap, (1-alpha) = weight of original image
    superimposed_img = cv2.addWeighted(img, 1 - alpha, colored_heatmap, alpha, 0)

    return superimposed_img


def generate_gradcam(img_path, model, last_conv_layer_name='conv5_block3_out',
                     save_path=None, threshold=0.5):
    """
    Full pipeline: preprocess → predict → Grad-CAM → overlay → display/save.

    Parameters:
    -----------
    img_path            : path to X-ray image
    model               : loaded Keras model
    last_conv_layer_name: last conv layer in ResNet50 is 'conv5_block3_out'
    save_path           : if provided, save the result image here
    threshold           : decision threshold for fracture prediction

    Returns:
    --------
    prediction_label : 'Fractured' or 'Normal'
    confidence       : float between 0 and 1
    """
    # Preprocess
    img_array = load_and_preprocess(img_path)

    # Predict
    pred_proba = model.predict(img_array, verbose=0)[0][0]
    prediction_label = "Fractured" if pred_proba > threshold else "Normal"
    confidence = pred_proba if pred_proba > threshold else (1 - pred_proba)

    print(f"🔍 Prediction: {prediction_label} ({confidence:.1%} confidence)")

    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

    # Overlay on image
    overlay = overlay_heatmap_on_image(img_path, heatmap)

    # Load original for comparison
    original = cv2.imread(img_path)
    original = cv2.resize(original, (224, 224))

    # Plot: Original | Heatmap | Overlay
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original X-Ray', fontsize=13)
    axes[0].axis('off')

    # Display raw heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap', fontsize=13)
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    color = 'red' if prediction_label == 'Fractured' else 'green'
    axes[2].set_title(
        f'Overlay — {prediction_label}\n({confidence:.1%} confidence)',
        fontsize=13, color=color, fontweight='bold'
    )
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Grad-CAM saved to {save_path}")

    plt.show()
    return prediction_label, confidence, overlay


# ─────────────────────────────────────────────
# STANDALONE TEST — Run this file directly to test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python gradcam.py <path_to_xray_image>")
        sys.exit(1)

    MODEL_PATH = "models/fracture_model.h5"
    img_path = sys.argv[1]

    print(f"📂 Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)

    label, confidence, overlay = generate_gradcam(img_path, model)
    print(f"\n✅ Result: {label} ({confidence:.1%} confident)")