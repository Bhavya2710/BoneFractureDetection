"""
train.py — Bone Fracture Detection Model Training
==================================================
This script:
1. Loads X-ray images from dataset/ folder
2. Applies data augmentation to prevent overfitting
3. Uses Transfer Learning with ResNet50 (pretrained on ImageNet)
4. Fine-tunes the model for fracture detection
5. Saves the best model to models/fracture_model.h5
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
IMAGE_SIZE = (224, 224)       # ResNet50 expects 224x224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
DATASET_DIR = "dataset"
#print(os.listdir(DATASET_DIR))
MODEL_SAVE_PATH = "models/fracture_model.h5"

os.makedirs("models", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: DATA AUGMENTATION
# Why? Medical datasets are small. Augmentation artificially
# expands the dataset by creating modified versions of images.
# This prevents the model from memorizing training data (overfitting).
# ─────────────────────────────────────────────

train_datagen = ImageDataGenerator(
    rescale=1./255,              # Normalize pixel values to [0, 1]
    rotation_range=15,           # Randomly rotate images ±15 degrees
    width_shift_range=0.1,       # Randomly shift image horizontally by 10%
    height_shift_range=0.1,      # Randomly shift image vertically by 10%
    shear_range=0.1,             # Apply shearing transformations
    zoom_range=0.1,              # Random zoom in/out by 10%
    horizontal_flip=True,        # Randomly flip images horizontally
    fill_mode='nearest'          # Fill empty pixels after transformation
)

# Validation data: ONLY rescale, no augmentation
# We want to evaluate on real, unmodified images
val_datagen = ImageDataGenerator(rescale=1./255)

# Load images from folders
# Folder structure: dataset/train/fractured/ and dataset/train/normal/
train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'train'),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',         # Binary: fractured (1) or normal (0)
    classes=['normal', 'fractured'],  # Explicit: normal=0, fractured=1
    color_mode='rgb',            # ResNet50 expects 3-channel RGB
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'val'),
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    classes=['normal', 'fractured'],  # Explicit: normal=0, fractured=1
    color_mode='rgb',
    shuffle=False
)

print(f"\n✅ Class mapping: {train_generator.class_indices}")
print(f"📊 Training samples: {train_generator.samples}")
print(f"📊 Validation samples: {val_generator.samples}")

# ─────────────────────────────────────────────
# STEP 2: TRANSFER LEARNING WITH ResNet50
# Why Transfer Learning?
# ResNet50 is already trained on 1.2 million images (ImageNet).
# It already "knows" edges, textures, shapes — the low-level features.
# We just teach it the HIGH-LEVEL task: fracture vs normal.
# This requires less data and trains much faster.
# ─────────────────────────────────────────────

# Load ResNet50 WITHOUT the top classification layers
# include_top=False means we remove the final Dense layers
# weights='imagenet' loads pre-trained weights
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# FREEZE the base model layers initially
# We don't want to destroy the pre-trained knowledge during early training
base_model.trainable = False

# ─────────────────────────────────────────────
# STEP 3: ADD CUSTOM CLASSIFICATION HEAD
# We add our own layers on top of ResNet50
# ─────────────────────────────────────────────

x = base_model.output

# GlobalAveragePooling2D: Converts (7, 7, 2048) feature maps to (2048,)
# This is better than Flatten for medical images — reduces overfitting
x = GlobalAveragePooling2D()(x)

# Dense layer with BatchNormalization and Dropout
# BatchNorm: Normalizes activations — speeds up training, reduces sensitivity to learning rate
# Dropout(0.5): Randomly turns off 50% of neurons during training — prevents overfitting
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)

x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

# Final output: sigmoid for binary classification
# Output is a probability between 0 and 1
# > 0.5 → Fractured, < 0.5 → Normal
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# ─────────────────────────────────────────────
# STEP 4: COMPILE THE MODEL
# ─────────────────────────────────────────────

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',   # Standard loss for binary classification
    metrics=[
        'accuracy',
        tf.keras.metrics.Recall(name='recall'),        # ← MOST IMPORTANT for medical AI
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

model.summary()

# ─────────────────────────────────────────────
# STEP 5: CALLBACKS
# These automatically manage training for us
# ─────────────────────────────────────────────

callbacks = [
    # Save the best model (based on validation accuracy)
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_recall',    # Monitor recall (not accuracy!) for medical AI
        save_best_only=True,
        mode='max',
        verbose=1
    ),

    # Stop training if val_loss doesn't improve for 7 epochs
    EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),

    # Reduce learning rate if stuck (plateau)
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,              # Halve the learning rate
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ─────────────────────────────────────────────
# STEP 6: PHASE 1 TRAINING — Only train top layers
# ─────────────────────────────────────────────

print("\n🚀 Phase 1: Training custom head (base model frozen)...")

history1 = model.fit(
    train_generator,
    epochs=5,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────
# STEP 7: PHASE 2 FINE-TUNING
# Now unfreeze the last 30 layers of ResNet50
# and train with a very small learning rate
# This allows the model to adapt to X-ray images
# ─────────────────────────────────────────────

print("\n🔧 Phase 2: Fine-tuning ResNet50 (last 30 layers unfrozen)...")

base_model.trainable = True

# Freeze all layers EXCEPT the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile with very small learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=1e-5),  # 10x smaller LR for fine-tuning
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

history2 = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────
# STEP 8: PLOT TRAINING HISTORY
# ─────────────────────────────────────────────

def plot_history(history, title="Training History"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', color='blue')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[0].set_xlabel('Epoch')

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss', color='blue')
    axes[1].plot(history.history['val_loss'], label='Val Loss', color='orange')
    axes[1].set_title('Loss')
    axes[1].legend()
    axes[1].set_xlabel('Epoch')

    # Recall (most important for medical AI)
    axes[2].plot(history.history['recall'], label='Train Recall', color='green')
    axes[2].plot(history.history['val_recall'], label='Val Recall', color='red')
    axes[2].set_title('Recall (Sensitivity)')
    axes[2].legend()
    axes[2].set_xlabel('Epoch')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print("📈 Training history saved to training_history.png")

plot_history(history2, "Fine-Tuning History")

# ─────────────────────────────────────────────
# STEP 9: EVALUATE ON VALIDATION SET
# ─────────────────────────────────────────────

print("\n📊 Evaluating model on validation set...")
val_generator.reset()
y_pred_proba = model.predict(val_generator, verbose=1)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()
y_true = val_generator.classes

# Adjust threshold for medical AI — lower threshold = higher recall
# This means we prefer false positives (false alarm) over false negatives (missed fracture)
THRESHOLD = 0.5
y_pred_tuned = (y_pred_proba > THRESHOLD).astype(int).flatten()

print(f"\n📋 Classification Report (threshold={THRESHOLD}):")
print(classification_report(y_true, y_pred_tuned, target_names=['Normal', 'Fractured']))

print("\n🔢 Confusion Matrix:")
cm = confusion_matrix(y_true, y_pred_tuned)
print(cm)
print(f"TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")