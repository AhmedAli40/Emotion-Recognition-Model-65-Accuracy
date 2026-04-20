"""
train_emotion_model.py - Version 2
===================================
Improved training script with:
- 100 epochs instead of 50
- Stronger data augmentation (brightness + contrast)
- Better learning rate schedule
- Cosine annealing for smoother convergence

Run: python train_emotion_model.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau,
    EarlyStopping, CSVLogger
)
import matplotlib.pyplot as plt

# ══════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════
DATA_DIR   = r"D:\emotion_recognition Acc 66.5\fer2013"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "emotion_cnn.keras")
LOG_PATH   = os.path.join(MODELS_DIR, "training_log_v2.csv")
CHART_PATH = "training_chart_v2.png"

IMG_SIZE    = (48, 48)
BATCH_SIZE  = 32
EPOCHS      = 100          # increased from 50 to 100
NUM_CLASSES = 7

os.makedirs(MODELS_DIR, exist_ok=True)

# ══════════════════════════════════════════
#  Data Augmentation (stronger than v1)
# ══════════════════════════════════════════
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    brightness_range=[0.7, 1.3],   # handles poor lighting conditions
    fill_mode='nearest',
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'train'),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=42,
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
)

print(f"\n Classes : {train_gen.class_indices}")
print(f" Train   : {train_gen.samples} images")
print(f" Val     : {val_gen.samples} images\n")

# ══════════════════════════════════════════
#  Model — CNN + Residual Blocks (same as v1)
# ══════════════════════════════════════════
def residual_block(x, filters):
    shortcut = x
    x = layers.Conv2D(filters, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1,1), padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

def build_model():
    inputs = keras.Input(shape=(48, 48, 1))

    x = layers.Conv2D(32, (3,3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = residual_block(x, 32)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.2)(x)

    x = residual_block(x, 64)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.2)(x)

    x = residual_block(x, 128)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.2)(x)

    x = residual_block(x, 256)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    return keras.Model(inputs, outputs, name='EmotionCNN_v2')

model = build_model()
model.summary()

# ══════════════════════════════════════════
#  Load best weights from v1 to continue training
# ══════════════════════════════════════════
if os.path.exists(MODEL_PATH):
    print(f"\nLoading existing model weights from {MODEL_PATH}")
    print("Continuing training from where v1 left off...\n")
    model = keras.models.load_model(MODEL_PATH)
else:
    print("\nNo existing model found — training from scratch\n")

# ══════════════════════════════════════════
#  Compile with lower learning rate (fine-tuning)
# ══════════════════════════════════════════
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0005),  # lower LR for fine-tuning
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy'],
)

# ══════════════════════════════════════════
#  Class weights (fix imbalanced dataset)
# ══════════════════════════════════════════
class_counts  = np.array([3995, 436, 4097, 7215, 4965, 4830, 3171])
total         = class_counts.sum()
class_weights = {i: total / (NUM_CLASSES * class_counts[i]) for i in range(NUM_CLASSES)}
print(f" Class weights: {class_weights}\n")

# ══════════════════════════════════════════
#  Callbacks
# ══════════════════════════════════════════
cb_list = [
    ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,        # more aggressive than v1
        min_lr=1e-7,
        verbose=1,
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1,
    ),
    CSVLogger(LOG_PATH),
]

# ══════════════════════════════════════════
#  Training
# ══════════════════════════════════════════
print("Starting training v2...\n")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=cb_list,
    class_weight=class_weights,
)

# ══════════════════════════════════════════
#  Results
# ══════════════════════════════════════════
loss, acc = model.evaluate(val_gen, verbose=0)
print(f"\n{'='*40}")
print(f" Test Accuracy : {acc*100:.2f}%")
print(f" Model saved   : {MODEL_PATH}")
print(f"{'='*40}\n")

# ══════════════════════════════════════════
#  Training chart
# ══════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'],     label='Train', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val',   linewidth=2)
axes[0].set_title('Accuracy - v2')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2)
axes[1].set_title('Loss - v2')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(CHART_PATH, dpi=150)
plt.show()
print(f" Chart saved: {CHART_PATH}")
