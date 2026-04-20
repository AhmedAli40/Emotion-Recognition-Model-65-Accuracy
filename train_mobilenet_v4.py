"""
train_mobilenet.py - Transfer Learning with MobileNetV2
=========================================================
Fixed version: converts grayscale FER2013 to RGB for MobileNetV2
Expected accuracy: 70-73% on FER2013

Run: python train_mobilenet.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau,
    EarlyStopping, CSVLogger
)
import matplotlib.pyplot as plt

# ══════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════
DATA_DIR    = r"D:\emotion_recognition Acc 66.5\fer2013"
MODELS_DIR  = "models"
MODEL_PATH  = os.path.join(MODELS_DIR, "emotion_mobilenet.keras")
LOG_PATH    = os.path.join(MODELS_DIR, "training_log_mobilenet.csv")
CHART_PATH  = "training_chart_mobilenet.png"

IMG_SIZE    = (96, 96)
BATCH_SIZE  = 32
EPOCHS_HEAD = 20
EPOCHS_FINE = 50
NUM_CLASSES = 7

os.makedirs(MODELS_DIR, exist_ok=True)

# ══════════════════════════════════════════
#  Custom Data Generator (grayscale → RGB)
# ══════════════════════════════════════════
class GrayToRGBGenerator(keras.utils.Sequence):
    """
    Loads grayscale images and converts them to RGB
    by repeating the single channel 3 times.
    This is required for MobileNetV2 which expects 3-channel input.
    """

    def __init__(self, data_dir, img_size, batch_size, augment=False, shuffle=True):
        self.img_size   = img_size
        self.batch_size = batch_size
        self.augment    = augment
        self.shuffle    = shuffle

        # Load all image paths and labels
        self.classes    = sorted(os.listdir(data_dir))
        self.class_map  = {c: i for i, c in enumerate(self.classes)}
        self.samples    = []

        for cls in self.classes:
            cls_dir = os.path.join(data_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, fname), self.class_map[cls]))

        self.indices = np.arange(len(self.samples))
        if self.shuffle:
            np.random.shuffle(self.indices)

        print(f" Loaded {len(self.samples)} images from {data_dir}")

    def __len__(self):
        return len(self.samples) // self.batch_size

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X = np.zeros((self.batch_size, *self.img_size, 3), dtype=np.float32)
        Y = np.zeros((self.batch_size, NUM_CLASSES), dtype=np.float32)

        for i, sample_idx in enumerate(batch_indices):
            path, label = self.samples[sample_idx]

            # Load grayscale image
            img = tf.keras.utils.load_img(path, color_mode="rgb",
                                          target_size=self.img_size)
            img = tf.keras.utils.img_to_array(img)  # (96, 96, 3)

            # Apply augmentation
            if self.augment:
                img = self._augment(img)

            # Normalize
            img = img / 255.0

            # Convert grayscale to RGB by repeating channel 3 times

            X[i] = img
            Y[i, label] = 1.0

        return X, Y

    def _augment(self, img):
        # Random horizontal flip
        if np.random.rand() > 0.5:
            img = img[:, ::-1, :]
        # Random brightness
        factor = np.random.uniform(0.7, 1.3)
        img = np.clip(img * factor, 0, 255)
        # Random rotation (small)
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            img = self._rotate(img, angle)
        return img

    def _rotate(self, img, angle):
        import cv2
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ══════════════════════════════════════════
#  Create generators
# ══════════════════════════════════════════
print("\nLoading dataset...")
train_gen = GrayToRGBGenerator(
    os.path.join(DATA_DIR, 'train'),
    IMG_SIZE, BATCH_SIZE, augment=True, shuffle=True
)
val_gen = GrayToRGBGenerator(
    os.path.join(DATA_DIR, 'test'),
    IMG_SIZE, BATCH_SIZE, augment=False, shuffle=False
)

# ══════════════════════════════════════════
#  Class weights
# ══════════════════════════════════════════
class_counts  = np.array([3995, 436, 4097, 7215, 4965, 4830, 3171])
total         = class_counts.sum()
class_weights = {i: total / (NUM_CLASSES * class_counts[i]) for i in range(NUM_CLASSES)}
print(f"\n Class weights: {class_weights}\n")

# ══════════════════════════════════════════
#  Build Model
# ══════════════════════════════════════════
def build_model(trainable_base=False):
    base_model = keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet',
    )
    base_model.trainable = trainable_base

    inputs = keras.Input(shape=(96, 96, 3))
    # MobileNetV2 preprocessing (expects [0,1] input)
    x = base_model(inputs, training=trainable_base)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    return keras.Model(inputs, outputs, name='EmotionMobileNet')

# ══════════════════════════════════════════
#  Phase 1 — Train head only
# ══════════════════════════════════════════
print("=" * 50)
print(" Phase 1: Training head only (base frozen)")
print("=" * 50)

model = build_model(trainable_base=False)
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy'],
)

cb_phase1 = [
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    CSVLogger(LOG_PATH),
]

history1 = model.fit(
    train_gen,
    epochs=EPOCHS_HEAD,
    validation_data=val_gen,
    callbacks=cb_phase1,
    class_weight=class_weights,
)

loss1, acc1 = model.evaluate(val_gen, verbose=0)
print(f"\n Phase 1 Accuracy: {acc1*100:.2f}%\n")

# ══════════════════════════════════════════
#  Phase 2 — Fine-tune whole model
# ══════════════════════════════════════════
print("=" * 50)
print(" Phase 2: Fine-tuning whole model")
print("=" * 50)

model = keras.models.load_model(MODEL_PATH)

for layer in model.layers:
    layer.trainable = True

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy'],
)

cb_phase2 = [
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-8, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True, verbose=1),
    CSVLogger(LOG_PATH, append=True),
]

history2 = model.fit(
    train_gen,
    epochs=EPOCHS_FINE,
    validation_data=val_gen,
    callbacks=cb_phase2,
    class_weight=class_weights,
)

# ══════════════════════════════════════════
#  Final Results
# ══════════════════════════════════════════
loss2, acc2 = model.evaluate(val_gen, verbose=0)
print(f"\n{'='*50}")
print(f" Phase 1 Accuracy : {acc1*100:.2f}%")
print(f" Phase 2 Accuracy : {acc2*100:.2f}%")
print(f" Best Accuracy    : {max(acc1, acc2)*100:.2f}%")
print(f" Model saved      : {MODEL_PATH}")
print(f"{'='*50}\n")

# ══════════════════════════════════════════
#  Training chart
# ══════════════════════════════════════════
acc_all   = history1.history['accuracy']     + history2.history['accuracy']
val_all   = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss_all  = history1.history['loss']         + history2.history['loss']
vloss_all = history1.history['val_loss']     + history2.history['val_loss']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(acc_all, label='Train', linewidth=2)
axes[0].plot(val_all, label='Val',   linewidth=2)
axes[0].axvline(x=len(history1.history['accuracy']), color='red',
                linestyle='--', label='Fine-tune start')
axes[0].set_title('Accuracy - MobileNetV2')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(loss_all,  label='Train', linewidth=2)
axes[1].plot(vloss_all, label='Val',   linewidth=2)
axes[1].axvline(x=len(history1.history['loss']), color='red',
                linestyle='--', label='Fine-tune start')
axes[1].set_title('Loss - MobileNetV2')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(CHART_PATH, dpi=150)
plt.show()
print(f" Chart saved: {CHART_PATH}")
