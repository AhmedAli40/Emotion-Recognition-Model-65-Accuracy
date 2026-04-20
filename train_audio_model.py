"""
train_audio_model.py
=====================
Train a CNN model for speech emotion recognition using RAVDESS dataset.
Features: MFCCs + Mel Spectrogram + Chroma
Expected accuracy: 70-80% on RAVDESS

Run: python train_audio_model.py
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import librosa
import glob

# ══════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════
DATA_DIR    = r"ravdess_data"
MODELS_DIR  = "models"
MODEL_PATH  = os.path.join(MODELS_DIR, "audio_emotion_model.keras")
LOG_PATH    = os.path.join(MODELS_DIR, "audio_training_log.csv")
CHART_PATH  = "audio_training_chart.png"

SAMPLE_RATE  = 22050
DURATION     = 3       # seconds per clip
N_MFCC       = 40
N_MELS       = 128
HOP_LENGTH   = 512
BATCH_SIZE   = 32
EPOCHS       = 100

# Map RAVDESS emotion codes to our 7 emotions
# We map Calm→Neutral since we don't use Calm
EMOTION_MAP = {
    '01': 'Neutral',    # neutral
    '02': 'Neutral',    # calm → neutral
    '03': 'Happy',      # happy
    '04': 'Sad',        # sad
    '05': 'Angry',      # angry
    '06': 'Fear',       # fearful
    '07': 'Disgust',    # disgust
    '08': 'Surprise',   # surprised
}

os.makedirs(MODELS_DIR, exist_ok=True)

# ══════════════════════════════════════════
#  Feature Extraction
# ══════════════════════════════════════════
def extract_features(file_path, sample_rate=SAMPLE_RATE, duration=DURATION):
    """
    Extract audio features:
    - MFCCs (40 coefficients)
    - Mel Spectrogram (128 bands)
    - Chroma features (12 bins)
    Returns a 2D feature array of shape (180, time_steps)
    """
    try:
        # Load audio
        audio, sr = librosa.load(file_path, sr=sample_rate, duration=duration)

        # Pad or trim to fixed length
        target_length = sample_rate * duration
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]

        # MFCCs
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
        mfcc_delta = librosa.feature.delta(mfcc)

        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=HOP_LENGTH)

        # Combine all features
        features = np.vstack([mfcc, mfcc_delta, mel_db, chroma])  # (220, time_steps)

        # Normalize
        features = (features - features.mean()) / (features.std() + 1e-8)

        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


# ══════════════════════════════════════════
#  Load Dataset
# ══════════════════════════════════════════
print("Loading RAVDESS dataset...")

X = []
y = []

# Search in all Actor folders
wav_files = glob.glob(os.path.join(DATA_DIR, "**", "*.wav"), recursive=True)
print(f"Found {len(wav_files)} audio files")

for i, file_path in enumerate(wav_files):
    # Extract emotion code from filename
    filename   = os.path.basename(file_path)
    parts      = filename.split('-')

    if len(parts) < 3:
        continue

    emotion_code = parts[2]
    if emotion_code not in EMOTION_MAP:
        continue

    emotion = EMOTION_MAP[emotion_code]

    # Extract features
    features = extract_features(file_path)
    if features is None:
        continue

    X.append(features)
    y.append(emotion)

    if (i + 1) % 100 == 0:
        print(f"  Processed {i+1}/{len(wav_files)} files...")

print(f"\nTotal samples loaded: {len(X)}")

# ══════════════════════════════════════════
#  Prepare Data
# ══════════════════════════════════════════
X = np.array(X)
print(f"Feature shape: {X.shape}")

# Fix time dimension to consistent size
time_steps = X.shape[2]
X = X[..., np.newaxis]  # Add channel dim: (samples, features, time, 1)

# Encode labels
le      = LabelEncoder()
y_enc   = le.fit_transform(y)
y_cat   = keras.utils.to_categorical(y_enc)
classes = le.classes_
n_classes = len(classes)

print(f"Classes: {classes}")
print(f"Number of classes: {n_classes}")

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_enc
)

print(f"Train: {len(X_train)} | Val: {len(X_val)}")

# Save class labels for inference
np.save(os.path.join(MODELS_DIR, "audio_classes.npy"), classes)
print(f"Classes saved to: {MODELS_DIR}/audio_classes.npy")

# ══════════════════════════════════════════
#  Build Model — 2D CNN
# ══════════════════════════════════════════
def build_audio_model(input_shape, n_classes):
    inputs = keras.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(0.25)(x)

    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs, name='AudioEmotionCNN')

input_shape = X_train.shape[1:]
model = build_audio_model(input_shape, n_classes)
model.summary()

# ══════════════════════════════════════════
#  Compile
# ══════════════════════════════════════════
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

# ══════════════════════════════════════════
#  Callbacks
# ══════════════════════════════════════════
cb_list = [
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, verbose=1),
    CSVLogger(LOG_PATH),
]

# ══════════════════════════════════════════
#  Training
# ══════════════════════════════════════════
print("\nStarting audio model training...\n")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    callbacks=cb_list,
)

# ══════════════════════════════════════════
#  Results
# ══════════════════════════════════════════
loss, acc = model.evaluate(X_val, y_val, verbose=0)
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
axes[0].set_title('Audio Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'],     label='Train', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val',   linewidth=2)
axes[1].set_title('Audio Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(CHART_PATH, dpi=150)
plt.show()
print(f" Chart saved: {CHART_PATH}")
