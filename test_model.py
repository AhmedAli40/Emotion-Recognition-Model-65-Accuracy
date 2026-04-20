"""
test_model.py
=============
Tests the trained emotion model on the FER2013 test set
and shows detailed accuracy per emotion.

Run: python test_model.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ══════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════
MODEL_PATH = "models/emotion_cnn.keras"
DATA_DIR   = r"D:\emotion_recognition Acc 66.5\fer2013"
IMG_SIZE   = (48, 48)
BATCH_SIZE = 32

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ══════════════════════════════════════════
#  Load model
# ══════════════════════════════════════════
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"Model loaded: {MODEL_PATH}\n")

# ══════════════════════════════════════════
#  Load test data
# ══════════════════════════════════════════
test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, 'test'),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
)

# ══════════════════════════════════════════
#  Evaluate
# ══════════════════════════════════════════
print("Evaluating model on test set...")
loss, acc = model.evaluate(test_gen, verbose=1)

print(f"\n{'='*50}")
print(f"  Overall Accuracy : {acc*100:.2f}%")
print(f"  Loss             : {loss:.4f}")
print(f"{'='*50}\n")

# ══════════════════════════════════════════
#  Detailed per-emotion accuracy
# ══════════════════════════════════════════
print("Getting per-emotion accuracy...")
test_gen.reset()
y_pred_probs = model.predict(test_gen, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = test_gen.classes

print("\n" + "="*50)
print(" Per-Emotion Results:")
print("="*50)
print(classification_report(y_true, y_pred, target_names=EMOTIONS))

# ══════════════════════════════════════════
#  Confusion Matrix
# ══════════════════════════════════════════
cm = confusion_matrix(y_true, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_percent,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS,
)
plt.title(f'Confusion Matrix (%) — Overall Accuracy: {acc*100:.2f}%')
plt.ylabel('True Emotion')
plt.xlabel('Predicted Emotion')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("\nConfusion matrix saved: confusion_matrix.png")
