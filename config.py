"""
config.py - Project settings
"""
import os

# ══════════════════════════════════════════
#  Camera settings
# ══════════════════════════════════════════
CAMERA_INDEX  = 1
FRAME_WIDTH   = 640
FRAME_HEIGHT  = 480
TARGET_FPS    = 15

# ══════════════════════════════════════════
#  Model settings
# ══════════════════════════════════════════
MODEL_PATH        = "models/emotion_cnn.keras"
IMG_SIZE          = (48, 48)
INFERENCE_EVERY_N = 4

EMOTIONS_EN = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise",
}

# ══════════════════════════════════════════
#  Dynamic confidence threshold
# ══════════════════════════════════════════
CONFIDENCE_MIN       = 0.45   # base threshold
CONFIDENCE_MIN_LOW   = 0.35   # used when brightness is low
BRIGHTNESS_THRESHOLD = 80     # below this value → use lower threshold

# ══════════════════════════════════════════
#  Smoothing settings
# ══════════════════════════════════════════
SMOOTHING_WINDOW = 12
MIN_STABLE_RATIO = 0.55

# ══════════════════════════════════════════
#  Audio fallback settings
# ══════════════════════════════════════════
AUDIO_ENABLED      = True
AUDIO_SAMPLE_RATE  = 16000
AUDIO_RECORD_SEC   = 2.5
AUDIO_DEVICE_INDEX = None

# ══════════════════════════════════════════
#  TTS settings
# ══════════════════════════════════════════
TTS_COOLDOWN_SEC = 6.0
TTS_RATE         = 150

# ══════════════════════════════════════════
#  Display settings
# ══════════════════════════════════════════
SHOW_WINDOW  = True
WINDOW_TITLE = "Emotion Recognition System"

EMOTION_COLORS = {
    "Angry":    (0,   0,   255),
    "Disgust":  (0,   140, 255),
    "Fear":     (128, 0,   128),
    "Happy":    (0,   255, 0  ),
    "Neutral":  (200, 200, 200),
    "Sad":      (255, 100, 0  ),
    "Surprise": (0,   255, 255),
}

# ══════════════════════════════════════════
#  Results logging
# ══════════════════════════════════════════
LOG_ENABLED = True
LOG_DIR     = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
