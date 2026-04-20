"""
src/app.py - Main application
"""
import cv2
import time
import os
import csv
from datetime import datetime

import config
from src.face_detector  import FaceEmotionDetector
from src.audio_detector import AudioEmotionDetector
from src.tts_engine     import TTSEngine
from src.display        import draw_results, draw_no_face, draw_fps


class EmotionApp:
    """
    Main emotion recognition application.
    - Camera is the primary source
    - Microphone is fallback when confidence is low
    - TTS announces emotion every 6 seconds
    - Dynamic confidence threshold based on brightness
    - Logs results to CSV file
    """

    def __init__(self):
        print("Loading model...")
        self.model = self._load_model()

        print("Initializing components...")
        self.face_det  = FaceEmotionDetector(self.model)
        self.audio_det = AudioEmotionDetector()
        self.tts       = TTSEngine()

        # App state
        self.current_emotion    = "Neutral"
        self.current_confidence = 0.0
        self.current_source     = "face"
        self.current_face_box   = None

        self.frame_count = 0
        self.fps         = 0.0
        self._fps_time   = time.time()
        self._fps_frames = 0

        # Logger
        self._log_file   = None
        self._log_writer = None
        self._init_logger()

        print("Ready!\n")
        print("Press Q or ESC to quit")
        print("Press S to speak current emotion\n")

    def _load_model(self):
        import tensorflow as tf
        if not os.path.exists(config.MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at: {config.MODEL_PATH}\n"
                "Please run train_emotion_model.py first!"
            )
        model = tf.keras.models.load_model(config.MODEL_PATH)
        print(f"Model loaded from: {config.MODEL_PATH}")
        return model

    def _init_logger(self):
        """Initialize CSV logger for results"""
        if not config.LOG_ENABLED:
            return
        timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path     = os.path.join(config.LOG_DIR, f"session_{timestamp}.csv")
        self._log_file   = open(log_path, 'w', newline='')
        self._log_writer = csv.writer(self._log_file)
        self._log_writer.writerow(["timestamp", "emotion", "confidence", "source", "brightness"])
        print(f"Logging results to: {log_path}")

    def _log_result(self, emotion, confidence, source, brightness):
        """Log a detection result"""
        if self._log_writer is None:
            return
        self._log_writer.writerow([
            datetime.now().strftime("%H:%M:%S"),
            emotion,
            f"{confidence:.2f}",
            source,
            f"{brightness:.0f}",
        ])

    def _get_brightness(self, frame_gray):
        """Calculate average brightness of frame"""
        return float(cv2.mean(frame_gray)[0])

    def _get_confidence_threshold(self, brightness):
        """
        Dynamic confidence threshold:
        - Low brightness → lower threshold (more lenient)
        - Normal brightness → standard threshold
        """
        if brightness < config.BRIGHTNESS_THRESHOLD:
            return config.CONFIDENCE_MIN_LOW
        return config.CONFIDENCE_MIN

    def _update_fps(self):
        self._fps_frames += 1
        now     = time.time()
        elapsed = now - self._fps_time
        if elapsed >= 1.0:
            self.fps         = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_time   = now

    def _on_audio_result(self, emotion, confidence):
        """Callback when audio analysis completes"""
        self.current_emotion    = emotion
        self.current_confidence = confidence
        self.current_source     = "audio"
        self.tts.speak(emotion)
        print(f"[MIC] {emotion} ({confidence*100:.0f}%)")

    def run(self):
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          config.TARGET_FPS)

        if not cap.isOpened():
            print("ERROR: Cannot open camera!")
            return

        print("Camera running...\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("ERROR: Failed to read frame")
                    break

                self._update_fps()
                self.frame_count += 1
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Calculate brightness for dynamic threshold
                brightness = self._get_brightness(frame_gray)
                threshold  = self._get_confidence_threshold(brightness)

                # Run inference every N frames
                if self.frame_count % config.INFERENCE_EVERY_N == 0:
                    result = self.face_det.detect(frame_gray, frame)

                    if result is not None:
                        emotion, confidence, box = result
                        self.current_face_box = box

                        if confidence >= threshold:
                            # Good confidence — use face result
                            self.current_emotion    = emotion
                            self.current_confidence = confidence
                            self.current_source     = "face"
                            self.tts.speak(emotion)
                            self._log_result(emotion, confidence, "face", brightness)

                        else:
                            # Low confidence — trigger audio fallback
                            print(f"[CAM] Low confidence ({confidence*100:.0f}%) — analyzing audio...")
                            self.audio_det.analyze_async(self._on_audio_result)
                            self._log_result(self.current_emotion, confidence, "audio_fallback", brightness)

                    else:
                        self.current_face_box = None

                # Draw results
                if self.current_face_box is not None:
                    frame = draw_results(
                        frame,
                        self.current_emotion,
                        self.current_confidence,
                        self.current_face_box,
                        self.current_source,
                    )
                else:
                    frame = draw_no_face(frame)

                frame = draw_fps(frame, self.fps)

                if config.SHOW_WINDOW:
                    cv2.imshow(config.WINDOW_TITLE, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('s'):
                    self.tts.speak(self.current_emotion)

        finally:
            cap.release()
            cv2.destroyAllWindows()
            if self._log_file:
                self._log_file.close()
            print("\nSystem closed.")
