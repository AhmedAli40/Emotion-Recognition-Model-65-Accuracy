"""
src/tts_engine.py - Text to Speech engine
Announces detected emotion out loud using pyttsx3 (offline, no internet needed)
"""
import time
import threading
import logging

import config

logger = logging.getLogger("TTS")

try:
    import pyttsx3
    _TTS_OK = True
except ImportError:
    _TTS_OK = False
    logger.warning("pyttsx3 not installed — run: pip install pyttsx3")


class TTSEngine:
    """
    Announces emotions via TTS with a cooldown period.
    Runs in a background thread to avoid blocking the camera loop.
    """

    def __init__(self):
        self._last_spoken = 0.0
        self._lock        = threading.Lock()

        if not _TTS_OK:
            print("WARNING: TTS not available — display only mode")
            return

        # Test that pyttsx3 works correctly
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', config.TTS_RATE)
            voices = engine.getProperty('voices')
            if voices:
                engine.setProperty('voice', voices[0].id)
            engine.stop()
            print("TTS engine ready")
        except Exception as e:
            print(f"WARNING: TTS init error: {e}")

    def speak(self, emotion: str, source: str = "face"):
        """
        Announce the detected emotion.
        Respects cooldown — will not speak more than once per TTS_COOLDOWN_SEC.
        """
        if not _TTS_OK:
            return

        now = time.time()
        with self._lock:
            if now - self._last_spoken < config.TTS_COOLDOWN_SEC:
                return
            self._last_spoken = now

        # Full sentence announcement
        text = f"The person looks {emotion}"

        t = threading.Thread(target=self._say, args=(text,), daemon=True)
        t.start()

    def _say(self, text: str):
        """Speak text in a separate thread"""
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', config.TTS_RATE)
            voices = engine.getProperty('voices')
            if voices:
                engine.setProperty('voice', voices[0].id)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            logger.warning(f"TTS speak error: {e}")
