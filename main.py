"""
main.py - Entry point
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.app import EmotionApp

if __name__ == "__main__":
    app = EmotionApp()
    app.run()
