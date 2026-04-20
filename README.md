# نظام التعرف على المشاعر

## هيكل المشروع
```
emotion_recognition/
├── main.py                  ← نقطة البداية
├── config.py                ← كل الإعدادات
├── train_emotion_model.py   ← سكريبت التدريب
├── requirements.txt
├── models/
│   └── emotion_cnn.keras    ← الموديل (بيتعمل بعد التدريب)
└── src/
    ├── app.py               ← التطبيق الرئيسي
    ├── face_detector.py     ← كشف المشاعر من الوجه
    ├── audio_detector.py    ← كشف المشاعر من الصوت
    ├── tts_engine.py        ← Text to Speech
    └── display.py           ← رسم النتائج
```

## خطوات التشغيل

### 1. تنصيب المكتبات
```
pip install -r requirements.txt
```

### 2. تدريب الموديل
```
python train_emotion_model.py
```

### 3. تشغيل التطبيق
```
python main.py
```

## الإعدادات (config.py)
- `CAMERA_INDEX` : 0 = لاب توب، 1 = خارجية
- `CONFIDENCE_MIN` : الحد الأدنى للثقة (60%)
- `TTS_COOLDOWN_SEC` : الفترة بين كل كلامين (6 ثواني)
