# ArSignTutor — Interactive Arabic Sign Language Learning System

> **Note / ملاحظة:** This project was developed as a university graduation project for the AI department.  
> هذا المشروع تم تطويره كمشروع تخرج جامعي لقسم الذكاء الاصطناعي.

---

## Overview

ArSignTutor is a real-time interactive system for learning the **Arabic Sign Language alphabet (ArASL)**.  
The user performs hand signs in front of a webcam, and the system recognizes the letter instantly using a deep learning model.

The application includes a full **tutor mode** where the user is asked to spell words letter by letter, with scoring, streaks, difficulty levels, and live feedback.

> **ما يفعله البرنامج:** يطلب من المستخدم تهجئة كلمات بلغة الإشارة العربية أمام الكاميرا، ويعطيه نقاط وتقييم فوري.

---

## Key Features

- Recognizes **32 Arabic sign-language letters** in real time
- Interactive tutor mode with difficulty levels (Easy / Medium / Hard)
- Scoring system with streaks and immediate feedback
- Webcam-based, no special hardware required
- Temporal smoothing to reduce false detections

> **المميزات الرئيسية:** التعرف على 32 حرف، وضع تعليمي تفاعلي، نقاط وسلاسل إجابات، يعمل عبر كاميرا الويب العادية.

---

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning Model | MobileNetV2 (transfer learning, ImageNet pre-trained) |
| Hand Detection | MediaPipe Hand Landmarker |
| Web Application | Streamlit + streamlit-webrtc |
| Language | Python 3.10+ |
| Training Framework | PyTorch |

---

## Dataset

- **ArASL_Database_54K_Final** (available on Kaggle)
- ~54,000 images across 32 letter classes
- Images stored as grayscale-as-RGB (3 channels)

**Setup:** After downloading, place the extracted folder at:
```
dataset/raw/archive/ArASL_Database_54K_Final/ArASL_Database_54K_Final/
```

> **ملاحظة مهمة حول البيانات:** مجموعة البيانات لا تحتوي على معرّف للمُشير، لذلك التقسيم يتم عشوائياً على مستوى الصورة. هذا قد يرفع دقة الاختبار بشكل متفائل لأن إطارات متشابهة من نفس الشخص قد تظهر في التدريب والاختبار معاً. الدقة المُبلَّغ عنها (99.53%) يجب قراءتها في ضوء ذلك.

---

## Project Structure

```
ArSignTutor/
├── app.py                          # Main Streamlit app (webcam + game logic)
├── config.py                       # All settings and paths (single source of truth)
├── requirements.txt
├── classification_report.txt       # Per-class evaluation results
└── src/
    ├── model.py                    # ArSignModel (MobileNetV2 + custom head)
    ├── dataloader.py               # DataLoaders for train/val/test
    ├── preprocessing/
    │   ├── transforms.py           # Image transforms (augmentation + normalization)
    │   ├── split_dataset.py        # Train/val/test split
    │   ├── dataset_analysis.py     # Class distribution analysis
    │   └── visualize_augmentation.py
    ├── training/
    │   └── train_model.py          # Training loop
    └── evaluation/
        └── evaluate.py             # Evaluation + classification report + confusion matrix
```

---

## Installation

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# Linux / Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

> **ملاحظة:** ملف نموذج MediaPipe (`hand_landmarker.task`) يُنزَّل تلقائياً عند أول تشغيل للتطبيق.

---

## How to Run

Run each step in order:

```bash
# Step 1 — Analyze dataset distribution (optional)
python src/preprocessing/dataset_analysis.py

# Step 2 — Split dataset into train / val / test
python src/preprocessing/split_dataset.py

# Step 3 — Train the model (saves best weights to models/best_model.pth)
python src/training/train_model.py

# Step 4 — Evaluate on test set (generates report + confusion matrix)
python src/evaluation/evaluate.py

# Step 5 — Launch the interactive app
streamlit run app.py
```

> **ملاحظة:** الأوزان المدرَّبة غير مرفقة في المستودع. يجب تدريب النموذج أولاً أو وضع ملف `best_model.pth` يدوياً قبل تشغيل التطبيق.

---

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **99.53%** |
| Precision | 0.9954 |
| Recall | 0.9953 |
| F1-Score | 0.9953 |

Full per-class details are in `classification_report.txt`.

> **تنبيه:** هذه النتائج مبنية على تقسيم عشوائي على مستوى الصورة (انظر ملاحظة البيانات أعلاه). الأرقام مرتفعة لأن إطارات متشابهة لنفس الشخص قد تكون موزعة بين التدريب والاختبار.

---

## Model Details

- **Backbone:** MobileNetV2 pre-trained on ImageNet, fully fine-tuned
- **Head:** `Dropout(0.3) → Linear(1280, 32)`
- **Loss:** CrossEntropyLoss with label smoothing (0.05)
- **Optimizer:** Adam — learning rate `1e-3`, weight decay `1e-4`, with `ReduceLROnPlateau`
- **Input size:** 224×224 RGB with ImageNet normalization
- **Augmentation:** rotation ±10°, small translate/scale, brightness/contrast jitter
- **Inference:** MediaPipe crops the hand region, then majority-vote temporal smoothing over a window of frames confirms the letter

---

## Limitations & Future Work

1. **Image-level split leakage** — a signer-independent split would give a fairer accuracy estimate.
2. **Domain gap** — the model is trained on ArASL images but runs on a live webcam; partially addressed with CLAHE at inference time. Adding real webcam data during training would improve robustness.
3. **Word/sentence recognition** — extending the system beyond individual letters to full words or sentences is a natural next step.

> **المحدوديات:** التقسيم العشوائي قد يسرّب بيانات، وهناك فجوة بين صور التدريب والكاميرا الحية، والنظام حالياً يتعامل مع الحروف فقط وليس الكلمات الكاملة.

---

## Author

University Project — Artificial Intelligence Department · 2026
