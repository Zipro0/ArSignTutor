from pathlib import Path
import urllib.request
import random
import time
from collections import deque, Counter

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import mediapipe as mp
import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase


# MediaPipe 0.10+ removed the solutions API; this wrapper restores the old interface.
_HAND_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def _ensure_hand_model():
    if not _HAND_MODEL_PATH.exists():
        urllib.request.urlretrieve(_HAND_MODEL_URL, str(_HAND_MODEL_PATH))
    return str(_HAND_MODEL_PATH)


class _HandLandmarks:
    def __init__(self, lms):
        self.landmark = lms


class _HandsResult:
    def __init__(self, result):
        self.multi_hand_landmarks = (
            [_HandLandmarks(lms) for lms in result.hand_landmarks]
            if result.hand_landmarks else None
        )


class _HandsDetector:
    def __init__(self, static_image_mode=False, max_num_hands=1,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5, **_):
        from mediapipe.tasks import python as _p
        from mediapipe.tasks.python import vision as _v
        mode = _v.RunningMode.IMAGE if static_image_mode else _v.RunningMode.VIDEO
        opts = _v.HandLandmarkerOptions(
            base_options=_p.BaseOptions(model_asset_path=_ensure_hand_model()),
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            running_mode=mode,
        )
        self._lmk = _v.HandLandmarker.create_from_options(opts)
        self._video = not static_image_mode
        self._ts = 0

    def process(self, frame_rgb):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        if self._video:
            self._ts += 33
            return _HandsResult(self._lmk.detect_for_video(img, self._ts))
        return _HandsResult(self._lmk.detect(img))

    def close(self):
        try:
            self._lmk.close()
        except Exception:
            pass


import sys
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
import config

BASE_DIR = _APP_DIR
MODEL_CANDIDATES = [
    BASE_DIR / "best_model.pth",
    BASE_DIR / "models" / "best_model.pth",
    BASE_DIR / "models" / "full_arabic_model_finetuned.pth",
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), None)

IMG_SIZE = config.IMAGE_SIZE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Larger than config.SMOOTHING_WINDOW intentionally: video stream needs more
# frames to stabilise a prediction than a single static image.
SMOOTHING_WINDOW = 25
MIN_VOTES = 15
CONF_THRESHOLD = 75.0
MIN_FRAME_CONF = 50.0
WRONG_CONF_THRESHOLD = 75.0

POINTS_PER_LETTER = 10
STREAK_BONUS = 5

CORRECT_COOLDOWN = 2.0
WRONG_COOLDOWN = 1.5

INFER_EVERY = 2
BLUR_KSIZE = 21

RTC_CONFIG = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
}

ARABIC_LETTERS = {
    "ain": "ع", "al": "ال", "aleff": "ا", "bb": "ب", "dal": "د",
    "dha": "ظ", "dhad": "ض", "fa": "ف", "gaaf": "ق", "ghain": "غ",
    "ha": "هـ", "haa": "ح", "jeem": "ج", "kaaf": "ك", "khaa": "خ",
    "la": "لا", "laam": "ل", "meem": "م", "nun": "ن", "ra": "ر",
    "saad": "ص", "seen": "س", "sheen": "ش", "ta": "ط", "taa": "ت",
    "thal": "ذ", "thaa": "ث", "toot": "ة", "waw": "و", "ya": "ي",
    "yaa": "ى", "zay": "ز",
}

def to_arabic(label):
    return ARABIC_LETTERS.get(label, label)


WORDS_EASY = {
    "باب": ["bb", "aleff", "bb"],
    "دار": ["dal", "aleff", "ra"],
    "فاز": ["fa", "aleff", "zay"],
    "زاد": ["zay", "aleff", "dal"],
    "راس": ["ra", "aleff", "seen"],
    "كلب": ["kaaf", "laam", "bb"],
    "شال": ["sheen", "aleff", "laam"],
    "قال": ["gaaf", "aleff", "laam"],
    "جرس": ["jeem", "ra", "seen"],
    "ثلج": ["thaa", "laam", "jeem"],
    "فكر": ["fa", "kaaf", "ra"],
    "لهب": ["laam", "ha", "bb"],
    "ركب": ["ra", "kaaf", "bb"],
    "كرز": ["kaaf", "ra", "zay"],
    "جهل": ["jeem", "ha", "laam"],
    "بحر": ["bb", "haa", "ra"],
    "نور": ["nun", "waw", "ra"],
    "ذهب": ["thal", "ha", "bb"],
    "ورد": ["waw", "ra", "dal"],
    "شجر": ["sheen", "jeem", "ra"],
    "قمر": ["gaaf", "meem", "ra"],
    "نجم": ["nun", "jeem", "meem"],
    "سمك": ["seen", "meem", "kaaf"],
    "ظبي": ["dha", "bb", "ya"],
    "نهر": ["nun", "ha", "ra"],
}

WORDS_HARD = {
    "كتاب": ["kaaf", "taa", "aleff", "bb"],
    "قلم": ["gaaf", "laam", "meem"],
    "شمس": ["sheen", "meem", "seen"],
    "مدرس": ["meem", "dal", "ra", "seen"],
    "بيت": ["bb", "ya", "taa"],
    "قلب": ["gaaf", "laam", "bb"],
    "ماء": ["meem", "aleff"],
    "سماء": ["seen", "meem", "aleff"],
    "كرسي": ["kaaf", "ra", "seen", "ya"],
    "قطار": ["gaaf", "ta", "aleff", "ra"],
    "نافذة": ["nun", "aleff", "fa", "thal", "toot"],
    "مفتاح": ["meem", "fa", "taa", "aleff", "haa"],
}

WORDS_ALL = {**WORDS_EASY, **WORDS_HARD}

DIFFICULTY_MAP = {
    "سهل (3 أحرف)": WORDS_EASY,
    "صعب (4+ أحرف)": WORDS_HARD,
    "الكل": WORDS_ALL,
}


@st.cache_resource
def load_model():
    if MODEL_PATH is None:
        return None, None, None
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint.get("class_names", list(ARABIC_LETTERS.keys()))
    num_classes = checkpoint.get("num_classes", len(class_names))
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    try:
        model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError:
        model.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model, class_names, num_classes


eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=config.NORMALIZATION_MEAN, std=config.NORMALIZATION_STD),
])


def convert_to_arasl_style(pil_image):
    # ArASL training images are grayscale-as-RGB; bridge the domain gap with CLAHE.
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


def predict_image(pil_image, model, class_names):
    tensor = eval_transform(convert_to_arasl_style(pil_image)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)
    top_confs, top_idx = torch.topk(probs, k=min(3, probs.shape[1]), dim=1)
    predicted = class_names[top_idx[0][0].item()]
    confidence = top_confs[0][0].item() * 100
    top3 = [(class_names[top_idx[0][i].item()], top_confs[0][i].item() * 100)
            for i in range(top_idx.shape[1])]
    return predicted, confidence, top3


def detect_hand_roi(frame_bgr, detector, padding=25):
    h, w = frame_bgr.shape[:2]
    results = detector.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not results.multi_hand_landmarks:
        return None, None, None

    lm = results.multi_hand_landmarks[0]
    xs = [p.x * w for p in lm.landmark]
    ys = [p.y * h for p in lm.landmark]

    cx = (int(min(xs)) + int(max(xs))) // 2
    cy = (int(min(ys)) + int(max(ys))) // 2
    half = max(int(max(xs)) - int(min(xs)), int(max(ys)) - int(min(ys))) // 2 + padding + 5
    x1, y1 = max(cx - half, 0), max(cy - half, 0)
    x2, y2 = min(cx + half, w), min(cy + half, h)

    crop = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None, None

    ch, cw = crop.shape[:2]
    if ch != cw:
        t = max(ch, cw)
        pt, pb = (t - ch) // 2, t - ch - (t - ch) // 2
        pl, pr = (t - cw) // 2, t - cw - (t - cw) // 2
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)

    return Image.fromarray(crop), (x1, y1, x2, y2), lm


def blur_background(frame_bgr, lm, ksize=BLUR_KSIZE):
    h, w = frame_bgr.shape[:2]
    pts = np.array([[int(p.x * w), int(p.y * h)] for p in lm.landmark], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    mask_f = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), 0) / 255.0
    mask_3 = np.stack([mask_f] * 3, axis=-1)
    blurred = cv2.GaussianBlur(frame_bgr, (ksize, ksize), 0)
    return (frame_bgr * mask_3 + blurred * (1 - mask_3)).astype(np.uint8)


class SignLanguageProcessor(VideoProcessorBase):
    def __init__(self):
        self.prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)
        self.confidence_buffer = deque(maxlen=SMOOTHING_WINDOW)
        self.smoothed_prediction = None
        self.smoothed_confidence = 0.0
        self.hand_detected = False
        self.top3 = []
        self.model = None
        self.class_names = None
        self.hands = _HandsDetector(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self._frame_n = 0
        self._last_roi = self._last_bbox = self._last_lm = None

    def __del__(self):
        try:
            self.hands.close()
        except Exception:
            pass

    def get_smoothed_prediction(self):
        if len(self.prediction_buffer) < MIN_VOTES:
            return None, 0.0
        counter = Counter(self.prediction_buffer)
        label, count = counter.most_common(1)[0]
        if count < MIN_VOTES:
            return None, 0.0
        confs = [c for p, c in zip(self.prediction_buffer, self.confidence_buffer) if p == label]
        return label, float(np.mean(confs)) if confs else 0.0

    def reset_buffers(self):
        self.prediction_buffer.clear()
        self.confidence_buffer.clear()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.model is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        self._frame_n += 1
        if self._frame_n % INFER_EVERY == 0:
            self._last_roi, self._last_bbox, self._last_lm = detect_hand_roi(img, self.hands)

        roi, bbox, lm = self._last_roi, self._last_bbox, self._last_lm

        if roi is not None:
            self.hand_detected = True
            img = blur_background(img, lm)
            if self._frame_n % INFER_EVERY == 0:
                try:
                    pred, conf, top3 = predict_image(roi, self.model, self.class_names)
                    self.top3 = top3
                    if conf >= MIN_FRAME_CONF:
                        self.prediction_buffer.append(pred)
                        self.confidence_buffer.append(conf)
                except (RuntimeError, ValueError, TypeError) as e:
                    print(f"[ArSignTutor] Prediction error: {e}")
                    self.reset_buffers()
            x1, y1, x2, y2 = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        else:
            self.hand_detected = False
            self.reset_buffers()

        self.smoothed_prediction, self.smoothed_confidence = self.get_smoothed_prediction()

        label = (f"{self.smoothed_prediction} ({self.smoothed_confidence:.1f}%)"
                 if self.smoothed_prediction else "جارٍ التثبيت...")
        color = (255, 255, 0) if self.smoothed_prediction else (200, 200, 200)
        cv2.putText(img, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def init_state():
    defaults = {
        "difficulty": "سهل (3 أحرف)",
        "selected_word": None,
        "current_index": 0,
        "completed": False,
        "score": 0,
        "streak": 0,
        "best_streak": 0,
        "words_completed": 0,
        "total_correct": 0,
        "total_wrong": 0,
        "last_correct_time": 0.0,
        "last_wrong_time": 0.0,
        "last_feedback": None,
        "auto_advance": True,
        "balloons_shown": False,
        "word_start_time": time.time(),
        "best_time": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    word_pool = DIFFICULTY_MAP[st.session_state.difficulty]
    if st.session_state.selected_word not in word_pool:
        st.session_state.selected_word = random.choice(list(word_pool.keys()))


def reset_word():
    st.session_state.current_index = 0
    st.session_state.completed = False
    st.session_state.last_correct_time = 0.0
    st.session_state.last_wrong_time = 0.0
    st.session_state.last_feedback = None
    st.session_state.balloons_shown = False
    st.session_state.word_start_time = time.time()


def new_word():
    word_pool = DIFFICULTY_MAP[st.session_state.difficulty]
    st.session_state.selected_word = random.choice(list(word_pool.keys()))
    reset_word()


def on_correct(target_letters, processor=None):
    bonus = st.session_state.streak * STREAK_BONUS
    st.session_state.score += POINTS_PER_LETTER + bonus
    st.session_state.streak += 1
    st.session_state.best_streak = max(st.session_state.best_streak, st.session_state.streak)
    st.session_state.total_correct += 1
    st.session_state.current_index += 1
    st.session_state.last_correct_time = time.time()

    if st.session_state.current_index >= len(target_letters):
        st.session_state.completed = True
        st.session_state.words_completed += 1
        elapsed = time.time() - st.session_state.word_start_time
        if st.session_state.best_time is None or elapsed < st.session_state.best_time:
            st.session_state.best_time = elapsed

    msg = f"✅ صحيح! +{POINTS_PER_LETTER} نقطة"
    if bonus > 0:
        msg += f" (+{bonus} مكافأة تتابع)"
    st.session_state.last_feedback = ("success", msg)
    if processor:
        processor.reset_buffers()


def on_wrong(pred, conf, current_target, processor=None):
    st.session_state.streak = 0
    st.session_state.total_wrong += 1
    st.session_state.last_wrong_time = time.time()
    st.session_state.last_feedback = (
        "error",
        f"❌ خطأ. توقع: **{to_arabic(pred)}** ({conf:.1f}%) | المطلوب: **{to_arabic(current_target)}**",
    )
    if processor:
        processor.reset_buffers()


# ── Page setup ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ArSignTutor",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
div[data-testid="stMetricValue"] { font-size: 26px; }
</style>
""", unsafe_allow_html=True)

if MODEL_PATH is None:
    st.error("لم يُعثر على ملف الموديل. ضع الملف في نفس مجلد التطبيق.")
    st.stop()

model, class_names, num_classes = load_model()

# ── Header ───────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center; padding:16px 0 8px;'>
  <span style='font-size:48px;'>🤟</span>
  <h1 style='margin:4px 0 2px; font-size:36px;'>ArSignTutor</h1>
  <p style='color:#888; font-size:14px;'>نظام تعلّم لغة الإشارة العربية | MobileNetV2 + MediaPipe</p>
</div>
""", unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("الإحصائيات")

    init_state()

    total_attempts = st.session_state.total_correct + st.session_state.total_wrong
    accuracy = (st.session_state.total_correct / total_attempts * 100) if total_attempts > 0 else 0.0

    c1, c2 = st.columns(2)
    c1.metric("النقاط", st.session_state.score)
    c2.metric("التتابع", st.session_state.streak)

    c3, c4 = st.columns(2)
    c3.metric("أفضل تتابع", st.session_state.best_streak)
    c4.metric("كلمات مكتملة", st.session_state.words_completed)

    st.metric("الدقة", f"{accuracy:.1f}%")

    if st.session_state.best_time is not None:
        st.metric("أسرع كلمة", f"{st.session_state.best_time:.1f}s")

    st.divider()

    if st.button("إعادة تعيين الإحصائيات", use_container_width=True):
        for k in ["score", "streak", "best_streak", "words_completed",
                  "total_correct", "total_wrong", "best_time"]:
            st.session_state[k] = 0 if k != "best_time" else None
        st.rerun()

    st.divider()
    st.caption(
        "نظام تفاعلي لتعلّم لغة الإشارة العربية.\n"
        "دقة التعرف: 99.53% على مجموعة اختبار ArASL.\n"
        "جامعة بهشه شهير — قسم الذكاء الاصطناعي."
    )

# ── Difficulty selector ───────────────────────────────────────────────────

col_diff, col_new = st.columns([3, 1])
with col_diff:
    chosen = st.radio(
        "مستوى الصعوبة",
        list(DIFFICULTY_MAP.keys()),
        index=list(DIFFICULTY_MAP.keys()).index(st.session_state.difficulty),
        horizontal=True,
        label_visibility="collapsed",
    )
    if chosen != st.session_state.difficulty:
        st.session_state.difficulty = chosen
        new_word()
        st.rerun()

with col_new:
    if st.button("🔄 كلمة جديدة", use_container_width=True, type="primary"):
        new_word()
        st.rerun()

# ── Ensure a word is selected ─────────────────────────────────────────────

word_pool = DIFFICULTY_MAP[st.session_state.difficulty]
if st.session_state.selected_word not in word_pool:
    new_word()
    st.rerun()

selected_word = st.session_state.selected_word
target_letters = word_pool[selected_word]
idx = st.session_state.current_index

# ── Word banner ───────────────────────────────────────────────────────────

elapsed = time.time() - st.session_state.word_start_time
st.markdown(
    f"<div style='text-align:center; padding:22px 30px; "
    f"background:linear-gradient(135deg,#2d1b69,#1f4e79); "
    f"border-radius:16px; color:white; direction:rtl;'>"
    f"<div style='font-size:13px; opacity:0.7; margin-bottom:4px;'>"
    f"هجّي هذه الكلمة بالإشارة حرفاً حرفاً</div>"
    f"<div style='font-size:80px; font-weight:bold; letter-spacing:10px;'>"
    f"{selected_word}</div>"
    f"<div style='font-size:13px; opacity:0.6; margin-top:6px;'>"
    f"الوقت: {elapsed:.0f}s</div>"
    f"</div>",
    unsafe_allow_html=True,
)

st.write("")

# ── Letter boxes ──────────────────────────────────────────────────────────

boxes = "<div style='display:flex; gap:10px; flex-wrap:wrap; justify-content:center; direction:rtl;'>"
for i, letter in enumerate(target_letters):
    ch = to_arabic(letter)
    if i < idx:
        bg, border, tc, badge = "#145214", "#27ae60", "#fff", "✅"
    elif i == idx and not st.session_state.completed:
        bg, border, tc, badge = "#1f4e79", "#3daee9", "#fff", "👇"
    else:
        bg, border, tc, badge = "#2a2a2a", "#555", "#888", ""
    boxes += (
        f"<div style='text-align:center; padding:10px 14px; background:{bg}; "
        f"border:3px solid {border}; border-radius:12px; min-width:58px;'>"
        f"<div style='font-size:38px; font-weight:bold; color:{tc};'>{ch}</div>"
        f"<div style='font-size:11px; color:#aaa;'>{letter}</div>"
        f"<div style='font-size:15px;'>{badge}</div></div>"
    )
boxes += "</div>"
st.markdown(boxes, unsafe_allow_html=True)

st.progress(idx / len(target_letters), text=f"التقدم: {idx} / {len(target_letters)} حرف")
st.divider()

# ── Completed ─────────────────────────────────────────────────────────────

if st.session_state.completed:
    total_time = time.time() - st.session_state.word_start_time
    st.markdown(
        f"<div style='text-align:center; padding:30px; "
        f"background:linear-gradient(135deg,#145214,#1e7e1e); "
        f"border-radius:16px; color:white; direction:rtl;'>"
        f"🎉 أحسنت! أتممت كلمة <b>{selected_word}</b> في {total_time:.1f} ثانية!</div>",
        unsafe_allow_html=True,
    )
    if not st.session_state.balloons_shown:
        st.balloons()
        st.session_state.balloons_shown = True
    st.write("")
    if st.button("ابدأ كلمة جديدة", type="primary", use_container_width=True):
        new_word()
        st.rerun()

# ── Active signing ────────────────────────────────────────────────────────

else:
    current_target = target_letters[idx]
    current_arabic = to_arabic(current_target)
    next_arabic = to_arabic(target_letters[idx + 1]) if idx + 1 < len(target_letters) else ""

    # Word-being-built display
    built_html = "<div style='direction:rtl; display:flex; align-items:center; gap:6px; margin-bottom:16px;'>"
    if idx > 0:
        built = "".join(to_arabic(target_letters[i]) for i in range(idx))
        built_html += f"<span style='font-size:36px; color:#27ae60; font-weight:bold;'>{built}</span>"
    built_html += (
        "<span style='font-size:36px; color:#3daee9; font-weight:bold; "
        "border-bottom:4px solid #3daee9; padding:0 4px; min-width:32px; "
        "display:inline-block; text-align:center;'>_</span>"
    )
    for i in range(idx + 1, len(target_letters)):
        built_html += f"<span style='font-size:36px; color:#555; font-weight:bold;'>{to_arabic(target_letters[i])}</span>"
    built_html += "</div>"
    st.markdown(built_html, unsafe_allow_html=True)

    col_card, col_cam, col_status = st.columns([1, 2, 1])

    with col_card:
        st.markdown(
            f"<div style='text-align:center; padding:24px 16px; "
            f"background:linear-gradient(160deg,#1f4e79,#2980b9); "
            f"border-radius:16px; color:white;'>"
            f"<div style='font-size:13px; opacity:.8;'>اكتب هذا الحرف بالإشارة</div>"
            f"<div style='font-size:110px; font-weight:bold; line-height:1.1;'>{current_arabic}</div>"
            f"<div style='font-size:14px; opacity:.65;'>({current_target})</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if next_arabic:
            st.markdown(
                f"<div style='text-align:center; margin-top:10px; padding:10px; "
                f"background:#1a1a2e; border-radius:10px;'>"
                f"<div style='font-size:11px; color:#888;'>الحرف التالي</div>"
                f"<div style='font-size:32px; color:#aaa; font-weight:bold;'>{next_arabic}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col_cam:
        ctx = webrtc_streamer(
            key="tutor",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            video_processor_factory=SignLanguageProcessor,
            media_stream_constraints={"video": {"width": {"ideal": 480}, "height": {"ideal": 360}}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor is not None:
            ctx.video_processor.model = model
            ctx.video_processor.class_names = class_names

    with col_status:
        st.markdown("#### الحالة")
        if ctx.video_processor is not None:
            hand_ok = ctx.video_processor.hand_detected
            pred = ctx.video_processor.smoothed_prediction
            conf = ctx.video_processor.smoothed_confidence

            st.success("✋ يد مكتشفة") if hand_ok else st.error("❌ لا يد")

            if pred is not None:
                is_match = pred == current_target
                st.markdown(
                    f"<div style='text-align:center; padding:16px; "
                    f"background:{'#145214' if is_match else '#5c1414'}; "
                    f"border-radius:12px; color:white; margin:8px 0;'>"
                    f"<div style='font-size:12px; opacity:.8;'>تقرأ:</div>"
                    f"<div style='font-size:52px; font-weight:bold;'>{to_arabic(pred)}</div>"
                    f"<div style='font-size:14px;'>{'✅' if is_match else '❌'} {conf:.1f}%</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                top3 = getattr(ctx.video_processor, "top3", [])
                if top3:
                    st.caption("أعلى 3 احتمالات:")
                    for rl, rc in top3:
                        mark = "🟢" if rl == current_target else "⚪"
                        st.caption(f"{mark} {to_arabic(rl)} — {rc:.1f}%")
            else:
                st.info("⏳ جارٍ التثبيت...")
        else:
            st.warning("📷 اضغط START")

    if st.session_state.last_feedback:
        kind, msg = st.session_state.last_feedback
        (st.success if kind == "success" else st.error)(msg)

    now = time.time()
    in_correct_cd = now - st.session_state.last_correct_time < CORRECT_COOLDOWN
    in_wrong_cd = now - st.session_state.last_wrong_time < WRONG_COOLDOWN

    if st.session_state.auto_advance and ctx.video_processor is not None and not (in_correct_cd or in_wrong_cd):
        pred = ctx.video_processor.smoothed_prediction
        conf = ctx.video_processor.smoothed_confidence
        if pred is not None:
            if pred == current_target and conf >= CONF_THRESHOLD:
                on_correct(target_letters, ctx.video_processor)
                st.rerun()
            elif pred != current_target and conf >= WRONG_CONF_THRESHOLD:
                on_wrong(pred, conf, current_target, ctx.video_processor)
                st.rerun()

    if in_correct_cd:
        st.info(f"⏳ استعد للحرف التالي... ({CORRECT_COOLDOWN - (now - st.session_state.last_correct_time):.1f}s)")
    elif in_wrong_cd:
        st.warning(f"⚠️ إشارة خاطئة، حاول مجدداً... ({WRONG_COOLDOWN - (now - st.session_state.last_wrong_time):.1f}s)")

    col_check, col_skip, col_toggle = st.columns(3)
    with col_check:
        if st.button("✋ تحقق يدوياً", use_container_width=True):
            if ctx.video_processor is None:
                st.warning("شغّل الكاميرا أولاً")
            else:
                pred = ctx.video_processor.smoothed_prediction
                conf = ctx.video_processor.smoothed_confidence
                if pred is None:
                    st.warning("لا يزال يستقر...")
                elif conf < CONF_THRESHOLD:
                    st.warning(f"ثقة منخفضة ({conf:.1f}%)")
                elif pred == current_target:
                    on_correct(target_letters, ctx.video_processor)
                    st.rerun()
                else:
                    on_wrong(pred, conf, current_target, ctx.video_processor)
                    st.rerun()
    with col_skip:
        if st.button("⏭️ تخطَّ الحرف", use_container_width=True):
            st.session_state.current_index += 1
            st.session_state.streak = 0
            st.session_state.last_correct_time = time.time()
            st.session_state.last_feedback = ("error", f"⏭️ تم تخطي الحرف {to_arabic(current_target)}")
            if st.session_state.current_index >= len(target_letters):
                st.session_state.completed = True
                st.session_state.words_completed += 1
            st.rerun()
    with col_toggle:
        st.session_state.auto_advance = st.toggle("تقدم تلقائي", value=st.session_state.auto_advance)

    if st.session_state.auto_advance and ctx.video_processor is not None:
        st.rerun()

st.divider()
st.caption("🤟 ArSignTutor | لغة الإشارة العربية | MobileNetV2 + MediaPipe | جامعة بهشه شهير © 2026")
