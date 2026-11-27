"""
Real-Time Sign Language Detection + Emotion Tracker  (final)
-------------------------------------------------------------
- Hand landmarks  : MediaPipe HandLandmarker (21 points, Tasks API)
- Sign recognition: finger-state rules on landmarks (no dataset needed)
- Emotion tracking: DeepFace in a background thread (no video lag)

Fixes in this version:
  * No more repeated words (sign only re-added after hand is gone ~0.4s)
  * Emotion: smoothing, neutral boost, min confidence, must be stable
  * Emotion panel = rolling last 10 seconds (reacts to how you look NOW)
  * Emotion paused while your hand covers your face
  * Signs ignored while hand is on the face (avoids false OK / HELLO)
  * Stricter finger rules (curled fingers, thumbs-up, CALL ME, OK)

Keys:  q = quit   c = clear sentence   s = save screenshot
If emotion fails to load:  pip install tf-keras
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # fixes Keras 3 vs DeepFace clash
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import math
import threading
import time
import traceback
import urllib.request
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from deepface import DeepFace

# ------------------------------------------------------------ settings
SUBMIT_EVERY_N_FRAMES = 4     # how often a face crop goes to the emotion thread
HOLD_FRAMES_TO_ACCEPT = 15    # frames a sign must be steady to enter sentence
GONE_FRAMES_TO_REARM = 10     # frames with no sign before same sign can repeat
HAND_ON_FACE_RATIO = 0.35     # hand-box fraction inside face box = "hand on face"

EMO_SMOOTH_N = 5              # average the last N predictions
EMO_MIN_CONF = 45             # below this % -> show NEUTRAL
EMO_NEUTRAL_BOOST = 1.3       # DeepFace under-rates neutral; compensate
EMO_STABLE_N = 3              # new emotion must win N predictions in a row
EMO_WINDOW_SEC = 10           # panel shows only the last N seconds

EMOTION_COLORS = {            # BGR
    "happy": (0, 220, 0), "sad": (255, 120, 0), "angry": (0, 0, 255),
    "surprise": (0, 220, 255), "fear": (200, 0, 200),
    "disgust": (0, 140, 80), "neutral": (200, 200, 200),
}

# finger order: [thumb, index, middle, ring, pinky]  (1 = extended)
SIGNS = {
    (1, 1, 1, 1, 1): "HELLO",
    (0, 0, 0, 0, 0): "YES",
    (1, 0, 0, 0, 0): "GOOD",
    (0, 1, 1, 0, 0): "PEACE",
    (1, 1, 0, 0, 1): "I LOVE YOU",
    (1, 0, 0, 0, 1): "CALL ME",
    (0, 1, 0, 0, 0): "ONE / LOOK",
    (0, 1, 1, 1, 0): "THREE",
    (0, 1, 1, 1, 1): "FOUR",
    (1, 1, 0, 0, 0): "L / WAIT",
    (0, 0, 0, 0, 1): "ME / SMALL",
    (0, 0, 1, 0, 0): "BAD",
}

# ------------------------------------------------------------ model setup
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):          # one-time download (~7 MB)
    print("Downloading hand model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
)
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS


def load_face_cascade():
    name = "haarcascade_frontalface_default.xml"
    local = os.path.join(HERE, name)
    candidates = []
    data = getattr(cv2, "data", None)
    if data is not None:                       # OpenCV 4.x bundles it
        candidates.append(os.path.join(data.haarcascades, name))
    candidates.append(local)
    for path in candidates:
        if os.path.exists(path):
            c = cv2.CascadeClassifier(path)
            if not c.empty():
                return c
    print("Downloading face cascade...")        # OpenCV 5 doesn't ship it
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + name, local)
    c = cv2.CascadeClassifier(local)
    if c.empty():
        raise RuntimeError("Could not load face cascade: " + local)
    return c


face_cascade = load_face_cascade()


# ---------------------------------------------------------- emotion thread
class EmotionWorker:
    """Runs DeepFace in the background so the video never freezes."""

    def __init__(self):
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        self.latest = None
        self.emotion, self.conf = "neutral", 0.0
        self.total = Counter()                    # whole-session totals
        self.window = deque()                     # (time, emotion) rolling window
        self.history = deque(maxlen=EMO_SMOOTH_N)
        self.pending, self.pending_n = None, 0
        self.ready, self.running = False, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, crop):
        with self.lock:
            self.latest = crop

    def window_counts(self):
        cutoff = time.time() - EMO_WINDOW_SEC
        with self.wlock:
            while self.window and self.window[0][0] < cutoff:
                self.window.popleft()
            return Counter(e for _, e in self.window)

    @staticmethod
    def _analyze(img):
        res = DeepFace.analyze(img, actions=["emotion"], detector_backend="skip",
                               enforce_detection=False, silent=True)
        return dict((res[0] if isinstance(res, list) else res)["emotion"])

    def _update(self, probs):
        probs["neutral"] = probs.get("neutral", 0) * EMO_NEUTRAL_BOOST
        s = sum(probs.values()) or 1
        probs = {k: v * 100.0 / s for k, v in probs.items()}
        self.history.append(probs)
        avg = {k: sum(h[k] for h in self.history) / len(self.history) for k in probs}
        top = max(avg, key=avg.get)
        candidate = top if avg[top] >= EMO_MIN_CONF else "neutral"

        if candidate == self.emotion:
            self.pending, self.pending_n = None, 0
        else:                                     # must win several times in a row
            if candidate == self.pending:
                self.pending_n += 1
            else:
                self.pending, self.pending_n = candidate, 1
            if self.pending_n >= EMO_STABLE_N:
                self.emotion = candidate
                self.pending, self.pending_n = None, 0
        self.conf = avg.get(self.emotion, 0.0)
        self.total[self.emotion] += 1
        with self.wlock:
            self.window.append((time.time(), self.emotion))

    def _run(self):
        try:                                      # warm-up: surfaces errors immediately
            self._analyze(np.zeros((224, 224, 3), dtype="uint8"))
            self.ready = True
            print("Emotion model loaded OK")
        except Exception:
            print("EMOTION MODEL FAILED TO LOAD:\n", traceback.format_exc())
            return
        while self.running:
            with self.lock:
                crop, self.latest = self.latest, None
            if crop is None:
                time.sleep(0.01)
                continue
            try:
                self._update(self._analyze(crop))
            except Exception:
                print("Emotion error:", traceback.format_exc()[-400:])


# ------------------------------------------------------------- hand logic
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def angle(a, b, c):
    """Angle (degrees) at point b between a-b and c-b, in 3D."""
    v1 = (a.x - b.x, a.y - b.y, a.z - b.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)
    dot = sum(p * q for p, q in zip(v1, v2))
    n = math.sqrt(sum(p * p for p in v1)) * math.sqrt(sum(q * q for q in v2)) + 1e-9
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / n))))


def fingers_up(lm):
    """[thumb, index, middle, ring, pinky] -> 1 if extended. Works at any rotation."""
    palm = dist(lm[0], lm[9]) + 1e-6
    thumb = 1 if (dist(lm[4], lm[5]) > 0.6 * palm
                  and dist(lm[4], lm[17]) > dist(lm[3], lm[17])
                  and angle(lm[2], lm[3], lm[4]) > 150) else 0
    f = [thumb]
    # other fingers: straight AND tip farther from wrist than the middle joint
    for mcp, pip, tip in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        straight = angle(lm[mcp], lm[pip], lm[tip]) > 150
        reaching = dist(lm[0], lm[tip]) > 1.1 * dist(lm[0], lm[pip])
        f.append(1 if (straight and reaching) else 0)
    return f


def classify_sign(lm):
    f = fingers_up(lm)
    palm = dist(lm[0], lm[9]) + 1e-6
    # OK sign: thumb tip touches index tip, other three fingers up
    if dist(lm[4], lm[8]) < 0.35 * palm and f[2] and f[3] and f[4]:
        return "OK", f
    sign = SIGNS.get(tuple(f))
    # CALL ME: thumb and pinky must be clearly spread apart
    if sign == "CALL ME" and dist(lm[4], lm[20]) < 1.3 * palm:
        return None, f
    # GOOD (thumbs-up): thumb must point upward and fingers must be curled
    if sign == "GOOD" and not (lm[4].y < lm[3].y < lm[2].y):
        return None, f
    return sign, f


def hand_face_overlap(lm, face_box, w, h):
    """Fraction of the hand's bounding box that lies inside the face box."""
    if face_box is None:
        return 0.0
    xs = [p.x * w for p in lm]
    ys = [p.y * h for p in lm]
    hx0, hx1, hy0, hy1 = min(xs), max(xs), min(ys), max(ys)
    fx, fy, fw, fh = face_box
    ix = max(0, min(hx1, fx + fw) - max(hx0, fx))
    iy = max(0, min(hy1, fy + fh) - max(hy0, fy))
    area = max(1.0, (hx1 - hx0) * (hy1 - hy0))
    return (ix * iy) / area


# -------------------------------------------------------------- drawing
def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw_hand(img, lm):
    h, w = img.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for c in HAND_CONNECTIONS:
        cv2.line(img, pts[c.start], pts[c.end], (255, 255, 255), 2)
    for pt in pts:
        cv2.circle(img, pt, 4, (0, 0, 255), -1)


def draw_emotion_panel(img, counts):
    total = sum(counts.values()) or 1
    x0, y0 = img.shape[1] - 220, 60
    overlay = img.copy()
    cv2.rectangle(overlay, (x0 - 10, y0 - 30), (img.shape[1] - 10, y0 + 7 * 28 + 5), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    put_text(img, f"Emotion (last {EMO_WINDOW_SEC}s)", (x0, y0 - 8), 0.55, (255, 255, 255), 1)
    for i, emo in enumerate(EMOTION_COLORS):
        y = y0 + 15 + i * 28
        pct = counts.get(emo, 0) / total
        cv2.rectangle(img, (x0, y), (x0 + int(120 * pct), y + 14), EMOTION_COLORS[emo], -1)
        cv2.rectangle(img, (x0, y), (x0 + 120, y + 14), (120, 120, 120), 1)
        put_text(img, f"{emo[:5]} {int(pct * 100)}%", (x0 + 128, y + 13), 0.45, (255, 255, 255), 1)


# ------------------------------------------------------------------ main
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        raise RuntimeError("Webcam not found. Try VideoCapture(1) or close other apps using the camera.")

    emo_worker = EmotionWorker()
    face_box = None
    sign_buffer = deque(maxlen=HOLD_FRAMES_TO_ACCEPT)
    sentence, last_added, gone_frames = [], None, 0
    log_rows = []
    frame_i, prev_t = 0, time.time()
    start_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)          # mirror view
        h, w = frame.shape[:2]
        frame_i += 1

        # ---------- face box (every frame, OpenCV Haar) ----------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(90, 90))
        face_box = tuple(max(faces, key=lambda r: r[2] * r[3])) if len(faces) else None

        # ---------- hand / sign ----------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.time() - start_t) * 1000)
        result = landmarker.detect_for_video(mp_img, ts_ms)
        sign, near_face = None, False
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            draw_hand(frame, lm)
            sign, fstate = classify_sign(lm)
            near_face = hand_face_overlap(lm, face_box, w, h) > HAND_ON_FACE_RATIO
            put_text(frame, "Fingers T I M R P: " + " ".join(map(str, fstate)),
                     (10, h - 60), 0.6, (0, 255, 255), 1)

        # ---------- emotion (background thread; paused if hand covers face) ----------
        if face_box is not None and not near_face and frame_i % SUBMIT_EVERY_N_FRAMES == 0:
            x, y, bw, bh = face_box
            pad = int(0.1 * bw)
            crop = frame[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
            if crop.size:
                emo_worker.submit(crop.copy())
        emotion, emo_conf = emo_worker.emotion, emo_worker.conf

        # ---------- sentence builder ----------
        usable = None if near_face else sign        # ignore signs made on the face
        sign_buffer.append(usable)
        gone_frames = gone_frames + 1 if usable is None else 0
        if gone_frames >= GONE_FRAMES_TO_REARM:     # hand really left -> allow repeats
            last_added = None
        if (len(sign_buffer) == HOLD_FRAMES_TO_ACCEPT and usable
                and all(s == usable for s in sign_buffer) and usable != last_added):
            sentence.append(usable)
            last_added = usable
            log_rows.append([datetime.now().strftime("%H:%M:%S"), usable, emotion])

        # ---------- UI ----------
        if face_box:
            x, y, bw, bh = face_box
            col = EMOTION_COLORS.get(emotion, (255, 255, 255))
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
            put_text(frame, f"{emotion.upper()} {emo_conf:.0f}%", (x, max(25, y - 8)), 0.7, col)

        fps = 1 / (time.time() - prev_t + 1e-6)
        prev_t = time.time()
        put_text(frame, f"FPS: {fps:.0f}", (10, 25), 0.6, (0, 255, 255), 1)
        sign_txt = (sign if sign else "-") + ("  (hand on face)" if near_face and sign else "")
        put_text(frame, f"Sign: {sign_txt}", (10, 60), 0.9, (0, 165, 255) if near_face else (0, 255, 0))
        status = "" if emo_worker.ready else " (loading...)"
        put_text(frame, f"Emotion: {emotion.upper()} {emo_conf:.0f}%{status}", (10, 95), 0.8,
                 EMOTION_COLORS.get(emotion, (255, 255, 255)))
        draw_emotion_panel(frame, emo_worker.window_counts())

        cv2.rectangle(frame, (0, h - 50), (w, h), (30, 30, 30), -1)
        put_text(frame, "Sentence: " + " ".join(sentence[-4:]), (10, h - 17), 0.8, (255, 255, 255))

        cv2.imshow("Sign Language + Emotion Tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence.clear()
            last_added = None
        elif key == ord("s"):
            name = f"shot_{datetime.now().strftime('%H%M%S')}.png"
            cv2.imwrite(name, frame)
            print("saved", name)

    emo_worker.running = False
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

    with open("session_log.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time", "sign", "emotion_at_that_moment"])
        wr.writerows(log_rows)
    print("Emotion summary (whole session):", dict(emo_worker.total))
    print("Saved session_log.csv")


if __name__ == "__main__":
    main()
