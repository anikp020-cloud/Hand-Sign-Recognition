# infer_v2.py
import cv2, joblib, numpy as np
import mediapipe as mp
from collections import deque

clf = joblib.load("models/sign_svm.joblib")
le  = joblib.load("models/labels.joblib")

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

THRESH = 0.75
SMOOTH_N = 10

def hand_features(hand_landmarks, handedness_label="Right"):
    pts = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
    wx, wy, wz = pts[0]
    pts = [(x - wx, y - wy, z - wz) for (x, y, z) in pts]
    if handedness_label.lower().startswith("left"):
        pts = [(-x, y, z) for (x, y, z) in pts]
    import numpy as np
    palm = np.linalg.norm(np.array(pts[9][:2]) - np.array((0.0, 0.0))) + 1e-6
    pts = [(x / palm, y / palm, z / palm) for (x, y, z) in pts]
    feats = []
    for x, y, z in pts:
        feats += [x, y, z]
    return np.array(feats, dtype=np.float32).reshape(1,-1)

def get_handedness(res, idx):
    try:
        return res.multi_handedness[idx].classification[0].label
    except Exception:
        return "Right"

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
hist = deque(maxlen=SMOOTH_N)

with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while True:
        ok, frame = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)
        rgb.flags.writeable = True

        label_text = "No hand"
        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            side = get_handedness(res, 0)
            mp_draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

            x = hand_features(hand, side)
            probs = clf.predict_proba(x)[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])

            if conf >= THRESH:
                pred = le.inverse_transform([idx])[0]
            else:
                pred = "NONE"

            hist.append(pred)
            stable = max(set(hist), key=hist.count)
            label_text = f"{stable} ({conf:.2f})"

        cv2.putText(frame, label_text, (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.imshow("Sign Classifier v2", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'): break

cap.release()
cv2.destroyAllWindows()
