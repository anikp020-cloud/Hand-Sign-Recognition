# collect_v2.py
import cv2, csv, os, time
import mediapipe as mp
from collections import Counter
import numpy as np

LABEL_KEYS = {'a':'A','A':'A','b':'B','B':'B','n':'NONE','N':'NONE'}
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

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
    return feats

def get_handedness(res, idx):
    try:
        return res.multi_handedness[idx].classification[0].label
    except Exception:
        return "Right"

writers, files = {}, {}
for lbl in set(LABEL_KEYS.values()):
    path = os.path.join(DATA_DIR, f"{lbl}.csv")
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["label"] + [f"f{i}" for i in range(63)])
    writers[lbl], files[lbl] = w, f

counts = Counter()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while True:
        ok, frame = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)
        rgb.flags.writeable = True

        msg = "No hand"
        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            side = get_handedness(res, 0)
            mp_draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
            msg = f"Hand OK ({side})"

        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'):
            break
        if k != 255:
            ch = chr(k)
            if ch in LABEL_KEYS:
                lbl = LABEL_KEYS[ch]
                if lbl == "NONE" and not res.multi_hand_landmarks:
                    feats = [0.0]*63
                elif res.multi_hand_landmarks:
                    feats = hand_features(res.multi_hand_landmarks[0], get_handedness(res,0))
                else:
                    msg = "No hand; not saved"
                    cv2.putText(frame, msg, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                    cv2.imshow("Collect v2", frame)
                    continue
                writers[lbl].writerow([lbl] + feats)
                counts[lbl] += 1
                msg = f"Saved {lbl}"

        cv2.putText(frame, msg, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, "  ".join(f"{k}:{counts[k]}" for k in sorted(counts)), (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        cv2.putText(frame, "Press A/B/N to save; Q to quit", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("Collect v2", frame)

cap.release()
cv2.destroyAllWindows()
for f in files.values(): f.close()
print("Done. Saved to 'data/'")
