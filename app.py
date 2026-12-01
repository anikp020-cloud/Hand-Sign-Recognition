# app_pyqt.py
# PyQt5 GUI for Hand Sign Recognition (MediaPipe + scikit-learn)
# Run: python app_pyqt.py

import os, sys, time
from collections import deque
from typing import List

import numpy as np
import cv2
import joblib
import mediapipe as mp

from PyQt5 import QtCore, QtGui, QtWidgets

# ------------------ Config ------------------
MODEL_DIR   = "models"
MODEL_PATH  = os.path.join(MODEL_DIR, "sign_svm.joblib")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.joblib")
THR_PATH    = os.path.join(MODEL_DIR, "threshold.txt")
FEATURE_DIM = 63

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# ------------------ Utils -------------------
def get_handedness(mp_results, idx: int = 0) -> str:
    try:
        return mp_results.multi_handedness[idx].classification[0].label
    except Exception:
        return "Right"

def hand_features(hand_landmarks, handedness_label: str = "Right") -> List[float]:
    pts = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
    wx, wy, wz = pts[0]
    pts = [(x - wx, y - wy, z - wz) for (x, y, z) in pts]
    if str(handedness_label).lower().startswith("left"):
        pts = [(-x, y, z) for (x, y, z) in pts]
    palm = np.linalg.norm(np.array(pts[9][:2]) - np.array((0.0, 0.0))) + 1e-6
    pts  = [(x / palm, y / palm, z / palm) for (x, y, z) in pts]
    feats: List[float] = []
    for x, y, z in pts:
        feats.extend([float(x), float(y), float(z)])
    return feats

def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
        return None, None, 0.75
    clf = joblib.load(MODEL_PATH)
    le  = joblib.load(LABELS_PATH)
    thr = 0.75
    if os.path.exists(THR_PATH):
        try:
            thr = float(open(THR_PATH).read().strip())
        except Exception:
            pass
    return clf, le, thr

# --------------- Main Window ----------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hand Sign Recognition — PyQt")
        self.resize(1000, 680)

        # Central widget
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        layout = QtWidgets.QGridLayout(cw)

        # Video view
        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(800, 450)
        self.video_label.setStyleSheet("background-color: #111;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.video_label, 0, 0, 1, 3)

        # Prediction
        self.pred_label = QtWidgets.QLabel("Prediction: —")
        self.pred_label.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(self.pred_label, 1, 0, 1, 3)

        # Controls
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls, 2, 0, 1, 3)

        self.start_btn = QtWidgets.QPushButton("Start")
        self.stop_btn  = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)

        # Threshold slider
        controls.addSpacing(20)
        controls.addWidget(QtWidgets.QLabel("Confidence Threshold"))
        self.thr_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.thr_slider.setMinimum(50)   # 0.50
        self.thr_slider.setMaximum(95)   # 0.95
        self.thr_slider.setValue(75)     # default 0.75
        self.thr_slider.setTickInterval(1)
        self.thr_value = QtWidgets.QLabel("0.75")
        controls.addWidget(self.thr_slider)
        controls.addWidget(self.thr_value)

        # Smoothing slider
        controls.addSpacing(20)
        controls.addWidget(QtWidgets.QLabel("Smoothing (frames)"))
        self.smooth_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.smooth_slider.setMinimum(1)
        self.smooth_slider.setMaximum(30)
        self.smooth_slider.setValue(10)
        self.smooth_slider.setTickInterval(1)
        self.smooth_value = QtWidgets.QLabel("10")
        controls.addWidget(self.smooth_slider)
        controls.addWidget(self.smooth_value)

        # Status bar
        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Idle")

        # Model
        self.clf, self.le, thr_file = load_artifacts()
        if self.clf is None:
            QtWidgets.QMessageBox.warning(
                self, "Model not found",
                "Trained model not found in 'models/'.\nRun your training first.\n\nNeeded:\n- models/sign_svm.joblib\n- models/labels.joblib"
            )
        self.thr_slider.setValue(int((thr_file if thr_file else 0.75) * 100))
        self.thr_value.setText(f"{self.thr_slider.value()/100:.2f}")

        # Camera, timers, state
        self.cap = None
        self.running = False
        self.hist = deque(maxlen=self.smooth_slider.value())
        self.last_time = time.time()
        self.fps = 0.0

        # MediaPipe hands
        self.hands = mp_hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )

        # Timer for frame update
        self.timer = QtCore.QTimer()
        self.timer.setInterval(10)
        self.timer.timeout.connect(self.update_frame)

        # Signals
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.thr_slider.valueChanged.connect(self._on_thr_change)
        self.smooth_slider.valueChanged.connect(self._on_smooth_change)

    def _on_thr_change(self, _):
        self.thr_value.setText(f"{self.thr_slider.value()/100:.2f}")

    def _on_smooth_change(self, _):
        n = max(1, self.smooth_slider.value())
        # keep last n entries
        self.hist = deque(list(self.hist)[-n:], maxlen=n)
        self.smooth_value.setText(str(n))

    def start_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap or not self.cap.isOpened():
            QtWidgets.QMessageBox.critical(self, "Webcam error", "Cannot open camera 0.")
            return
        self.running = True
        self.timer.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.showMessage("Running…")
        self.last_time = time.time()

    def stop_camera(self):
        self.running = False
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status.showMessage("Stopped")
        if self.cap:
            self.cap.release()
            self.cap = None

    def closeEvent(self, event):
        self.stop_camera()
        self.hands.close()
        event.accept()

    def update_frame(self):
        if not self.running or self.clf is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.status.showMessage("Camera read failed")
            return

        # Predict
        label_text = "No hand"
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            side = get_handedness(res, 0)
            mp_draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

            x = np.array(hand_features(hand, side), dtype=np.float32).reshape(1, -1)
            probs = self.clf.predict_proba(x)[0]
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])

            thr = self.thr_slider.value() / 100.0
            pred = self.le.inverse_transform([idx])[0] if conf >= thr else "NONE"

            self.hist.append(pred)
            stable = max(set(self.hist), key=self.hist.count)
            label_text = f"{stable} ({conf:.2f})"

        # FPS
        now = time.time()
        self.fps = 1.0 / (now - self.last_time) if now > self.last_time else 0.0
        self.last_time = now

        # Overlay text
        cv2.putText(frame, label_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        cv2.putText(frame, f"TH:{self.thr_slider.value()/100:.2f}  FPS:{self.fps:.1f}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210,255,210), 2)

        # Convert to QImage
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(frame_rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        self.video_label.setPixmap(pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        self.pred_label.setText(f"Prediction: {label_text}")

# --------------- Entry point ----------------
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
