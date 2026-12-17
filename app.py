"""
app.py
------
Flask web app that:
  - Streams the webcam feed with hand-landmark overlay (MJPEG).
  - Runs the trained model on each frame to predict an ISL sign.
  - Exposes the current prediction + confidence via a JSON endpoint.
  - Converts confirmed predictions to speech (gTTS) on request.

Run:
    python app.py
Then open http://localhost:5000
"""

import os
import io
import threading
import time
from collections import deque, Counter

import cv2
import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template, send_file, request
from gtts import gTTS

from utils.landmarks import make_hands_detector, process_frame

MODELS_DIR = "models"
CONFIDENCE_THRESHOLD = 0.70
STABILITY_WINDOW = 8      # frames to look at for a "stable" prediction
STABILITY_MIN_AGREE = 6   # how many of those frames must agree

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained artifacts (falls back to "not trained yet" mode gracefully)
# ---------------------------------------------------------------------------
model = None
scaler = None
label_encoder = None
model_load_error = None

try:
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
except Exception as e:  # noqa: BLE001
    model_load_error = str(e)


# ---------------------------------------------------------------------------
# Shared state between the capture thread and Flask request handlers
# ---------------------------------------------------------------------------
class RecognitionState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None            # JPEG bytes for streaming
        self.current_sign = None
        self.current_confidence = 0.0
        self.stable_sign = None             # confirmed after temporal smoothing
        self.recent_predictions = deque(maxlen=STABILITY_WINDOW)
        self.running = True


state = RecognitionState()


def capture_loop():
    cap = cv2.VideoCapture(0)
    hands_detector = make_hands_detector(max_num_hands=1)

    while state.running:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features, results = process_frame(rgb, hands_detector)

        predicted_label = None
        confidence = 0.0

        if features is not None and model is not None:
            x = scaler.transform(features.reshape(1, -1))
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(x)[0]
                idx = int(np.argmax(probs))
                confidence = float(probs[idx])
            else:
                idx = int(model.predict(x)[0])
                confidence = 1.0
            predicted_label = label_encoder.inverse_transform([idx])[0]

            # draw landmarks
            import mediapipe as mp
            mp_drawing = mp.solutions.drawing_utils
            mp_hands = mp.solutions.hands
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        with state.lock:
            state.current_sign = predicted_label
            state.current_confidence = confidence

            if predicted_label is not None and confidence >= CONFIDENCE_THRESHOLD:
                state.recent_predictions.append(predicted_label)
            else:
                state.recent_predictions.append(None)

            counts = Counter([p for p in state.recent_predictions if p])
            if counts:
                top_label, top_count = counts.most_common(1)[0]
                if top_count >= STABILITY_MIN_AGREE:
                    state.stable_sign = top_label

            label_text = predicted_label or "No hand detected"
            overlay = f"{label_text} ({confidence*100:.0f}%)" if predicted_label else label_text
            cv2.putText(frame, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            if state.stable_sign:
                cv2.putText(frame, f"Confirmed: {state.stable_sign}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            ok2, buffer = cv2.imencode(".jpg", frame)
            if ok2:
                state.latest_frame = buffer.tobytes()

    cap.release()
    hands_detector.close()


capture_thread = threading.Thread(target=capture_loop, daemon=True)
capture_thread.start()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", model_ready=model is not None,
                            model_error=model_load_error)


def mjpeg_generator():
    while True:
        with state.lock:
            frame = state.latest_frame
        if frame is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(),
                     mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/prediction")
def api_prediction():
    with state.lock:
        return jsonify({
            "sign": state.current_sign,
            "confidence": round(state.current_confidence, 3),
            "stable_sign": state.stable_sign,
            "model_ready": model is not None,
        })


@app.route("/api/reset_stable", methods=["POST"])
def api_reset_stable():
    with state.lock:
        state.stable_sign = None
        state.recent_predictions.clear()
    return jsonify({"ok": True})


@app.route("/api/speak", methods=["POST"])
def api_speak():
    text = (request.json or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return send_file(buf, mimetype="audio/mpeg", download_name="speech.mp3")


if __name__ == "__main__":
    app.run(debug=True, threaded=True, use_reloader=False)
