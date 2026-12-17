# SignBridge — AI-Powered ISL Communication System (MVP)

Real-time Indian Sign Language recognition using a webcam, MediaPipe hand
landmarks, a classical ML classifier, and text-to-speech output.

## Project structure

```
signbridge/
├── app.py                 # Flask app: live feed + recognition + TTS
├── data_collection.py     # Webcam script to build the training dataset
├── train_model.py         # Trains & compares RF / SVM / KNN / MLP
├── utils/
│   └── landmarks.py       # Shared MediaPipe feature extraction (train == inference)
├── templates/
│   └── index.html         # Web UI
├── static/
│   ├── style.css
│   └── script.js
├── data/
│   └── isl_dataset.csv    # Created by data_collection.py
├── models/                # Created by train_model.py
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── label_encoder.joblib
│   ├── metrics.json
│   └── confusion_matrix_*.png
└── requirements.txt
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You need a working webcam accessible to OpenCV (`cv2.VideoCapture(0)`).

## 2. Collect the dataset

Run once per participant. Aim for 5–10 participants total, ~300 samples
per sign each, per the project's data strategy.

```bash
python data_collection.py --participant p1
```

Controls while running:
- **SPACE** — start capturing the current sign
- **ESC** — skip to the next sign
- **Q** — quit entirely

Vary lighting, background, and hand distance/orientation between
participants and sessions so the model generalizes. To collect only
specific signs:

```bash
python data_collection.py --participant p1 --signs Hello Help Water
```

This appends to `data/isl_dataset.csv` (columns: `label, participant, x0..z20`).

## 3. Train and compare models

```bash
python train_model.py
```

This trains **Random Forest, SVM, KNN, and MLP**, evaluates each on a
held-out test set (accuracy, precision, recall, F1, confusion matrix),
picks the best by F1 score, and saves it to `models/best_model.joblib`
along with the scaler, label encoder, and a `metrics.json` summary.

## 4. Run the live app

```bash
python app.py
```

Open **http://localhost:5000**. You'll see:
- Live webcam feed with hand-landmark overlay
- Real-time predicted sign + confidence bar
- A "confirmed sign" once the prediction is stable across several frames
  (reduces flicker/false positives)
- A **Speak** button that generates and plays audio via gTTS

## How recognition works (pipeline)

```
Webcam → OpenCV → MediaPipe Hands → 21 landmarks (x,y,z)
       → normalize (wrist-centered, scale-invariant)
       → StandardScaler → trained classifier → predicted sign + confidence
       → temporal smoothing (majority vote over last 8 frames)
       → confirmed sign → gTTS → speech
```

The same `utils/landmarks.py` normalization is used in both
`data_collection.py` and `app.py`, so training and inference features
always match.

## Initial vocabulary (Phase 1)

Hello, Thank You, Yes, No, Help, Water, Food, Doctor, Emergency, Goodbye

## Tuning notes

- `CONFIDENCE_THRESHOLD` and `STABILITY_WINDOW` / `STABILITY_MIN_AGREE`
  in `app.py` control how "sure" the system must be before showing a
  confirmed sign — raise them if you see false confirmations, lower
  them if confirmation feels sluggish.
- If accuracy is low, collect more samples, add participants, and check
  `models/confusion_matrix_*.png` to see which signs get confused with
  each other (often signs with similar hand shapes).

## Next steps (Phase 2, per project scope)

- Sentence generation from a sequence of confirmed signs
- Speech-to-sign (reverse direction)
- Hindi/English multilingual output
- 3D avatar for sign display
- Mobile app packaging
