"""
data_collection.py
-------------------
Collects a custom Indian Sign Language (ISL) landmark dataset using a webcam.

For each sign in VOCABULARY, the script:
  1. Shows a live preview so the participant can position their hand.
  2. On pressing SPACE, starts capturing SAMPLES_PER_SIGN frames in a burst.
  3. Extracts + normalizes 21 hand landmarks (63 features) per frame.
  4. Appends rows to data/isl_dataset.csv with a label column.

Usage:
    python data_collection.py --participant p1
    python data_collection.py --participant p2 --samples 300

Tips for a good dataset (per the project's data strategy):
  - Collect from 5-10 different participants.
  - Vary lighting (near a window, indoor light, evening).
  - Vary background (plain wall vs cluttered room).
  - Vary hand orientation / distance from camera slightly between bursts.
"""

import argparse
import csv
import os
import time

import cv2

from utils.landmarks import make_hands_detector, process_frame, feature_columns

VOCABULARY = [
    "Hello", "ThankYou", "Yes", "No", "Help",
    "Water", "Food", "Doctor", "Emergency", "Goodbye",
]

DATA_DIR = "data"
DATASET_PATH = os.path.join(DATA_DIR, "isl_dataset.csv")
DEFAULT_SAMPLES_PER_SIGN = 300


def ensure_dataset_file():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "participant"] + feature_columns())


def append_rows(rows):
    with open(DATASET_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def collect_for_sign(cap, hands_detector, sign, participant, samples_per_sign):
    print(f"\n=== Sign: {sign} ===")
    print("Position your hand. Press SPACE to start capturing, "
          "ESC to skip this sign, Q to quit entirely.")

    collected = []
    capturing = False
    count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features, results = process_frame(rgb, hands_detector)

        # Draw landmarks for visual feedback
        if results.multi_hand_landmarks:
            import mediapipe as mp
            mp_drawing = mp.solutions.drawing_utils
            mp_hands = mp.solutions.hands
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        status = f"Sign: {sign} | Captured: {count}/{samples_per_sign}"
        if capturing:
            status += "  [CAPTURING]"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0) if capturing else (0, 200, 255), 2)
        cv2.imshow("SignBridge - Data Collection", frame)

        if capturing and features is not None:
            collected.append([sign, participant] + features.tolist())
            count += 1
            if count >= samples_per_sign:
                break

        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE
            capturing = True
        elif key == 27:  # ESC - skip sign
            break
        elif key in (ord("q"), ord("Q")):
            return collected, True  # quit flag

    return collected, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", required=True,
                         help="Participant ID, e.g. p1, p2")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES_PER_SIGN,
                         help="Samples to capture per sign")
    parser.add_argument("--signs", nargs="*", default=None,
                         help="Optional subset of signs to collect (default: all)")
    args = parser.parse_args()

    ensure_dataset_file()
    signs_to_collect = args.signs if args.signs else VOCABULARY

    cap = cv2.VideoCapture(0)
    hands_detector = make_hands_detector(max_num_hands=1)

    try:
        for sign in signs_to_collect:
            rows, should_quit = collect_for_sign(
                cap, hands_detector, sign, args.participant, args.samples
            )
            if rows:
                append_rows(rows)
                print(f"Saved {len(rows)} samples for '{sign}'.")
            if should_quit:
                print("Quitting early.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands_detector.close()

    print(f"\nDataset file: {DATASET_PATH}")


if __name__ == "__main__":
    main()
