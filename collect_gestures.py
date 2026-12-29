import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import uuid

from pathlib import Path

GESTURES = {
    "1": "OPEN_PALM",
    "2": "FIST",
    "3": "POINTING",
    "4": "PEACE",
    "5": "OK_SIGN",
    "6": "ROCK"
}

SAMPLES_PER_GESTURE = 50
INTERVAL = 0.18

DATASET = Path(__file__).with_name(
    "gesture_dataset.csv"
)


def extract_features(landmarks, w, h, side):

    points = np.array([
        [lm.x * w, lm.y * h, lm.z * w]
        for lm in landmarks
    ], dtype=np.float32)

    # Normalisation par rapport au poignet
    points = points - points[0]

    # Normalisation de la taille de la main
    scale = max(np.linalg.norm(points[9]), 0.001)

    points = points / scale

    # Harmonisation main gauche et main droite
    if side == "Left":
        points[:, 0] *= -1

    return points.flatten()


def main():

    cap = cv2.VideoCapture(0)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    session_id = uuid.uuid4().hex[:12]

    counts = {
        gesture: 0
        for gesture in GESTURES.values()
    }

    selected = None
    recording = False

    start_time = 0
    last_sample = 0

    new_file = (
        not DATASET.exists()
        or DATASET.stat().st_size == 0
    )

    try:

        with open(DATASET, "a", newline="") as file:

            writer = csv.writer(file)

            if new_file:

                writer.writerow(
                    ["session", "label", "hand"]
                    + [f"f{i}" for i in range(63)]
                )

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                now = time.monotonic()

                status = "SELECT A GESTURE: 1-6"

                if selected:

                    status = (
                        f"{selected}: "
                        f"{counts[selected]}/{SAMPLES_PER_GESTURE}"
                    )

                if results.multi_hand_landmarks:

                    hand = results.multi_hand_landmarks[0]

                    side = (
                        results.multi_handedness[0]
                        .classification[0].label
                    )

                    color = (
                        (160, 240, 110)
                        if side == "Left"
                        else (230, 150, 210)
                    )

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(
                            color=color,
                            thickness=1,
                            circle_radius=3
                        ),
                        mp_draw.DrawingSpec(
                            color=color,
                            thickness=2
                        )
                    )

                    if recording and now >= start_time:

                        if now - last_sample >= INTERVAL:

                            features = extract_features(
                                hand.landmark,
                                w, h, side
                            )

                            writer.writerow([
                                session_id,
                                selected,
                                side,
                                *features
                            ])

                            file.flush()

                            counts[selected] += 1

                            last_sample = now

                            if counts[selected] >= SAMPLES_PER_GESTURE:

                                recording = False

                                print(
                                    selected,
                                    "Collection complete!"
                                )

                if recording:

                    if now < start_time:

                        status = (
                            f"GET READY: {start_time - now:.1f}s"
                        )

                    else:

                        status = (
                            f"REC: {selected} "
                            f"{counts[selected]}/{SAMPLES_PER_GESTURE}"
                        )

                cv2.putText(
                    frame,
                    status,
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "1-6: Gesture | SPACE: Record | Q: Exit",
                    (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.imshow("HandOS Dataset Collector", frame)

                key = cv2.waitKey(1) & 0xFF

                if chr(key) in GESTURES:

                    selected = GESTURES[chr(key)]
                    recording = False

                elif key == ord(" ") and selected:

                    if counts[selected] < SAMPLES_PER_GESTURE:

                        recording = not recording

                        start_time = now + 2

                elif key == ord("q"):

                    break

    finally:

        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()