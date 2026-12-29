import cv2
import mediapipe as mp
import math
import time


class OneEuroFilter:

    def __init__(self, min_cutoff=1.2, beta=4.0):

        self.min_cutoff = min_cutoff
        self.beta = beta

        self.previous = None
        self.raw_previous = None
        self.derivative = 0
        self.previous_time = None

    def alpha(self, cutoff, dt):

        tau = 1 / (2 * math.pi * cutoff)

        return 1 / (1 + tau / dt)

    def update(self, value, now):

        if self.previous is None:

            self.previous = value
            self.raw_previous = value
            self.previous_time = now

            return value

        dt = max(now - self.previous_time, 0.001)

        dx = (value - self.raw_previous) / dt

        alpha_d = self.alpha(1.0, dt)

        self.derivative = (
            alpha_d * dx
            + (1 - alpha_d) * self.derivative
        )

        cutoff = (
            self.min_cutoff
            + self.beta * abs(self.derivative)
        )

        a = self.alpha(cutoff, dt)

        filtered = (
            a * value
            + (1 - a) * self.previous
        )

        self.previous = filtered
        self.raw_previous = value
        self.previous_time = now

        return filtered


class TrackingEngine:

    def __init__(self):

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.reset_filters()

    def reset_filters(self):

        self.filter_x = OneEuroFilter()
        self.filter_y = OneEuroFilter()

    def process(self, frame):

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:

            self.reset_filters()
            return None

        hand = results.multi_hand_landmarks[0]

        self.mp_draw.draw_landmarks(
            frame,
            hand,
            self.mp_hands.HAND_CONNECTIONS
        )

        index = hand.landmark[8]

        now = time.monotonic()

        # Position brute
        raw_x = int(index.x * w)
        raw_y = int(index.y * h)

        # Position stabilisee
        smooth_x = int(
            self.filter_x.update(index.x, now) * w
        )

        smooth_y = int(
            self.filter_y.update(index.y, now) * h
        )

        return {
            "raw": (raw_x, raw_y),
            "smooth": (smooth_x, smooth_y),
            "landmarks": hand.landmark
        }

    def close(self):

        self.hands.close()


if __name__ == "__main__":

    cap = cv2.VideoCapture(0)

    engine = TrackingEngine()

    previous_time = time.monotonic()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            data = engine.process(frame)

            if data:

                # Curseur original
                cv2.circle(
                    frame,
                    data["raw"],
                    8,
                    (0, 0, 255),
                    -1
                )

                # Curseur stabilise
                cv2.circle(
                    frame,
                    data["smooth"],
                    12,
                    (0, 255, 0),
                    2
                )

            now = time.monotonic()
            fps = 1 / max(now - previous_time, 0.001)
            previous_time = now

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            status = "HAND DETECTED" if data else "NO HAND DETECTED"
            color = (0, 255, 0) if data else (0, 0, 255)
            cv2.putText(
                frame,
                status,
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
                )

            cv2.imshow("HandOS Tracking Engine", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        engine.close()
        cap.release()
        cv2.destroyAllWindows()