import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

dataset = Path(__file__).with_name("gesture_dataset.csv")

with open(dataset, newline="") as file:
    rows = list(csv.DictReader(file))

gestures = ["FIST", "PEACE"]

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

sessions = sorted({
    row["session"] for row in rows
})

rng = np.random.default_rng(42)

fig, axes = plt.subplots(
    len(sessions), 6,
    figsize=(14, 3 * len(sessions)),
    squeeze=False
)

for i, session in enumerate(sessions):

    for j, gesture in enumerate(gestures):

        samples = [
            row for row in rows
            if row["session"] == session
            and row["label"] == gesture
        ]

        selected = rng.choice(
            len(samples),
            size=min(3, len(samples)),
            replace=False
        )

        for k in range(3):

            ax = axes[i, j * 3 + k]

            ax.set_title(f"{gesture} | {session[:6]}")
            ax.axis("off")

            if k >= len(selected):
                continue

            row = samples[selected[k]]

            points = np.array([
                float(row[f"f{n}"])
                for n in range(63)
            ]).reshape(21, 3)

            for a, b in connections:

                ax.plot(
                    points[[a, b], 0],
                    -points[[a, b], 1],
                    color="green"
                )

            ax.scatter(
                points[:, 0],
                -points[:, 1],
                color="red",
                s=12
            )

            ax.set_aspect("equal")

plt.tight_layout()
plt.show()