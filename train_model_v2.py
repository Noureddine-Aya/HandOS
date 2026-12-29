import csv
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from gesture_features import build_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).parent

with open(
    BASE_DIR / "gesture_dataset.csv",
    newline=""
) as file:

    rows = list(csv.DictReader(file))

X_raw = np.array([
    [float(row[f"f{i}"]) for i in range(63)]
    for row in rows
])

X = np.array([
    build_features(sample)
    for sample in X_raw
])

y = np.array([
    row["label"] for row in rows
])

groups = np.array([
    row["session"] for row in rows
])

labels = np.unique(y)

splitter = GroupShuffleSplit(
    n_splits=20,
    test_size=0.25,
    random_state=42
)

for train_idx, test_idx in splitter.split(X, y, groups):

    if (
        set(y[train_idx]) == set(labels)
        and set(y[test_idx]) == set(labels)
    ):
        break

else:
    raise ValueError("Sessions insuffisantes.")

print("Samples:", len(X))
print("Features:", X.shape[1])

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X[train_idx], y[train_idx])

predictions = model.predict(X[test_idx])

accuracy = accuracy_score(
    y[test_idx], predictions
)

print(f"\nAccuracy V2: {accuracy * 100:.2f}%")

print(classification_report(
    y[test_idx],
    predictions,
    zero_division=0
))

joblib.dump(
    model,
    BASE_DIR / "gesture_model_v2.pkl"
)

ConfusionMatrixDisplay.from_predictions(
    y[test_idx],
    predictions,
    labels=labels,
    cmap="Greens",
    xticks_rotation=45
)

plt.title("HandOS Gesture Recognition V2")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "confusion_matrix_v2.png",
    dpi=200
)

plt.show()