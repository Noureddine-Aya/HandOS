# HandOS — AI-Powered Gesture Control System

HandOS is a hands-free interaction prototype that transforms a standard webcam into a gesture-driven interface. It combines real-time hand landmark tracking with a custom machine learning classifier and a unified PySide6 desktop application.

## Features

- Two-hand tracking with 21 landmarks per hand and color-coded gesture labels.
- Six gesture classes: open palm, fist, pointing, peace, OK sign, and rock.
- Virtual mouse with click, right-click, drag and scroll.
- Virtual AZERTY keyboard with dwell-based selection.
- Air Canvas drawing, eraser, and PNG export.
- Interactive 3D cube: translation, rotation, and zoom.
- Personal control-area calibration and One Euro cursor filtering.
- Gesture-based mode switching without restarting the webcam.

## Architecture

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Hands]
    B --> C[21 landmarks]
    C --> D[Normalization and geometry features]
    D --> E[Random Forest classifier]
    E --> F[Gesture label and score]
    C --> G[One Euro filter and calibration]
    F --> H[Unified HandOS application]
    G --> H
```

## Installation (Windows)

The application was developed with Python 3.12 and tested in a Windows environment. A webcam is required for the interactive application.

```powershell
git clone https://github.com/Noureddine-Aya/HandOS.git
cd HandOS
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python handos.py
```

The trained V2 classifier is included, so no training is required to try recognition. Only load serialized model files you trust; joblib uses Python serialization.

## Hands-free controls

| Action | Gesture |
|---|---|
| Open the mode menu | Hold both open palms for one second, or hold one open palm over MENU |
| Select a mode | Point at a menu tile and hold for 0.85 seconds |
| Arm Windows mouse control | In mouse mode, hold thumb-index pinch for 1.1 seconds, then release |
| Left click / drag | Thumb-index pinch; hold to drag |
| Right click | Thumb-middle pinch |
| Scroll | Raise index and middle fingers |
| Type | Point at a keyboard key and dwell for 0.8 seconds |
| Draw | Raise only the index finger |
| Select drawing color | Raise index and middle fingers near the palette |
| Move / rotate 3D object | Thumb-index / thumb-middle pinch |
| Zoom 3D object | Raise index and middle fingers, move vertically |

Mouse movement is off by default. The gesture menu disables Windows mouse control. The Escape key (when the app is focused) and PyAutoGUI fail-safe provide additional stop mechanisms. The sidebar also supports manual mode selection and calibration/reset actions.

## Machine learning

The classifier uses a Random Forest with 300 trees. The initial model uses 63 normalized landmark coordinates. V2 adds 35 geometric features: joint angles, finger-flexion ratios, fingertip distances, and wrist-to-fingertip distances.

The recorded results use group-based train/test splitting by recording session to reduce frame-level leakage. On the 600-example held-out set:

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 86.50% | 89.50% |
| Correct predictions | 519/600 | 537/600 |
| Features | 63 | 98 |

V2 recall by gesture: FIST 68%, OK_SIGN 100%, OPEN_PALM 100%, PEACE 100%, POINTING 69%, ROCK 100%. These are results from one recorded test split, not a guarantee of generalization. The dataset was captured by one project contributor, and performance varies with pose, lighting, and camera angle.

![V2 confusion matrix](docs/confusion_matrix_v2.png)

### Reproduce the training workflow

```powershell
python collect_gestures.py
python train_model_v2.py
```

Collect multiple complete sessions. Press keys 1–6 to select a gesture, then Space to record 50 samples. Record different hand orientations and distances for each session. The training script separates data by session.

The raw personal landmark dataset and calibration are intentionally not distributed. Training new models requires collecting your own data.

## Repository structure

```text
HandOS/
├── handos.py                 # Unified application
├── tracking_engine.py        # One Euro filter and tracking utilities
├── collect_gestures.py       # Labeled landmark collection
├── gesture_features.py       # Geometric feature engineering
├── train_model_v2.py         # Training and evaluation
├── audit_dataset.py          # Visual dataset inspection
├── gesture_model_v2.pkl      # Trained classifier
├── requirements.txt
├── docs/
│   └── confusion_matrix_v2.png
└── tests/
    └── test_features.py
```

## Validation

```powershell
python -m unittest discover -s tests
```

## Known limitations

- The classifier recognizes static hand poses, not arbitrary temporal gesture sequences.
- FIST and POINTING are less reliable than the other classes in the recorded test results.
- The app uses a webcam and CPU inference; performance depends on the device.
- Mouse control is intended for the primary screen and should be tested in a safe environment.

## Author

Noureddine-Aya
