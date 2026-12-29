import unittest
from pathlib import Path

import joblib
import numpy as np

from gesture_features import angle, build_features

ROOT = Path(__file__).resolve().parents[1]


class GestureFeaturesTests(unittest.TestCase):
    def test_angle_straight_line(self):
        a = np.array([0, 0, 0.])
        b = np.array([1, 0, 0.])
        c = np.array([2, 0, 0.])
        self.assertAlmostEqual(angle(a, b, c), 1.0)

    def test_feature_count_and_finite_values(self):
        source = np.random.default_rng(42).random(63)
        features = build_features(source)
        self.assertEqual(features.shape, (98,))
        self.assertTrue(np.isfinite(features).all())

    def test_degenerate_pose(self):
        self.assertTrue(np.isfinite(build_features(np.zeros(63))).all())

    def test_included_model(self):
        model = joblib.load(ROOT / "gesture_model_v2.pkl")
        self.assertEqual(model.n_features_in_, 98)
        self.assertEqual(set(model.classes_), {
            "FIST", "OK_SIGN", "OPEN_PALM", "PEACE", "POINTING", "ROCK"
        })
        result = model.predict_proba(build_features(np.zeros(63)).reshape(1, -1))
        self.assertEqual(result.shape, (1, 6))
        self.assertAlmostEqual(float(result.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
