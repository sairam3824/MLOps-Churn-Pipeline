"""Pipeline tests — run with: python3 -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift import psi  # noqa: E402
from generate_data import make  # noqa: E402
import numpy as np  # noqa: E402


class TestData(unittest.TestCase):
    def test_shape_and_labels(self):
        df = make(n=500)
        self.assertEqual(len(df), 500)
        self.assertTrue(set(df["churn"].unique()) <= {0, 1})

    def test_drift_shifts_distribution(self):
        base = make(n=2000, drift=False)["monthly_charges"].values
        drifted = make(n=2000, drift=True, seed=7)["monthly_charges"].values
        self.assertGreater(psi(base, drifted), 0.1)

    def test_psi_zero_for_same_dist(self):
        x = np.random.default_rng(0).normal(size=5000)
        self.assertLess(psi(x, x), 0.01)


class TestPredict(unittest.TestCase):
    def test_predict_one_if_model_exists(self):
        model = ROOT / "models" / "churn_model.joblib"
        if not model.exists():
            self.skipTest("model not trained yet")
        from predict import predict_one
        out = predict_one({"tenure": 2, "monthly_charges": 100.0,
                           "contract": 0, "tech_support": 0, "senior": 1})
        self.assertIn("churn_probability", out)
        self.assertTrue(0.0 <= out["churn_probability"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
