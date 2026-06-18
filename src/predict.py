"""Load the registered model and score a customer record.

Shared by the FastAPI service and the CLI/tests so scoring logic lives in one
place.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model missing. Run: python3 src/train.py")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict_one(record: dict) -> dict:
    bundle = _load()
    row = pd.DataFrame([{f: record[f] for f in bundle["features"]}])
    proba = float(bundle["model"].predict_proba(row)[0, 1])
    return {"churn_probability": round(proba, 4),
            "churn": int(proba >= 0.5),
            "model_auc": round(bundle["auc"], 4)}


def main() -> None:
    record = (json.loads(sys.argv[1]) if len(sys.argv) > 1 else
              {"tenure": 3, "monthly_charges": 95.0, "contract": 0,
               "tech_support": 0, "senior": 1})
    print(json.dumps({"input": record, "prediction": predict_one(record)}, indent=2))


if __name__ == "__main__":
    main()
