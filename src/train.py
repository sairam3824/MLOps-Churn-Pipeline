"""Train the churn model and register it.

Logs params/metrics through the tracker and saves a versioned model bundle
(model + feature order + training timestamp) that the API and drift monitor load.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from tracking import Run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "churn_train.csv"
MODELS = ROOT / "models"
FEATURES = ["tenure", "monthly_charges", "contract", "tech_support", "senior"]


def main() -> None:
    if not DATA.exists():
        raise SystemExit("Run: python3 src/generate_data.py")
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["churn"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    params = dict(n_estimators=200, max_depth=3, learning_rate=0.05)
    clf = GradientBoostingClassifier(random_state=42, **params)
    clf.fit(Xtr, ytr)

    proba = clf.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, proba)
    f1 = f1_score(yte, (proba >= 0.5).astype(int))

    run = Run("gbm")
    run.log_params(**params, n_features=len(FEATURES))
    run.log_metrics(roc_auc=round(auc, 4), f1=round(f1, 4))
    run.finish()

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURES, "auc": auc},
                MODELS / "churn_model.joblib")
    print(f"ROC-AUC={auc:.4f}  F1={f1:.4f}  -> saved models/churn_model.joblib")


if __name__ == "__main__":
    main()
