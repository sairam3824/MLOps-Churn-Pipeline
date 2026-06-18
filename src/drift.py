"""Data-drift monitoring via Population Stability Index (PSI).

Compares the live feature distribution against the training distribution. PSI
> 0.25 on a feature is the standard "significant drift, investigate" threshold.
This is the lightweight, dependency-free version of what Evidently produces.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "churn_train.csv"
LIVE = ROOT / "data" / "churn_live.csv"
REPORTS = ROOT / "reports"
FEATURES = ["tenure", "monthly_charges", "contract", "tech_support", "senior"]


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:                       # low-cardinality feature
        quantiles = np.unique(np.concatenate([expected, actual]))
        edges = np.concatenate([quantiles, [quantiles[-1] + 1]])
    else:
        edges = quantiles.copy()
        edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main() -> None:
    if not (TRAIN.exists() and LIVE.exists()):
        raise SystemExit("Run: python3 src/generate_data.py")
    tr, live = pd.read_csv(TRAIN), pd.read_csv(LIVE)
    results = {f: round(psi(tr[f].values, live[f].values), 4) for f in FEATURES}
    flagged = {f: v for f, v in results.items() if v > 0.25}

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "drift.json").write_text(
        json.dumps({"psi": results, "drifted_features": list(flagged)}, indent=2))

    print("Population Stability Index (PSI) by feature:")
    for f, v in results.items():
        tag = "  <-- DRIFT" if v > 0.25 else ("  (moderate)" if v > 0.1 else "")
        print(f"  {f:18s} {v:6.3f}{tag}")
    print(f"\nDrifted features: {list(flagged) or 'none'}  -> reports/drift.json")


if __name__ == "__main__":
    main()
