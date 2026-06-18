"""Seeded synthetic telco-style churn dataset.

Reproducible, no credentials. A `drift` flag produces a shifted distribution
(older tenure, higher charges) so the monitoring step has something to detect.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def make(n: int = 8000, drift: bool = False, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n) + (12 if drift else 0)
    monthly = rng.normal(70 if not drift else 85, 25, n).clip(15, 150)
    contract = rng.choice([0, 1, 2], n, p=[0.55, 0.25, 0.20])  # month/1yr/2yr
    support = rng.choice([0, 1], n, p=[0.6, 0.4])
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])

    # churn probability: short tenure, high charges, month-to-month raise risk
    logit = (-0.5
             - 0.04 * tenure
             + 0.015 * monthly
             - 0.8 * contract
             - 0.5 * support
             + 0.4 * senior)
    p = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "tenure": tenure.clip(0, 84), "monthly_charges": monthly.round(2),
        "contract": contract, "tech_support": support,
        "senior": senior, "churn": churn,
    })


def main() -> None:
    DATA.mkdir(exist_ok=True)
    make(drift=False).to_csv(DATA / "churn_train.csv", index=False)
    make(n=2000, drift=True, seed=7).to_csv(DATA / "churn_live.csv", index=False)
    print(f"Wrote churn_train.csv and churn_live.csv -> {DATA}")


if __name__ == "__main__":
    main()
