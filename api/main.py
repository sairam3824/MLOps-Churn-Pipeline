"""FastAPI model-serving app.

Exposes /health and /predict. Run locally with:
    uvicorn api.main:app --reload --port 8000
or via Docker (see Dockerfile / docker-compose.yml). Scoring is delegated to
src/predict.py so the API and the tests share one code path.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "FastAPI/pydantic not installed. `pip install -r requirements.txt` "
        "to run the API, or use the CLI: python3 src/predict.py") from exc

from predict import predict_one  # noqa: E402

app = FastAPI(title="Churn Scoring API", version="1.0.0")


class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    contract: int          # 0=month-to-month, 1=one year, 2=two year
    tech_support: int      # 0/1
    senior: int            # 0/1


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer) -> dict:
    return predict_one(customer.model_dump())
