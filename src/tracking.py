"""Minimal experiment tracker.

Logs params + metrics to a JSON-lines file under mlruns/. If MLflow is
installed, it mirrors the same calls to MLflow so you get the real UI for free.
This keeps the pipeline runnable with zero infra while staying MLflow-ready.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "mlruns"


class Run:
    def __init__(self, name: str):
        self.name = name
        self.record = {"run": name, "ts": time.time(), "params": {}, "metrics": {}}
        try:
            import mlflow  # noqa: F401
            self._mlflow = mlflow
            mlflow.set_experiment("churn")
            self._active = mlflow.start_run(run_name=name)
        except Exception:
            self._mlflow = None

    def log_params(self, **params) -> None:
        self.record["params"].update(params)
        if self._mlflow:
            self._mlflow.log_params(params)

    def log_metrics(self, **metrics) -> None:
        self.record["metrics"].update(metrics)
        if self._mlflow:
            self._mlflow.log_metrics(metrics)

    def finish(self) -> None:
        RUNS.mkdir(exist_ok=True)
        with (RUNS / "runs.jsonl").open("a") as f:
            f.write(json.dumps(self.record) + "\n")
        if self._mlflow:
            self._mlflow.end_run()
        print(f"[tracking] logged run '{self.name}': {self.record['metrics']}")
