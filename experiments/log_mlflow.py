"""Log benchmark scores from the checked-in synthetic prediction artifacts."""

import hashlib
import os

import mlflow
import pandas as pd

from src.evaluation import metrics
from src.storage import ROOT


def main():
    paths = [ROOT / "artifacts" / f"predictions-{seed}.parquet" for seed in (24, 73)]
    data = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("demand-observatory-synthetic-benchmark")
    checksums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    for (scenario, model), rows in data.groupby(["scenario", "model"], observed=True):
        with mlflow.start_run(run_name=f"{model} · {scenario}"):
            mlflow.log_params({"scenario": scenario, "model": model, "rows": len(rows),
                               "seeds": "24,73", "data": "synthetic"})
            scores = metrics(rows).dropna()
            mlflow.log_metrics({key: float(value) for key, value in scores.items()})
            mlflow.log_dict(checksums, "benchmark-sha256.json")


if __name__ == "__main__":
    main()
