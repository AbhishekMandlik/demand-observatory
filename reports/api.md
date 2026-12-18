# Forecast API and experiment tracking

The API runs the same fixed models and synthetic scenarios as the Streamlit lab. It uses the checked-in numeric model parameters and does not train on startup. The published Streamlit demo remains the browser UI.

## Run from the repository root

Use Python 3.11.

```sh
python -m pip install -r requirements-api.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
curl 'http://127.0.0.1:8000/v1/forecasts?state=Karnataka&seed=24&horizon=3'
```

Open `/docs` for the complete query schema. `origin_index` selects one of the study’s rolling origins, starting from zero. Intervals use the same calibration as the benchmark. Every result is labeled synthetic.

## Container and tests

```sh
docker build -t demand-observatory-api .
docker run --rm -p 127.0.0.1:8000:8000 demand-observatory-api
python -m pip install -r requirements-api-test.txt
python -m pytest -q tests/test_api.py
```

The workflow checks inference against a prediction archived in the repository, validates invalid queries, and smoke-tests the running image. The API is a deployable demo for synthetic data. Add appropriate authentication, traffic limits, and infrastructure controls before exposing a service beyond a local demonstration.

## Log the benchmark in MLflow

```sh
python -m pip install -r requirements-tracking.txt
python -m experiments.log_mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The logger creates one run per model and scenario using the two committed prediction files. Each run records error, interval coverage, evaluation size, seed set, and input checksums. It logs existing benchmark results and does not retrain models.
