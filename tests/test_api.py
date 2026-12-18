import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from src.storage import ROOT

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_forecast_matches_benchmark():
    response = client.get("/v1/forecasts", params={"horizon": 3, "seed": 24})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["synthetic"] is True
    assert body["model"] == "Multivariate LSTM"
    assert [p["lead_days"] for p in body["points"]] == [1, 2, 3]
    benchmark = pd.read_parquet(ROOT / "artifacts" / "predictions-24.parquet")
    expected = benchmark.loc[
        (benchmark.state == body["state"]) & (benchmark.model == body["model"])
        & (benchmark.scenario == body["scenario"])
        & (pd.to_datetime(benchmark.origin).dt.date.astype(str) == body["origin"])
        & (benchmark.lead <= 3)
    ].sort_values("lead")
    assert len(expected) == 3
    assert [p["forecast_mw"] for p in body["points"]] == pytest.approx(expected.pred.to_list())
    assert all(p["lower_95_mw"] <= p["forecast_mw"] <= p["upper_95_mw"]
               for p in body["points"])


@pytest.mark.parametrize("params", [
    {"horizon": 16}, {"horizon": 0}, {"state": "Unknown"},
    {"seed": 1}, {"origin_index": 100}, {"scenario": "Unknown"},
])
def test_invalid_query(params):
    assert client.get("/v1/forecasts", params=params).status_code == 422
