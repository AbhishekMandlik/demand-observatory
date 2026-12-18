"""Serve the synthetic forecasting study using the same models as the app."""

from datetime import date
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, Query
from pydantic import BaseModel

from src.evaluation import evaluate
from src.models import MODELS
from src.simulation import H, ORIGINS, SCENARIOS, STATES, simulate
from src.storage import ROOT, load

app = FastAPI(title="Demand Observatory API", version="1.0.0",
              description="Forecasts for synthetic electricity demand only.")
State = Literal[tuple(STATES)]
Model = Literal[tuple(MODELS)]
Scenario = Literal[tuple(SCENARIOS)]


class ForecastPoint(BaseModel):
    date: date
    lead_days: int
    forecast_mw: float
    lower_95_mw: float
    upper_95_mw: float


class ForecastResponse(BaseModel):
    synthetic: Literal[True] = True
    state: State
    model: Model
    scenario: Scenario
    seed: Literal[24, 73]
    origin: date
    points: list[ForecastPoint]


@lru_cache(maxsize=10)
def fitted(state: str, seed: int):
    return load(ROOT / "artifacts" / str(seed) / state)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/forecasts", response_model=ForecastResponse)
def forecast(
    state: State = "Karnataka",
    model: Model = "Multivariate LSTM",
    scenario: Scenario = "Normal",
    seed: Literal["24", "73"] = "24",
    origin_index: int = Query(default=0, ge=0, lt=len(ORIGINS)),
    horizon: int = Query(default=H, ge=1, le=H),
):
    seed_number = int(seed)
    data = simulate(state, seed_number)
    suite, radii = fitted(state, seed_number)
    rows = evaluate(data, suite, radii, scenario, origins=[ORIGINS[origin_index]],
                    models=[model])
    rows = rows.loc[(rows.model == model) & (rows.lead <= horizon)]
    points = [
        ForecastPoint(date=row.date.date(), lead_days=row.lead, forecast_mw=row.pred,
                      lower_95_mw=row.lo95, upper_95_mw=row.hi95)
        for row in rows.itertuples(index=False)
    ]
    return ForecastResponse(state=state, model=model, scenario=scenario, seed=seed_number,
                            origin=rows.origin.iat[0].date(), points=points)
