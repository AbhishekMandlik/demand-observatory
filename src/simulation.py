"""Independent daily state simulations. The calendar is illustrative."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter

STATES = ["Karnataka", "Tamil Nadu", "Telangana", "Andhra Pradesh", "Kerala"]
SCENARIOS = [
    "Normal",
    "Heatwave",
    "Festival",
    "Monsoon disruption",
    "Unexpected shock",
    "Distribution shift",
]
TRAIN, TEST, H = 1096, 1461, 15
CAL = np.arange(TRAIN, TEST - H + 1, H)
ORIGINS = np.arange(TEST, 1827 - H + 1, 30)
DISCLAIMER = (
    "This is an independent computational research demonstration inspired by my previous experience in electricity demand forecasting. "
    "All electricity demand observations, weather variables and experimental scenarios are synthetically generated. "
    "No proprietary company data, confidential information or internal software has been used. "
    "The results are illustrative and do not represent actual electricity demand forecasts or validated operational models."
)
WEATHER = ["temperature", "humidity", "rainfall", "cooling_degree_days"]
CALENDAR = [
    "weekday_sin",
    "weekday_cos",
    "weekend",
    "holiday",
    "festival",
    "annual_sin",
    "annual_cos",
    "monsoon",
    "years",
]
EXOG = WEATHER + CALENDAR


def climate(dates, i):
    angle = 2 * np.pi * (dates.dayofyear.to_numpy() - 98 + i * 4) / 365.25
    wet = dates.month.isin([6, 7, 8, 9]).astype(float)
    temp = 27 + i * 0.55 + (4.5 - i * 0.45) * np.cos(angle) - 2.5 * wet
    return temp, 58 + 19 * wet + 2 * i, 1.6 + 7 * wet


def simulate(state, seed=24, noise=1.0):
    i = STATES.index(state)
    rng = np.random.default_rng([seed, i])
    dates = pd.date_range("2020-01-01", "2024-12-31")
    n = len(dates)
    t = np.arange(n)
    temp, hum, rain = climate(dates, i)
    temp += lfilter([1], [1, -0.72], rng.normal(0, 1.45, n))
    hum = np.clip(hum + rng.normal(0, 5, n), 20, 99)
    rain = rng.gamma(0.65, rain / 0.65)
    dow = dates.dayofweek.to_numpy()
    d = pd.DataFrame(
        dict(
            date=dates,
            state=state,
            temperature=temp,
            humidity=hum,
            rainfall=rain,
            maximum_temperature=temp + rng.uniform(3, 6, n),
            minimum_temperature=temp - rng.uniform(3, 6, n),
            day_of_week=dow,
            month=dates.month,
            weekend=(dow >= 5) * 1.0,
            holiday=dates.strftime("%m-%d").isin(["01-26", "08-15", "10-02"]) * 1.0,
            festival=((dates.dayofyear.to_numpy() + 3 * i + t // 365 * 7) % 173 < 2)
            * 1.0,
            monsoon=dates.month.isin([6, 7, 8, 9]) * 1.0,
            annual_sin=np.sin(2 * np.pi * t / 365.25),
            annual_cos=np.cos(2 * np.pi * t / 365.25),
            weekday_sin=np.sin(2 * np.pi * dow / 7),
            weekday_cos=np.cos(2 * np.pi * dow / 7),
            years=t / 365.25,
        )
    )
    base = [7600, 10200, 7200, 6800, 3450][i]
    d["growth_mw"] = base * [0.024, 0.019, 0.032, 0.028, 0.017][i] * d.years
    d["cooling_degree_days"] = np.maximum(temp - 24, 0)
    fluct = lfilter([1], [1, -0.62], rng.normal(0, 0.019, n)) + rng.normal(0, 0.009, n)
    shocks = (rng.random(n) < 0.014) * rng.normal(0, 0.085, n)
    d["demand"] = (
        base
        * (
            1
            + 0.035 * np.sin(2 * np.pi * t / 365.25 + i * 0.7)
            + 0.012 * d.weekday_cos
            - 0.055 * d.weekend
            - 0.085 * d.holiday
            + 0.032 * d.festival
        )
        + d.growth_mw
        + cooling(d, i)
        + base * (fluct * noise + shocks)
    )
    d["lag_1"] = d.demand.shift()
    d["lag_7"] = d.demand.shift(7)
    d["rolling_7"] = d.demand.shift().rolling(7).mean()
    return d


def cooling(d, i):
    c = np.maximum(d.temperature - 24, 0)
    return (24 + i * 3) * c**1.55 * (0.8 + d.humidity / 170) * (1 + 0.025 * d.years) - (
        2 + i
    ) * d.rainfall


def intervene(d, scenario, severity, mask):
    if scenario == "Heatwave":
        for k in ["temperature", "maximum_temperature", "minimum_temperature"]:
            if k in d:
                d.loc[mask, k] += 5 * severity
    elif scenario == "Monsoon disruption":
        for k in ["temperature", "maximum_temperature", "minimum_temperature"]:
            if k in d:
                d.loc[mask, k] -= 2 * severity
        d.loc[mask, "rainfall"] += 15 * severity
        d.loc[mask, "humidity"] = (d.loc[mask, "humidity"] + 9 * severity).clip(
            upper=100
        )
    elif scenario == "Festival":
        d.loc[mask, "festival"] = 1
    d["cooling_degree_days"] = (d.temperature - 24).clip(lower=0)


def trial(d, origin, scenario, severity, duration):
    """Return past observations, issued exogenous path, and withheld outcomes."""
    i = STATES.index(d.state.iat[0])
    past = d.iloc[:origin].copy()
    actual = d.iloc[origin : origin + H].copy()
    issued = actual[CALENDAR + ["date"]].copy()
    normal = climate(pd.DatetimeIndex(issued.date), i)
    yesterday = climate(pd.DatetimeIndex(past.date.tail(1)), i)
    for j, k in enumerate(WEATHER[:3]):
        issued[k] = normal[j] + (past[k].iat[-1] - yesterday[j][0]) * 0.65 ** np.arange(
            1, H + 1
        )
    issued["rainfall"] = issued.rainfall.clip(lower=0)
    issued["humidity"] = issued.humidity.clip(0, 100)
    active = np.arange(H) < duration
    before = cooling(actual, i)
    intervene(actual, scenario, severity, active)
    intervene(issued, scenario, severity, active)
    actual["demand"] += cooling(actual, i) - before
    base = d.demand.iloc[:TRAIN].mean()
    if scenario == "Unexpected shock":
        actual.loc[active, "demand"] += base * 0.16 * severity
    if scenario == "Festival":
        actual.loc[active, "demand"] += base * 0.04 * severity
    if scenario == "Distribution shift":
        for part in [past, actual]:
            mask = part.index >= TEST
            part.loc[mask, "demand"] += severity * (
                base * 0.055 + 0.7 * cooling(part.loc[mask], i)
            )
    return past, issued, actual.demand.to_numpy()
