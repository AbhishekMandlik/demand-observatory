import numpy as np
import pandas as pd
from .simulation import H, CAL, ORIGINS, trial
from .models import MODELS, GROUPS

ALL = MODELS + list(GROUPS)[1:]


def calibrate(data, suite):
    errors = {m: [] for m in ALL}
    for o in CAL:
        past, future, truth = trial(data, o, "Normal", 1, 7)
        for m, p in suite.forecast(past, future, ALL).items():
            errors[m].append(abs(p - truth))

    def radius(e, level):
        rank = int(np.ceil((len(e) + 1) * level)) - 1
        return np.sort(e, axis=0)[rank]

    return {m: np.stack([radius(e, 0.8), radius(e, 0.95)]) for m, e in errors.items()}


def evaluate(
    data, suite, radii, scenario, severity=1.0, duration=7, origins=ORIGINS, models=ALL
):
    frames = []
    for o in origins:
        past, future, truth = trial(data, o, scenario, severity, duration)
        paths = suite.forecast(
            past, future, list(dict.fromkeys([*models, "Seasonal naive"]))
        )
        for m, p in paths.items():
            a, b = radii[m]
            frames.append(
                pd.DataFrame(
                    dict(
                        origin=past.date.iat[-1],
                        date=future.date.to_numpy(),
                        lead=np.arange(1, H + 1),
                        model=m,
                        actual=truth,
                        pred=p,
                        baseline=paths["Seasonal naive"],
                        lo80=p - a,
                        hi80=p + a,
                        lo95=p - b,
                        hi95=p + b,
                    )
                )
            )
    return pd.concat(frames, ignore_index=True).assign(
        state=data.state.iat[0], scenario=scenario
    )


def metrics(g):
    y, p = g.actual.to_numpy(), g.pred.to_numpy()
    e = p - y
    denom = np.sum((y - y.mean()) ** 2)
    ref = np.abs(g.baseline - y).sum()
    out = dict(
        MAE=np.abs(e).mean(),
        RMSE=np.sqrt(np.mean(e**2)),
        R2=1 - np.sum(e**2) / denom if denom else np.nan,
        MAPE=100 * np.mean(abs(e / y)),
        WMAPE=100 * np.abs(e).sum() / np.abs(y).sum(),
        Bias=e.mean(),
        Skill=100 * (1 - np.abs(e).sum() / ref) if ref else np.nan,
    )
    for level in [80, 95]:
        lo, hi = g[f"lo{level}"], g[f"hi{level}"]
        out[f"Coverage{level}"] = 100 * ((y >= lo) & (y <= hi)).mean()
        out[f"Width{level}"] = (hi - lo).mean()
    return pd.Series(out)


def summary(g, keys):
    return (
        g.groupby(keys, observed=True)
        .apply(metrics, include_groups=False)
        .reset_index()
    )
