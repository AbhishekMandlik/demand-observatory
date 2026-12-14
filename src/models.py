"""Fixed training specification. Forecasting uses observations through the origin only."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.regression.linear_model import OLS
from xgboost import Booster, XGBRegressor
from .simulation import WEATHER, CALENDAR, EXOG

GROUPS = {
    "XGBoost": EXOG,
    "History only": [],
    "History + calendar": CALENDAR,
    "History + weather": WEATHER,
}
MODELS = [
    "Persistence",
    "Seasonal naive",
    "Weekday mean",
    "ARIMA",
    "SARIMA",
    "SARIMAX",
    "XGBoost",
    "LSTM",
    "Multivariate LSTM",
    "ARIMA–LSTM",
]
LAGS = ["lag 1", "lag 7", "lag 14", "7-day mean", "28-day mean"]


def lagrow(y):
    return [y[-1], y[-7], y[-14], np.mean(y[-7:]), np.mean(y[-28:])]


class Statistical:
    """Regression with AR(1) errors after ordinary or weekly differencing."""

    def __init__(self, y, x, period):
        from scipy.optimize import least_squares

        self.period = period
        dy = y[period:] - y[:-period]
        dx = x[period:] - x[:-period]
        # Weekly terms vanish and linear time becomes a constant absorbed by drift.
        varying = np.ptp(dx, axis=0) > 1e-10
        dx = dx[:, varying]

        def errors(p):
            u = dy - np.dot(dx, p[2:])
            return u[1:] - p[0] - p[1] * u[:-1]

        initial = (
            OLS(dy[1:], np.column_stack([np.ones(len(dy) - 1), dy[:-1], dx[1:]]))
            .fit()
            .params
        )
        initial[1] = np.clip(initial[1], -0.98, 0.98)
        lower = np.full(len(initial), -np.inf)
        upper = -lower
        lower[1], upper[1] = -0.995, 0.995
        fit = least_squares(errors, initial, bounds=(lower, upper))
        if not fit.success:
            raise RuntimeError(f"Statistical fit failed: {fit.message}")
        beta = np.zeros(x.shape[1])
        beta[varying] = fit.x[2:]
        self.p = np.r_[fit.x[:2], beta]

    def next(self, y, x):
        s = self.period
        drift, ar, *beta = self.p
        return (
            y[-s]
            + drift
            + ar * (y[-1] - y[-1 - s] - (x[-2] - x[-2 - s]) @ beta)
            + (x[-1] - x[-1 - s]) @ beta
        )


class Recurrent:
    def __init__(self, y, x, seed):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.scaler = StandardScaler().fit(y[:, None])
        z = self.scaler.transform(y[:, None]).ravel()
        rows = np.column_stack([z[:-1], x[1:]]).astype("float32")
        seq = np.stack([rows[j - 14 : j] for j in range(14, len(y))])
        inputs = torch.from_numpy(seq)
        targets = torch.tensor(z[14:], dtype=torch.float32)
        net = nn.LSTM(rows.shape[1], 12, batch_first=True)
        head = nn.Linear(12, 1)
        opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=0.008)
        for _ in range(12):
            for ix in torch.randperm(len(seq)).split(96):
                opt.zero_grad()
                loss = (
                    (head(net(inputs[ix])[0][:, -1]).ravel() - targets[ix])
                    .square()
                    .mean()
                )
                loss.backward()
                opt.step()
        # Use the trained gate equations directly for small CPU inference batches.
        self.w = net.weight_ih_l0.detach().numpy()
        self.u = net.weight_hh_l0.detach().numpy()
        self.b = (net.bias_ih_l0 + net.bias_hh_l0).detach().numpy()
        self.out = head.weight.detach().numpy()[0]
        self.bias = head.bias.item()

    def next(self, y, x):
        from scipy.special import expit

        z = (np.asarray(y[-14:]) - self.scaler.mean_[0]) / self.scaler.scale_[0]
        gates = np.dot(np.column_stack([z, x[-14:]]), self.w.T) + self.b
        h = c = np.zeros(12)
        for g in gates:
            i, f, v, o = np.split(g + self.u @ h, 4)
            c = expit(f) * c + expit(i) * np.tanh(v)
            h = expit(o) * np.tanh(c)
        return (self.out @ h + self.bias) * self.scaler.scale_[0] + self.scaler.mean_[0]


class Suite:
    def __init__(self, train, seed):
        y = train.demand.to_numpy()
        self.scale = StandardScaler().fit(train[EXOG])
        x = self.scale.transform(train[EXOG])
        empty = x[:, :0]
        self.stat = {
            m: Statistical(y, x if m == "SARIMAX" else empty, 1 if m == "ARIMA" else 7)
            for m in ["ARIMA", "SARIMA", "SARIMAX"]
        }
        self.weekday = train.groupby("day_of_week").demand.mean().to_numpy()
        self.trees = {}
        lags = np.array([lagrow(y[:j]) for j in range(28, len(y))])
        for m, cols in GROUPS.items():
            features = np.column_stack([lags, train[cols].to_numpy()[28:]])
            self.trees[m] = XGBRegressor(
                n_estimators=90,
                tree_method="exact",
                base_score=0.5,
                max_depth=3,
                learning_rate=0.065,
                n_jobs=1,
                random_state=seed,
            ).fit(features, y[28:])
        self.nets = {
            "LSTM": Recurrent(y, empty, seed),
            "Multivariate LSTM": Recurrent(y, x, seed),
        }
        self.nets["ARIMA–LSTM"] = Recurrent(self.residual(y), empty[2:], seed)

    def residual(self, y):
        intercept, ar = self.stat["ARIMA"].p
        return np.diff(y)[1:] - intercept - ar * np.diff(y)[:-1]

    def forecast(self, past, future, models):
        y0 = past.demand.to_numpy()
        x = np.vstack(
            [
                self.scale.transform(past[EXOG].tail(28)),
                self.scale.transform(future[EXOG]),
            ]
        )
        out = {}
        for m in models:
            y = list(y0[-28:])
            residual = list(self.residual(y0[-30:]))
            path = []
            tree_x = future[GROUPS[m]].to_numpy() if m in GROUPS else None
            tree = self.trees.get(m)
            if isinstance(tree, XGBRegressor):
                tree = tree.get_booster()
            for j in range(len(future)):
                xx = x[j : j + 29]
                empty = xx[:, :0]
                if m == "Persistence":
                    v = y[-1]
                elif m == "Seasonal naive":
                    v = y[-7]
                elif m == "Weekday mean":
                    v = self.weekday[future.date.iat[j].weekday()]
                elif m in self.stat:
                    v = self.stat[m].next(y, xx if m == "SARIMAX" else empty)
                elif isinstance(tree, Booster):
                    row = np.r_[lagrow(y), tree_x[j]].reshape(1, -1)
                    v = tree.inplace_predict(row)[0]
                elif m == "ARIMA–LSTM":
                    r = self.nets[m].next(residual, empty)
                    residual.append(r)
                    # ARIMA path evolves separately from the additive residual correction.
                    v = self.stat["ARIMA"].next(y, empty)
                    y.append(v)
                    path.append(v + r)
                    continue
                else:
                    v = self.nets[m].next(y, xx if m == "Multivariate LSTM" else empty)
                y.append(v)
                path.append(v)
            out[m] = np.asarray(path)
        return out
