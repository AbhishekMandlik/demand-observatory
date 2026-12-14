"""Plain numeric archives and XGBoost JSON. Loaded models only perform inference."""

from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import Booster
from .models import Suite, Recurrent, Statistical, GROUPS
from .simulation import EXOG

ROOT = Path(__file__).resolve().parents[1]


def save(folder, s, radii):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = dict(mean=s.scale.mean_, scale=s.scale.scale_, weekday=s.weekday)
    for m, stat in s.stat.items():
        arrays[m] = stat.p
    for m, net in s.nets.items():
        for k in ["u", "w", "b", "out", "bias"]:
            arrays[m + k] = getattr(net, k)
        arrays[m + "mean"] = net.scaler.mean_
        arrays[m + "scale"] = net.scaler.scale_
    for m, v in radii.items():
        arrays[m + "radius"] = v
    for m, tree in s.trees.items():
        tree.save_model(str(folder / (m + ".json")))
    np.savez_compressed(folder / "parameters.npz", **arrays)


def scaler(mean, scale):
    s = StandardScaler()
    s.mean_, s.scale_, s.n_features_in_ = mean, scale, len(mean)
    return s


def load(folder):
    s = Suite.__new__(Suite)
    with np.load(folder / "parameters.npz") as a:
        s.scale = scaler(a["mean"], a["scale"])
        s.scale.feature_names_in_ = np.array(EXOG, dtype=object)
        s.weekday = a["weekday"]
        s.stat = {}
        for m in ["ARIMA", "SARIMA", "SARIMAX"]:
            t = Statistical.__new__(Statistical)
            t.p, t.period = a[m], 1 if m == "ARIMA" else 7
            s.stat[m] = t
        s.nets = {}
        for m in ["LSTM", "Multivariate LSTM", "ARIMA–LSTM"]:
            n = Recurrent.__new__(Recurrent)
            for k in ["u", "w", "b", "out", "bias"]:
                setattr(n, k, a[m + k])
            n.scaler = scaler(a[m + "mean"], a[m + "scale"])
            s.nets[m] = n
        radii = {k[:-6]: a[k] for k in a.files if k.endswith("radius")}
    s.trees = {}
    for m in GROUPS:
        t = Booster(params={"nthread": 1})
        t.load_model(str(folder / (m + ".json")))
        s.trees[m] = t
    return s, radii
