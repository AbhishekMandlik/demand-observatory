import numpy as np
import pandas as pd
import pytest
from src.simulation import *
from src.models import *
from src.storage import ROOT, load
from src.evaluation import metrics, evaluate


@pytest.fixture(scope="module")
def data():
    return simulate(STATES[0], 24)


@pytest.fixture(scope="module")
def fit():
    return load(ROOT / "artifacts/24" / STATES[0])


def test_simulator(data):
    pd.testing.assert_frame_equal(data, simulate(STATES[0], 24))
    assert not data.demand.equals(simulate(STATES[0], 73).demand)
    assert (data.minimum_temperature <= data.temperature).all()


def test_splits(data):
    assert CAL[0] == TRAIN and CAL[-1] + H <= TEST and ORIGINS[0] == TEST
    assert ORIGINS[-1] + H <= len(data) and np.min(np.diff(CAL)) >= H


def test_lags(data):
    for j in [30, 500, 1100]:
        y = data.demand.to_numpy()[:j]
        assert np.allclose(
            lagrow(y),
            [data.lag_1[j], data.lag_7[j], y[-14], data.rolling_7[j], y[-28:].mean()],
        )


def test_origin_information(data, fit):
    o = ORIGINS[1]
    p, x, _ = trial(data, o, "Normal", 1, 7)
    altered = data.copy()
    altered.loc[o:, ["demand", "temperature", "humidity", "rainfall"]] += 9999
    p2, x2, _ = trial(altered, o, "Normal", 1, 7)
    pd.testing.assert_frame_equal(p, p2)
    pd.testing.assert_frame_equal(x, x2)
    assert "demand" not in x
    assert np.allclose(fit[0].scale.mean_, data.iloc[:TRAIN][EXOG].mean())


def test_shocks_and_weather(data):
    p, x, y = trial(data, TEST, "Normal", 1, 7)
    p2, x2, y2 = trial(data, TEST, "Unexpected shock", 1, 7)
    pd.testing.assert_frame_equal(x, x2)
    assert (y2[:7] > y[:7]).all() and np.allclose(y2[7:], y[7:])
    _, hot, h = trial(data, TEST, "Heatwave", 1, 3)
    assert (
        np.allclose(hot.temperature[:3] - x.temperature[:3], 5)
        and (h[:3] > y[:3]).all()
    )
    shifted, _, _ = trial(data, TEST + 30, "Distribution shift", 1, 7)
    assert (shifted.demand.tail(30) > data.demand.iloc[TEST : TEST + 30]).all()


@pytest.mark.parametrize("h", [1, 3, 7, 15])
def test_recursive(data, fit, h):
    p, x, _ = trial(data, TEST, "Normal", 1, 7)
    pred = fit[0].forecast(p, x.iloc[:h], MODELS)
    assert all(len(v) == h and np.isfinite(v).all() for v in pred.values())
    assert np.allclose(pred["Seasonal naive"], np.resize(p.demand.tail(7), h))
    assert np.allclose(pred["Persistence"], p.demand.iat[-1])


def test_saved_paths(data, fit):
    d = pd.read_parquet(ROOT / "artifacts/predictions-24.parquet")
    v = d[
        (d.state == STATES[0])
        & (d.scenario == "Normal")
        & (d.origin == data.date.iat[TEST - 1])
    ]
    p, x, _ = trial(data, TEST, "Normal", 1, 7)
    for m, path in fit[0].forecast(p, x, MODELS).items():
        np.testing.assert_allclose(path, v[v.model == m].pred, atol=0.001)
    assert (
        (d.lo95 <= d.lo80)
        & (d.lo80 <= d.pred)
        & (d.pred <= d.hi80)
        & (d.hi80 <= d.hi95)
    ).all()


def test_metrics():
    d = pd.DataFrame(
        dict(
            actual=[10, 20],
            pred=[12, 18],
            baseline=[14, 16],
            lo80=[10, 17],
            hi80=[14, 19],
            lo95=[9, 16],
            hi95=[15, 20],
        )
    )
    r = metrics(d)
    assert np.allclose(
        r[
            [
                "MAE",
                "RMSE",
                "Bias",
                "Skill",
                "R2",
                "MAPE",
                "WMAPE",
                "Coverage80",
                "Width80",
                "Coverage95",
                "Width95",
            ]
        ],
        [2, 2, 0, 50, 0.84, 15, 100 * 4 / 30, 50, 3, 100, 5],
    )


def test_repeated_fit(data):
    d = data.iloc[:200]
    a, b = Suite(d, 8), Suite(d, 8)
    p, x, _ = trial(data, 201, "Normal", 1, 7)
    paths = a.forecast(p, x, MODELS)
    for m, v in b.forecast(p, x, MODELS).items():
        np.testing.assert_allclose(v, paths[m])


def test_deployed_lstm_matches_pytorch(data, fit):
    """Check the exported gate weights against the reference torch sequence API."""
    import torch

    s, _ = fit
    p, future, _ = trial(data, TEST, "Heatwave", 1, 7)
    net = s.nets["Multivariate LSTM"]
    x = np.vstack(
        [s.scale.transform(p[EXOG].tail(13)), s.scale.transform(future[EXOG].head(1))]
    )
    y = p.demand.to_numpy()[-14:]
    pairs = np.column_stack([net.scaler.transform(y[:, None]), x])
    ref = torch.nn.LSTM(pairs.shape[1], 12, batch_first=True).double()
    with torch.no_grad():
        ref.weight_ih_l0.copy_(torch.from_numpy(net.w))
        ref.weight_hh_l0.copy_(torch.from_numpy(net.u))
        ref.bias_ih_l0.copy_(torch.from_numpy(net.b))
        ref.bias_hh_l0.zero_()
        hidden = ref(torch.from_numpy(pairs[None]))[0][0, -1].numpy()
    expected = (hidden.dot(net.out) + net.bias) * net.scaler.scale_[
        0
    ] + net.scaler.mean_[0]
    np.testing.assert_allclose(net.next(y, x), expected, rtol=1e-10)
