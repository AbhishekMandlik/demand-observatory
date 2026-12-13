"""Run from project root with python -m experiments.run."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from src.simulation import STATES, SCENARIOS, TRAIN, TEST, EXOG, simulate
from src.models import Suite, lagrow, LAGS
from src.evaluation import calibrate, evaluate
from src.storage import ROOT, save


def run():
    folder = ROOT / "artifacts"
    scores = []
    for seed in [24, 73]:
        results = []
        for state in STATES:
            print(seed, state, flush=True)
            data = simulate(state, seed)
            s = Suite(data.iloc[:TRAIN], seed)
            radii = calibrate(data, s)
            save(folder / str(seed) / state, s, radii)
            val = data.iloc[TRAIN:TEST]
            y = data.demand.to_numpy()
            x = np.column_stack(
                [[lagrow(y[:j]) for j in range(TRAIN, TEST)], val[EXOG]]
            )
            pi = permutation_importance(
                s.trees["XGBoost"],
                x,
                val.demand,
                scoring="neg_mean_absolute_error",
                n_repeats=5,
                random_state=seed,
            )
            scores.extend(
                dict(seed=seed, state=state, feature=k, increase_mae=v)
                for k, v in zip(LAGS + EXOG, pi.importances_mean)
            )
            for scenario in SCENARIOS:
                results.append(evaluate(data, s, radii, scenario).assign(seed=seed))
        pd.concat(results).to_parquet(
            folder / f"predictions-{seed}.parquet", index=False
        )
    pd.DataFrame(scores).to_csv(folder / "importance.csv", index=False)


if __name__ == "__main__":
    run()
