# Forecasting daily average demand across five synthetic Indian grids

Independent computational study · Abhishek Mandlik · December 2026

## Abstract

Across five simulated states, two seeds and 12 held-out origins per state and seed, a multivariate LSTM had the lowest pooled normal-condition MAE at 281 MW. A hidden seven-day shock reduced SARIMAX nominal 95% coverage from 96.9% to 67.9%. These numerical results describe this simulation only.

## Motivation

A state-level demand forecast issued once for the next 15 days must handle changing weather, weekly cycles and surprises, with progressively less informative lagged demand. Previous electricity forecasting experience motivated a controlled comparison of model families.

## Synthetic methodology

Five years of daily data per state combine trend, weekly and annual seasonality, nonlinear heat and humidity effects, precipitation, calendar events, autocorrelation, measurement noise and occasional perturbations. Heat sensitivity changes gradually with time. All states, weather paths and interventions use independent synthetic generation. See [equations and assumptions](methods.md).

## Models and experimental design

Three baselines, three integrated autoregressions, XGBoost, two LSTMs and an additive ARIMA–LSTM hybrid use identical origins. Three companion tree fits omit feature groups. Train on 2020–2022, calibrate on 2023, evaluate on 12 origins in 2024 for each of seeds 24 and 73. Fixed parameters see updated observed histories at issue time. Forecast weather uses climatology and a decaying last observed anomaly. No model receives future demand within a forecast path.

## Evaluation results

Pooled normal-condition scores across all states, seeds and leads 1–15 follow. Positive skill denotes an improvement in MAE relative to seasonal naive.

| Model | MAE (MW) | RMSE (MW) | Skill (%) |
|---|---:|---:|---:|
| Multivariate LSTM | 280.51 | 370.84 | 25.58 |
| SARIMAX | 306.29 | 400.13 | 18.74 |
| LSTM | 364.35 | 479.03 | 3.33 |
| SARIMA | 365.37 | 493.39 | 3.06 |
| XGBoost | 376.44 | 481.54 | 0.12 |
| Seasonal naive | 376.91 | 504.46 | 0.00 |
| ARIMA–LSTM | 384.56 | 502.65 | −2.03 |
| ARIMA | 387.96 | 504.72 | −2.93 |
| Persistence | 396.28 | 513.51 | −5.14 |
| Weekday mean | 591.01 | 759.18 | −56.80 |

SARIMAX averaged 303.81 and 308.77 MW MAE on seeds 24 and 73. The hybrid slightly improved ARIMA but trailed both seasonal naive and standalone LSTM. Weekly recurrence gives seasonal naive a direct signal that the nonseasonal ARIMA must recover indirectly. The tree's history-only fit achieved 353.24 MW, history plus calendar 369.33 MW, and history plus weather 443.20 MW. More information did not uniformly improve generalization. Weather availability degrades after issuance, and the full tree underpredicted by 303 MW on average.

## Robustness analysis

For SARIMAX, MAE moved from 306.29 MW under normal conditions to 348.79 MW under heatwave, 310.79 MW under festival, 295.75 MW under monsoon disruption, 463.90 MW under persistent shift and 723.70 MW under hidden shock. Each comparison reuses the underlying innovations. Seven shock days within each 15-day path created a pooled bias of −571.06 MW. An intervention can reduce error on this sample, as the monsoon result illustrates.

## Uncertainty analysis

Lead-specific symmetric bands use ordered absolute errors from 24 prior, non-overlapping validation origins. SARIMAX normal-condition coverage was 80.44% and 96.89% at nominal 80% and 95%, with average widths of 987 and 1,941 MW. Hidden shocks reduced coverage to 46.94% and 67.89%. Width stays fixed for a given model, lead, state and seed, which explains why these bands cannot anticipate an unannounced level change.

## Limitations

The weather model knows simulator climatology. Both seeds share structural assumptions. State aggregates weight observations equally in MW, giving larger grids more influence on MAE. The design covers one test year, fixed hyperparameters and a small calibration sample. Open-loop episode scenarios measure sensitivity to imposed changes. Neither operational transfer nor statistical significance has been established.

## Conclusion

The multivariate LSTM benefited from exogenous inputs in this experiment. The hybrid's slight improvement over ARIMA was insufficient to establish an advantage over a weekly benchmark. A forecast's normal-condition interval coverage gave little assurance under hidden shocks.

## References and status

[Methods and references](methods.md). This independent synthetic study has not undergone peer review or operational validation.

OpenAI Codex assisted with software development, testing, experiment execution and documentation. The data and analysis are independent of the internship that motivated the forecast horizon.
