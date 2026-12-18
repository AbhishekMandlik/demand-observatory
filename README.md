# Demand Observatory

[![Synthetic demand spike and lagged forecast preview](https://abhishekmandlik.github.io/forecast-preview.png)](https://abhishekmandlik.github.io/#work)

**Benchmark takeaway:** On five synthetic grids, the multivariate LSTM averaged 280.51 MW MAE versus 376.91 MW for seasonal naive. SARIMAX interval coverage declined under the unexpected shock.

**Abhishek Mandlik · Independent computational demonstration**

An internship motivated the 15-day horizon. The simulator, models and evaluation were developed independently.

An interactive electricity-demand forecasting study across five synthetic southern Indian grids. How do statistical, machine learning and recurrent models respond to changing weather, seasonal patterns and unexpected load changes?

> This is an independent computational research demonstration inspired by my previous experience in electricity demand forecasting. All electricity demand observations, weather variables and experimental scenarios are synthetically generated. No proprietary company data, confidential information or internal software has been used. The results are illustrative and do not represent actual electricity demand forecasts or validated operational models.


[![Forecast API CI](https://github.com/AbhishekMandlik/demand-observatory/actions/workflows/forecast-api.yml/badge.svg)](https://github.com/AbhishekMandlik/demand-observatory/actions/workflows/forecast-api.yml)

[Live API docs](https://abhishek-demand-observatory-api.onrender.com/docs) · [Example forecast](https://abhishek-demand-observatory-api.onrender.com/v1/forecasts?horizon=3)

[Run the FastAPI service, build the container, or inspect the MLflow benchmark logs](reports/api.md).

## Run locally

Use Python 3.11. This benchmark was regenerated on macOS ARM64 with pinned scientific packages. The Linux x86-64 runtime installs the CPU-only XGBoost distribution. On macOS, XGBoost may require the Homebrew libomp runtime.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app reads the checked-in 7 MB benchmark and model parameters. Training is an offline operation. No API keys are used. To reproduce the study and tests from the project directory:

```sh
python -m pip install -r requirements-research.txt
python -m experiments.run
python -m pytest -q
```

To repeat the browser checks, start the app, install Chromium with `python -m playwright install chromium`, and run `APP_URL=http://127.0.0.1:8501 python tests/browser_smoke.py`. Set `CHROME_PATH` to use an existing Chrome executable. The script writes screenshots and checks the contents of downloaded files.

## Using the study

- **Research overview** introduces the question and compares five synthetic demand histories.
- **Synthetic data explorer** generates arbitrary integer seeds and noise settings. Explore dated subsets, paired temperature and demand, weekly decomposition and weather distributions. Download the selected rows.
- **Forecasting laboratory** issues a 1-, 3-, 7- or 15-day path at a selected origin. The history slider adjusts the displayed context. The lab supports both fitted seeds, 24 and 73.
- **Model comparison** shows every model, error by lead, calibration, origin variability, tree ablations and validation permutation importance.
- **Scenario robustness** compares matched origins and innovations. Change event intensity and duration while keeping model weights fixed.
- **Methodology & downloads** includes equations, modeling assumptions, the Python source and the full prediction-level evaluation files.


## Design and measured results

A state-specific simulator combines weather sensitivity, growth, weekly and annual cycles, calendar effects, autoregressive residuals and intermittent shocks. Train on 2020–2022 and calibrate lead-specific interval radii on 24 non-overlapping 2023 windows. Evaluate at 12 rolling origins in 2024 for five states and two seeds. Weather inputs are synthetic forecasts. Lagged targets advance recursively within each issued path.

Across all 1,800 normal-condition forecasted state-days per model, the multivariate LSTM averaged 280.51 MW MAE, SARIMAX 306.29 MW, seasonal naive 376.91 MW and the ARIMA–LSTM hybrid 384.56 MW. SARIMAX coverage for the nominal 95% band fell from 96.89% in normal conditions to 67.89% under the unexpected shock. The two seeds share a simulator, and error pooling in MW gives larger states more influence. The experiments cannot establish operational performance.

Read the [technical report](reports/study.md), [methodology and research references](reports/methods.md) and [two-minute demonstration script](reports/demo.md).

## Reproducibility and archiving

The experiment entry point writes 13 configurations × 6 scenarios × 12 origins × 15 leads × 5 states for each seed. Each Parquet row identifies the state, origin, date, lead, scenario, seed, model, actual, forecast, seasonal baseline and both intervals. Default interventions last seven days at unit severity. The persistent shift spans the test period. Predictions are stored at full precision. Small numerical differences across hardware or library builds are possible.

Use the source archive from the [GitHub release](https://github.com/AbhishekMandlik/demand-observatory/releases) to work with a fixed version of the code, reports, and checked-in benchmark. See the commands above to regenerate the benchmark from that source.

## Authorship and licensing

Abhishek Mandlik developed the research question and project brief. AI tools assisted with implementation, tests, experiment execution and documentation. The quantitative findings come from executed synthetic experiments. [Citation metadata](CITATION.cff)

The [MIT license](LICENSE) covers this project's original code, documentation and synthetic outputs. It permits reuse, modification and commercial redistribution with the copyright and permission notices intact. It provides no warranty. [MIT terms](https://opensource.org/license/mit)

Dependencies are installed separately under their own terms. Streamlit uses Apache 2.0, Plotly Python uses MIT, and NumPy, pandas, SciPy and scikit-learn use BSD-3-Clause. Statsmodels uses BSD terms. PyArrow and XGBoost use Apache 2.0. Offline tools include PyTorch (BSD-3-Clause), pytest (MIT) and Playwright (Apache 2.0). Package wheels can bundle components with additional licenses. Anyone redistributing dependencies should retain the applicable licenses and notices from each distribution. The repository includes no dependency wheels.

## Streamlit Community Cloud

[Open the public demo](https://demand-observatory-2mfjmn6sbm2nxum338fyw3.streamlit.app/). To deploy your own copy, use the repository root with entry point `app.py` and Python 3.11 or 3.14. The pinned Python 3.11 environment is recommended for reproducing the original benchmark. Only `requirements.txt` is needed. No secrets, account checks or external data services are required by the app.

Under **Settings → Sharing → Who can view this app**, select **This app is public and searchable**. Open the direct app URL in a signed-out private browser window, change a control and download a result. Share the direct URL only after that check passes. [Community Cloud sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) · [Dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
