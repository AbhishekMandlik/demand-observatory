### Synthetic demand process

The target is daily average electrical load in MW. Each state has its own base load, warming response, annual phase and growth. With time in years, degree days C = max(T − 24, 0), humidity U in percent and rain R in mm, the cooling term for state index i is

$$
(24+3i) C^{1.55}(0.8+U/170)(1+0.025t)-(2+i)R.
$$

Demand adds linear growth, annual and weekly harmonics, weekend and holiday reductions, festival increases, an AR(1) disturbance with coefficient 0.62, measurement noise and occasional shocks. Temperature follows a seasonal mean with persistent innovations. Monsoon months change the mean weather. The illustrative festival schedule does not track actual celebrations. Daily minimum and maximum temperatures bracket the simulated daily mean.

### Forecast design

Each seed generates 1,827 dates per state. Training covers 2020–2022, calibration covers 2023, and evaluation covers 2024. Twelve test origins are spaced 30 days apart. Models keep their training parameters and update their observed histories at each origin. All published horizon scores pool leads 1 through H unless marked “exact lead.” The 15-day forecast uses a single issuance. On days 2–15, autoregressive inputs come from the model's own path.

The synthetic weather forecast begins with the last observed deviation from climatology and decays it by 0.65 per lead day. Rain forecasts are bounded below by zero and humidity by 0–100%. Calendar features and climatology are known. Future weather innovations and target observations remain withheld. Training uses observed weather, so deployment with weather forecasts introduces an intentional mismatch. Scaling uses training observations only. Hyperparameters were fixed before backtesting.

### Forecast models

Persistence holds yesterday's demand fixed. Seasonal naive repeats the last observed week. Weekday mean uses the training mean for the future weekday. ARIMA(1,1,0) models first differences with drift. SARIMA(1,0,0)×(0,1,0)₇ models weekly differences with an AR(1) error. SARIMAX adds standardized weather, calendar and trend regressors before differencing. Conditional least squares estimates these models with a bounded AR coefficient. Differencing cancels weekly predictors and turns linear time into a constant absorbed by drift. Such columns are excluded from estimation.

XGBoost uses exact split search and 90 depth-three trees, a 0.065 learning rate, lags 1, 7 and 14, trailing means of 7 and 28 days, and selected exogenous variables. Four matched fits measure the effect of removing weather or calendar inputs. The calendar group includes seasonality and time. Permutation scores provide individual feature sensitivity.

Each LSTM has a 14-step input sequence, 12 hidden units and a linear output. CPU PyTorch fits it for 12 epochs using Adam, batches of 96 and squared error. Each sequence pairs lagged demand with covariates for the day being predicted. The hybrid fits a third LSTM to training one-step ARIMA residuals, then recursively forecasts residuals and adds them to the independently evolved ARIMA path. The app loads numeric gate weights and XGBoost JSON for inference.

### Scenarios and uncertainty

At each test origin, an acute event lasts seven days by default. A unit heatwave raises temperature by 5 °C. Monsoon disruption cools temperatures by 2 °C and increases rain and humidity. A known festival changes the event flag and adds net load. A hidden shock adds 16% of mean training demand. The persistent shift changes the level and cooling coefficient from the first day of 2024, including the observed history at later origins.

For each state, model, seed and lead, take absolute forecast errors from 24 non-overlapping 15-day validation windows. The interval radius at nominal coverage q is the ordered error at rank ceil(25q), counting from one. Add and subtract this radius from the point forecast. These are marginal lead-wise intervals. The 95% radius uses the largest calibration error. Serial dependence, small samples and distribution shifts limit coverage. Coverage of a whole trajectory is a different estimand.

### Evaluation

MAE and RMSE are in MW. Positive bias means overprediction. MAPE averages daily absolute percentage errors. WMAPE divides total absolute error by total absolute demand. Skill is 100 × (1 − model MAE / seasonal naive MAE) on matched observations. R² uses the selected sample mean and is undefined for a single target. Pooled R² also captures differences between state baselines. Each interval's coverage and mean width are measured on withheld outcomes.

### References

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. [Forecast evaluation and cross-validation](https://otexts.com/fpp3/toolbox.html)
- Hochreiter and Schmidhuber (1997). [Long short-term memory](https://doi.org/10.1162/neco.1997.9.8.1735)
- Chen and Guestrin (2016). [XGBoost](https://doi.org/10.1145/2939672.2939785)
- Lei et al. (2018). [Distribution-free predictive inference for regression](https://doi.org/10.1080/01621459.2017.1307116)
