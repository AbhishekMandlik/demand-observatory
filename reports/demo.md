# Two-minute demonstration script

**0:00–0:20 · Research overview**

I’m Abhishek Mandlik. During my internship, I forecast demand for southern Indian states up to fifteen days ahead. I built this independent study to ask when weather and demand history help a forecast, and what happens when the relationship changes.

**0:20–0:40 · Synthetic data explorer**

These are five simulated grids. Each has its own growth rate and sensitivity to heat. Weekends, monsoon weather and occasional shocks affect demand. In this temperature plot, load tends to rise on hot days, but similar temperatures can produce quite different outcomes. That variation is part of what each model has to learn.

**0:40–1:00 · Forecasting laboratory**

Here I select a state and issue a fifteen-day forecast. Left of the dotted line is the history available on that date. To the right are the forecast and the observations held back for evaluation. The model gets a synthetic weather forecast. It must carry its own demand predictions forward. The shaded bands come from errors measured in the previous year.

**1:00–1:25 · Model comparison**

Across five states, twelve test origins and two seeds, the multivariate LSTM averaged about 281 megawatts of absolute error. Repeating the previous week averaged 377. The hybrid averaged 385. Adding a residual network helped ARIMA slightly, but the weekly benchmark was still stronger.

**1:25–1:47 · Scenario robustness**

Now I introduce a hidden demand shock. The future load changes, but the model receives no warning. Across the study, SARIMAX's nominal 95 percent interval covered about 97 percent of observations under normal conditions and only 68 percent under shock. A calibrated forecast in one regime can become unreliable in another.

**1:47–2:00 · Methodology and downloads**

These independent simulations use no proprietary data. OpenAI Codex assisted with implementation and testing. Operational reliability would require validation on real observations.
