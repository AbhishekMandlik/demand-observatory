from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import STL
from src.simulation import (
    STATES,
    SCENARIOS,
    TRAIN,
    TEST,
    ORIGINS,
    DISCLAIMER,
    WEATHER,
    simulate,
    trial,
)
from src.models import MODELS, GROUPS
from src.evaluation import evaluate, metrics, summary
from src.storage import ROOT, load

st.set_page_config(page_title="Demand Observatory", layout="wide", page_icon="∿")
st.markdown(
    """<style>
.block-container{max-width:1300px;padding-top:2.6rem;padding-bottom:3rem}
h1,h2,h3{font-family:Georgia,serif!important;font-weight:500!important;letter-spacing:-.035em}
h1{font-size:clamp(2.5rem,4vw,4.3rem)!important;line-height:1.05!important}
[data-testid=stSidebar]{border-right:1px solid #d4d9cf}
[data-testid=stSidebar] h2{font-size:1.7rem}
.kicker{color:#227569;font:600 .73rem monospace;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.8rem}
.brand{font:600 1.5rem Georgia;color:#12493e;margin:1rem 0 .5rem}
.note{background:#e8eee5;border-left:3px solid #48775d;padding:.8rem 1rem;font-size:.85rem;line-height:1.5;color:#304b40}
</style>""",
    unsafe_allow_html=True,
)
PAGES = [
    "Research overview",
    "Synthetic data explorer",
    "Forecasting laboratory",
    "Model comparison",
    "Scenario robustness",
    "Methodology & downloads",
]
palette = ["#06796e", "#b86531", "#4763a3", "#928144", "#88587e"]
st.sidebar.markdown(
    '<div class="brand">∿ Demand Observatory</div>', unsafe_allow_html=True
)
st.sidebar.caption("Electricity forecasting research")
page = st.sidebar.radio("Workspace", PAGES)
st.sidebar.divider()
st.sidebar.caption("Independent study · Synthetic observations")
st.markdown(
    '<div class="kicker">Power systems &nbsp; / &nbsp; Computational study</div>',
    unsafe_allow_html=True,
)
st.caption(
    "Abhishek Mandlik · Independent computational study · AI tools assisted with software, tests and documentation."
)
st.title("Forecasting electricity demand" if page == PAGES[0] else page)
st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)


@st.cache_data(max_entries=24)
def dataset(state, seed, noise=1.0):
    return simulate(state, seed, noise)


@st.cache_resource
def fitted(state, seed):
    return load(ROOT / "artifacts" / str(seed) / state)


@st.cache_data
def records():
    return pd.concat(
        [
            pd.read_parquet(ROOT / "artifacts" / f"predictions-{s}.parquet")
            for s in [24, 73]
        ],
        ignore_index=True,
    )


@st.cache_data(max_entries=24)
def stress(state, seed, scenario, severity, duration):
    s, r = fitted(state, seed)
    return evaluate(
        dataset(state, seed), s, r, scenario, severity, duration, models=MODELS
    )


def chart(fig, height=345):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(color="#27423b"),
        margin=dict(l=12, r=16, t=18, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1, x=0),
        colorway=palette,
    )
    fig.update_yaxes(gridcolor="#dce1d8")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def choose_seed(col):
    return col.selectbox("Simulation seed", [24, 73])


def horizon(col):
    return col.selectbox("Forecast horizon (days)", [1, 3, 7, 15], index=3)


def table(df):
    st.dataframe(df.round(2), hide_index=True, width="stretch")


def csv(label, df, name):
    st.download_button(
        label, df.to_csv(index=False).encode(), name, "text/csv", on_click="ignore"
    )


if page == PAGES[0]:
    st.write(
        "Grid operators plan how much electricity to supply before they know what households, businesses and industry will use. Hot weather can increase air-conditioning demand, while holidays and weekends can change when people use power."
    )
    a, b, c = st.columns(3)
    a.markdown(
        "**Inputs**  \nEarlier demand, calendar information and simulated weather forecasts. Each model uses a different subset."
    )
    b.markdown(
        "**Output**  \nOne forecast of daily average demand per day, in megawatts (MW), up to 15 days ahead."
    )
    c.markdown(
        "**Read the chart**  \nIn the laboratory, the forecast line shows what the model expects. The shaded intervals show a range of plausible outcomes."
    )
    st.info(
        "Start in **Forecasting laboratory**. Pick a state and keep the default 15-day forecast. Compare the model's line with the simulated demand, then try the same model in **Scenario robustness** to see what changes during a heatwave."
    )
    st.markdown("### Which forecasts hold up when demand changes?")
    st.write(
        "Across five synthetic southern Indian grids, compare how statistical, boosted-tree and recurrent models respond to changing weather, weekly routines and unexpected changes in demand."
    )
    a, b, c = st.columns(3)
    a.metric("Simulated states", "5")
    b.metric("Forecast models", "10")
    c.metric("Longest forecast", "15 days")
    st.subheader("Five years of daily average demand")
    st.caption("Monthly means in MW · Seed 24 · Hover to compare the simulated grids.")
    monthly = pd.concat(
        [
            dataset(s, 24).set_index("date").demand.resample("MS").mean().rename(s)
            for s in STATES
        ],
        axis=1,
    )
    chart(
        px.line(
            monthly,
            labels={
                "value": "Daily average demand (MW)",
                "date": "",
                "variable": "State",
            },
            color_discrete_sequence=palette,
        )
    )
    st.subheader("Research motivation")
    st.write(
        "Abhishek Mandlik studied Electrical Engineering with a Computer Science minor at IIT Gandhinagar. A 2024 internship forecasting electricity demand for southern Indian states motivated this independent study and its 15-day forecast horizon. The models and results were developed separately from that internship."
    )
    st.write(
        "The experiment fits models on 2020–2022, calibrates forecast bands on 2023 and tests fixed models from rolling origins in 2024. The forecasting laboratory follows a single issue date. Model comparison pools errors across origins, and Scenario robustness repeats the same experiment under a controlled intervention."
    )

elif page == PAGES[1]:
    st.write(
        "Explore how demand varies with weather, season and day of the week. Select a state and date range to see the simulated measurements behind the forecasts."
    )
    a, b, c = st.columns(3)
    state = a.selectbox("State", STATES)
    seed = b.number_input("Generator seed", 0, 2**31 - 1, 24)
    noise = c.slider("Residual noise multiplier", 0.5, 2.0, 1.0, 0.1)
    d = dataset(state, seed, noise)
    bounds = st.date_input(
        "Observation range",
        (d.date.iat[0], d.date.iat[-1]),
        min_value=d.date.iat[0],
        max_value=d.date.iat[-1],
    )
    if len(bounds) != 2:
        st.info("Choose an end date to display the interval.")
        st.stop()
    g = d[d.date.dt.date.between(*bounds)]
    st.subheader("Daily average demand")
    chart(px.line(g, x="date", y="demand", labels={"demand": "MW", "date": ""}))
    a, b = st.columns(2)
    with a:
        st.subheader("Temperature response")
        chart(
            px.scatter(
                g,
                x="temperature",
                y="demand",
                color="humidity",
                opacity=0.6,
                labels={
                    "temperature": "Daily mean (°C)",
                    "demand": "MW",
                    "humidity": "RH (%)",
                },
                color_continuous_scale="Teal",
            )
        )
    with b:
        st.subheader("Weather distribution")
        var = st.selectbox(
            "Weather variable",
            WEATHER[:3],
            format_func=lambda x: {
                "temperature": "Mean temperature (°C)",
                "humidity": "Relative humidity (%)",
                "rainfall": "Rainfall (mm)",
            }[x],
        )
        chart(px.histogram(g, x=var, nbins=30))
    a, b = st.columns(2)
    for col, k, label in [
        (a, "day_of_week", "Weekday profile"),
        (b, "month", "Monthly profile"),
    ]:
        with col:
            st.subheader(label)
            chart(
                px.bar(
                    g.groupby(k, as_index=False).demand.mean(),
                    x=k,
                    y="demand",
                    labels={
                        "demand": "Mean MW",
                        "day_of_week": "Weekday (Monday = 0)",
                        "month": "Month",
                    },
                ),
                250,
            )
    st.subheader("Weekly seasonal decomposition")
    if len(g) >= 28:
        fit = STL(g.demand.to_numpy(), period=7, robust=True).fit()
        component = st.radio(
            "Component", ["Trend", "Weekly", "Remainder"], horizontal=True
        )
        chart(
            px.line(
                x=g.date,
                y={"Trend": fit.trend, "Weekly": fit.seasonal, "Remainder": fit.resid}[
                    component
                ],
                labels={"x": "", "y": "MW"},
            )
        )
        st.caption(
            "Descriptive STL uses the selected interval on both sides of a date. Forecast models never use this decomposition."
        )
    else:
        st.info("Select at least 28 days for weekly decomposition.")
    csv("Download selected observations", g, "synthetic-demand.csv")

elif page == PAGES[2]:
    st.write(
        "Read this from left to right. History shows what the model knew when it issued the forecast. The forecast and actual lines show what it expected and what the simulator produced afterward."
    )
    a, b, c, dcol = st.columns(4)
    state = a.selectbox("State", STATES)
    model = b.selectbox("Model", MODELS, index=5)
    h = horizon(c)
    seed = choose_seed(dcol)
    d = dataset(state, seed)
    a, b, c = st.columns(3)
    scenario = a.selectbox("Scenario", SCENARIOS)
    o = b.selectbox(
        "Forecast origin",
        list(ORIGINS),
        format_func=lambda n: str(d.date.iat[n - 1].date()),
    )
    window = c.slider("History displayed (days)", 14, 180, 60)
    s, r = fitted(state, seed)
    g = evaluate(d, s, r, scenario, origins=[o], models=[model]).query(
        "model==@model and lead<=@h"
    )
    past, _, _ = trial(d, o, scenario, 1, 7)
    st.subheader(f"{state} · {h}-day forecast")
    st.caption(
        "Issued after the origin day's observation. The forecast advances without access to any subsequent demand."
    )
    fig = go.Figure()
    for level, fill in [(95, "rgba(23,134,118,.12)"), (80, "rgba(23,134,118,.22)")]:
        if h == 1:
            fig.add_scatter(
                x=[g.date.iat[0]] * 2,
                y=[g[f"lo{level}"].iat[0], g[f"hi{level}"].iat[0]],
                mode="lines",
                line=dict(color=fill, width=14),
                name=f"{level}% interval",
            )
            continue
        fig.add_scatter(
            x=g.date, y=g[f"hi{level}"], mode="lines", line_width=0, showlegend=False
        )
        fig.add_scatter(
            x=g.date,
            y=g[f"lo{level}"],
            fill="tonexty",
            fillcolor=fill,
            mode="lines",
            line_width=0,
            name=f"{level}% interval",
        )
    fig.add_scatter(
        x=past.date.tail(window),
        y=past.demand.tail(window),
        name="Observed history",
        line_color="#7a8983",
    )
    fig.add_scatter(
        x=g.date,
        y=g.actual,
        name="Withheld demand",
        mode="lines+markers",
        line_color=palette[1],
    )
    fig.add_scatter(
        x=g.date, y=g.pred, name=model, mode="lines+markers", line_color=palette[0]
    )
    fig.add_vline(x=past.date.iat[-1], line_dash="dot")
    fig.update_yaxes(title="Daily average demand (MW)")
    chart(fig)
    table(metrics(g).to_frame().T)
    st.caption(
        "MAE, RMSE, bias and interval widths in MW. Bias = forecast minus actual. Skill, percentage errors and coverage in %. R² requires variation in the target."
    )
    st.subheader("Forecast residuals")
    chart(
        px.bar(
            g,
            x="lead",
            y=g.actual - g.pred,
            labels={"lead": "Lead (days)", "y": "Actual − forecast (MW)"},
        ),
        230,
    )
    csv("Download this forecast", g, "forecast.csv")

elif page == PAGES[3]:
    st.write(
        "Compare forecasts made for the same dates. Lower average error means the forecast was closer to the simulated demand. Positive skill means it beat the reference forecast that repeats the previous week."
    )
    a, b, c, dcol = st.columns(4)
    state = a.selectbox("State", ["All states"] + STATES)
    seed = b.selectbox("Seed", ["Both seeds", 24, 73])
    scenario = c.selectbox("Scenario", SCENARIOS)
    h = horizon(dcol)
    g = records().query("scenario==@scenario")
    if state != "All states":
        g = g[g.state == state]
    if seed != "Both seeds":
        g = g[g.seed == seed]
    main = g[g.model.isin(MODELS)]
    selected = main[main.lead <= h]
    st.subheader("Forecast leaderboard")
    st.caption(
        f"All leads 1–{h} pooled across selected origins. Each forecasted state-day has equal weight. Positive skill means lower MAE than seasonal naive."
    )
    ranked = summary(selected, ["model"]).sort_values("MAE")
    table(ranked)
    model = st.selectbox(
        "Inspect model", MODELS, index=MODELS.index(ranked.model.iat[0])
    )
    m = main[main.model == model]
    a, b = st.columns(2)
    with a:
        st.subheader("Error by exact lead")
        chart(
            px.line(
                summary(m, ["lead"]),
                x="lead",
                y="MAE",
                markers=True,
                labels={"lead": "Lead (days)", "MAE": "MAE (MW)"},
            )
        )
    with b:
        st.subheader("Error by state")
        chart(
            px.bar(
                summary(m[m.lead <= h], ["state"]),
                x="state",
                y="MAE",
                labels={"MAE": "MAE (MW)"},
            )
        )
    v = m[m.lead <= h].copy()
    a, b = st.columns(2)
    with a:
        st.subheader("Actual versus forecast")
        fig = px.scatter(
            v,
            x="actual",
            y="pred",
            color="state",
            opacity=0.45,
            labels={"actual": "Actual (MW)", "pred": "Forecast (MW)"},
        )
        lo, hi = v[["actual", "pred"]].min().min(), v[["actual", "pred"]].max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line_dash="dot")
        chart(fig)
    with b:
        st.subheader("Residual distribution")
        chart(
            px.histogram(v, x=v.actual - v.pred, labels={"x": "Actual − forecast (MW)"})
        )
    st.subheader("Variation across backtests")
    by_origin = summary(v, ["state", "seed", "origin"])
    st.caption(
        "Mean and standard deviation of the per-origin MAE within each state and seed (MW)."
    )
    table(
        by_origin.groupby(["state", "seed"])
        .MAE.agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    with st.expander("Scores at each issue date"):
        table(by_origin)
    st.subheader("XGBoost feature ablation")
    table(
        summary(g[g.model.isin(GROUPS) & (g.lead <= h)], ["model"]).sort_values("MAE")
    )
    imp = pd.read_csv(ROOT / "artifacts/importance.csv")
    if state != "All states":
        imp = imp[imp.state == state]
    if seed != "Both seeds":
        imp = imp[imp.seed == seed]
    st.caption(
        "One-step permutation importance on observed validation inputs. The score is the average increase in MAE over five shuffles. Correlation and broken temporal ordering limit interpretation."
    )
    chart(
        px.bar(
            imp.groupby("feature", as_index=False)
            .increase_mae.mean()
            .sort_values("increase_mae"),
            x="increase_mae",
            y="feature",
            orientation="h",
            labels={"increase_mae": "Increase in validation MAE (MW)"},
        ),
        500,
    )
    csv("Download leaderboard", ranked, "leaderboard.csv")

elif page == PAGES[4]:
    st.write(
        "Try a heatwave or a sudden jump in demand. See how far forecasts moved from the simulated outcome and how often the shaded ranges captured it."
    )
    a, b, c = st.columns(3)
    state = a.selectbox("State", STATES)
    seed = choose_seed(b)
    scenario = c.selectbox("Intervention", SCENARIOS[1:])
    a, b, c = st.columns(3)
    severity = a.slider("Severity multiplier", 0.25, 2.0, 1.0, 0.25)
    duration = b.slider(
        "Event duration (days)", 1, 15, 7, disabled=scenario == "Distribution shift"
    )
    h = horizon(c)
    st.caption(
        "Acute events begin on the first forecast day at each origin. The distribution shift persists from the start of 2024. Models receive calendar and issued weather inputs. The unexpected demand shock is hidden."
    )
    ref = records().query(
        "state==@state and seed==@seed and scenario=='Normal' and lead<=@h and model in @MODELS"
    )
    if severity == 1 and duration == 7:
        g = records().query(
            "state==@state and seed==@seed and scenario==@scenario and lead<=@h and model in @MODELS"
        )
    else:
        g = stress(state, seed, scenario, severity, duration).query("lead<=@h")
    both = summary(pd.concat([ref, g]), ["scenario", "model"])
    st.subheader("Error under intervention")
    chart(
        px.bar(
            both,
            x="model",
            y="MAE",
            color="scenario",
            barmode="group",
            labels={"MAE": "MAE (MW)", "model": ""},
        )
    )
    left, right = [
        x.set_index("model")
        for x in [both[both.scenario == "Normal"], both[both.scenario == scenario]]
    ]
    table(
        pd.DataFrame(
            {
                "Stressed MAE": right.MAE,
                "Δ MAE": right.MAE - left.MAE,
                "Stressed bias": right.Bias,
                "Δ bias": right.Bias - left.Bias,
                "80% coverage": right.Coverage80,
                "Δ 80% (pp)": right.Coverage80 - left.Coverage80,
                "95% coverage": right.Coverage95,
                "Δ 95% (pp)": right.Coverage95 - left.Coverage95,
            }
        )
        .sort_values("Stressed MAE")
        .reset_index()
    )
    csv("Download paired scenario scores", both, "scenario-scores.csv")

else:
    st.write(
        "This page describes how the simulator, forecasting models and evaluation were built. Download the Python source or forecast records to reproduce the analysis."
    )
    st.markdown((ROOT / "reports/methods.md").read_text())
    st.subheader("Reproduce the study")
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name in [
            "app.py",
            "src/__init__.py",
            "src/models.py",
            "src/evaluation.py",
            "src/storage.py",
            "src/simulation.py",
            "experiments/__init__.py",
            "experiments/run.py",
            "tests/test_research.py",
            "tests/browser_smoke.py",
            "requirements.txt",
            "requirements-research.txt",
            "CITATION.cff",
            "README.md",
            "LICENSE",
            "reports/demo.md",
            "reports/study.md",
            "reports/methods.md",
            ".streamlit/config.toml",
        ]:
            z.writestr(name, (ROOT / name).read_bytes())
    st.download_button(
        "Download Python source",
        buf.getvalue(),
        "demand-observatory-source.zip",
        "application/zip",
        on_click="ignore",
    )
    for seed in [24, 73]:
        f = ROOT / "artifacts" / f"predictions-{seed}.parquet"
        st.download_button(
            f"Download evaluation paths · seed {seed}",
            f.read_bytes(),
            f.name,
            "application/octet-stream",
            on_click="ignore",
        )
    st.download_button(
        "Download technical report",
        (ROOT / "reports/study.md").read_bytes(),
        "study.md",
        on_click="ignore",
    )
