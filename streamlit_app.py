"""Interactive demo: demand forecasting and inventory optimisation.

Run locally: streamlit run streamlit_app.py
All numbers come from the same pipeline as main.py (src/pipeline.py)
applied to the real UCI Online Retail daily demand series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inventory import safety_stock
from src.models import recursive_future_forecast
from src.pipeline import run_forecasts, run_inventory, service_level_sweep

NAVY, TEAL, AMBER, GREY = "#1B3A5C", "#1F8A8A", "#E0A526", "#8A94A6"
st.set_page_config(page_title="Demand Forecasting and Inventory Optimisation",
                   layout="wide")


@st.cache_resource(show_spinner="Fitting forecasting models...")
def load_result():
    return run_forecasts()


@st.cache_data(show_spinner=False)
def sweep_cached(lead_time, holding, stockout, order, model_name):
    return service_level_sweep(load_result(), lead_time, holding,
                               stockout, order, model_name)


def layout(fig, title, y_title):
    fig.update_layout(title=title, yaxis_title=y_title, template="plotly_white",
                      legend=dict(orientation="h", y=-0.18), height=430,
                      margin=dict(l=40, r=20, t=50, b=60))
    return fig


r = load_result()
scores = r["scores"]

st.title("Supply Chain Demand Forecasting and Inventory Optimisation")
st.markdown(
    "Daily demand from the **UCI Online Retail** dataset (a UK online retailer, "
    "December 2010 to December 2011), forecast with seven models and turned into "
    "reorder decisions. Change the assumptions in the sidebar and every chart "
    "and cost updates. Costs are illustrative planning assumptions, so savings "
    "are simulation results under those assumptions, not observed savings."
)

with st.sidebar:
    st.header("Assumptions")
    model_name = st.selectbox(
        "Forecast model for inventory policy",
        options=list(r["forecasts"].keys()),
        index=list(r["forecasts"].keys()).index(r["best_name"]),
        help="Holt-Winters had the lowest MAE on the 56-day test period.",
    )
    horizon = st.slider("Forecast horizon beyond the data (days)", 7, 56, 28, step=7)
    service_pct = st.slider("Target cycle service level (%)", 80.0, 99.5, 95.0, step=0.5)
    lead_time = st.slider("Lead time (days)", 1, 21, 7)
    holding = st.number_input("Holding cost (£ per unit per day)",
                              0.0, 0.05, 0.005, step=0.001, format="%.3f")
    stockout = st.number_input("Stockout cost (£ per lost unit)",
                               0.0, 10.0, 1.0, step=0.25)
    order_cost = st.number_input("Fixed cost per order (£)", 0.0, 5000.0, 750.0, step=50.0)
    st.caption("Test period: 15 October to 9 December 2011, the pre-Christmas "
               "peak. Mean demand there was far above the training mean, "
               "which is exactly when fixed reorder points fail.")

inv = run_inventory(r, lead_time, service_pct / 100, holding, stockout,
                    order_cost, model_name)
best = scores[model_name]

st.subheader("Headline results for the selected settings")
cols = st.columns(5)
cols[0].metric("Model MAE (test)", f"{best['mae']:,.0f} units/day",
               help="Mean absolute error, one-step-ahead, 56 test days.")
cols[1].metric("Safety stock (forecast)", f"{inv['ss_forecast']:,.0f} units",
               help="z x forecast error std x sqrt(lead time).")
cols[2].metric("Reorder point (fixed)", f"{inv['rop_fixed']:,.0f} units",
               help="Mean lead-time demand from the training period plus safety stock.")
cols[3].metric("Simulated total cost", f"£{inv['forecast']['total_cost']:,.0f}",
               delta=f"£{inv['fixed']['total_cost'] - inv['forecast']['total_cost']:,.0f} "
                     "below fixed policy", delta_color="inverse")
cols[4].metric("Fill rate (forecast policy)", f"{inv['forecast']['fill_rate_pct']:.1f}%",
               delta=f"{inv['forecast']['fill_rate_pct'] - inv['fixed']['fill_rate_pct']:+.1f} "
                     "points vs fixed")

# Actual vs forecast, plus future horizon with an interval.
test = r["test"]
future_dates = pd.date_range(r["y"].index[-1] + pd.Timedelta(days=1),
                             periods=horizon, freq="D")
model_obj = r["models"].get(model_name)
future = recursive_future_forecast(r["y"], model_obj, horizon, model_name, r["hw"])
sigma = np.sqrt(scores[model_name]["rmse"] ** 2)
steps = np.arange(1, horizon + 1)
upper = future + 1.96 * sigma * np.sqrt(steps)
lower = np.maximum(0.0, future - 1.96 * sigma * np.sqrt(steps))

fig = go.Figure()
fig.add_trace(go.Scatter(x=test.index, y=test.values, name="Actual (test)",
                         line=dict(color=NAVY, width=2.5)))
fig.add_trace(go.Scatter(x=test.index, y=r["forecasts"][model_name],
                         name=f"{model_name} forecast (one-step-ahead)",
                         line=dict(color=TEAL, width=2)))
fig.add_trace(go.Scatter(x=future_dates, y=upper, name="95% interval",
                         line=dict(color=GREY, width=0), showlegend=True))
fig.add_trace(go.Scatter(x=future_dates, y=lower, fill="tonexty",
                         fillcolor="rgba(31,138,138,0.18)",
                         line=dict(color=GREY, width=0), name="Interval lower",
                         showlegend=False))
fig.add_trace(go.Scatter(x=future_dates, y=future,
                         name=f"Future forecast ({horizon} days)",
                         line=dict(color=AMBER, width=2.5, dash="dash")))
st.plotly_chart(layout(fig, "Actual vs forecast, with future horizon and interval",
                       "Units per day"), width="stretch")
st.caption("The interval widens with horizon using the test RMSE and a "
           "square-root-of-horizon rule. It is an approximate planning "
           "interval, not a calibrated probabilistic forecast.")

left, right = st.columns(2)
with left:
    fig = go.Figure()
    for label, key, colour in [("Fixed reorder point", "fixed", GREY),
                               ("Trailing 28-day average", "trailing", AMBER),
                               ("Forecast-driven", "forecast", TEAL)]:
        fig.add_trace(go.Scatter(x=test.index, y=inv[key]["levels"], name=label,
                                 line=dict(color=colour, width=2)))
    st.plotly_chart(layout(fig, "Simulated stock on hand over the test period",
                           "Units on hand"), width="stretch")
with right:
    sweep = sweep_cached(lead_time, holding, stockout, order_cost, model_name)
    fig = go.Figure()
    for policy, colour in [("Fixed reorder point", GREY), ("Forecast-driven", TEAL)]:
        sub = sweep[sweep["policy"] == policy]
        fig.add_trace(go.Scatter(x=sub["service_level_pct"], y=sub["total_cost"],
                                 name=policy, mode="lines+markers",
                                 line=dict(color=colour, width=2.5)))
    fig.add_vline(x=service_pct, line=dict(color=AMBER, dash="dash"))
    st.plotly_chart(layout(fig, "Service level vs simulated total cost trade-off",
                           "Total cost (£)"), width="stretch")

st.subheader("Model comparison (56-day test period, one-step-ahead)")
score_df = pd.DataFrame(scores).T.sort_values("mae")[
    ["mae", "rmse", "smape_pct", "mape_pct_nonzero", "bias"]]
score_df.columns = ["MAE", "RMSE", "sMAPE (%)", "MAPE % (non-zero days)", "Bias"]
st.dataframe(score_df.round(1), width="stretch")

st.subheader("Inventory policy comparison (same costs, same starting stock)")
rows = []
for label, key in [("Fixed reorder point", "fixed"),
                   ("Trailing 28-day average", "trailing"),
                   ("Forecast-driven", "forecast")]:
    d = inv[key]
    rows.append({"Policy": label, "Total cost (£)": round(d["total_cost"]),
                 "Holding (£)": round(d["holding_cost"]),
                 "Stockout (£)": round(d["stockout_cost_total"]),
                 "Ordering (£)": round(d["ordering_cost"]),
                 "Orders": d["orders"], "Lost units": round(d["lost_units"]),
                 "Fill rate (%)": round(d["fill_rate_pct"], 2),
                 "Average stock (units)": round(d["avg_inventory"])})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
st.markdown(
    f"At a {service_pct:.1f}% service level and {lead_time}-day lead time, "
    f"safety stock is **{inv['ss_forecast']:,.0f} units** using forecast error "
    f"variability (sigma = {r['sigma_error']:,.0f} units, estimated out of sample "
    f"on the last 56 training days) and **{inv['ss_fixed']:,.0f} units** using raw "
    f"demand variability. The larger win in this peak-season simulation comes from "
    f"the reorder point adapting to rising demand, not from a smaller safety stock: "
    f"compare the trailing-average policy, which also adapts, before crediting the "
    f"forecast model alone."
)

with st.expander("Assumptions, limitations and data source"):
    st.markdown(
        "- Source: UCI Machine Learning Repository, Online Retail dataset "
        "(Chen, 2015), https://archive.ics.uci.edu/dataset/352/online+retail. "
        "Cancelled invoices and non-positive quantities or prices are removed; "
        "two single lines above 10,000 units are excluded as exceptional bulk "
        "orders. Saturdays have no trading and are genuine zero-demand days.\n"
        "- One aggregate stock pool stands in for thousands of products. Real "
        "inventory decisions are made per SKU, with different lead times and costs.\n"
        "- Demand on different days is treated as independent, lead time is "
        "fixed, and unmet demand is lost rather than backordered.\n"
        "- Accuracy is one-step-ahead. Multi-step forecasts used for lead-time "
        "demand are generated recursively from data available on each day.\n"
        "- The test period is the pre-Christmas peak, so results flatter any "
        "adaptive policy relative to a fixed one. Treat the gap as a peak-season "
        "stress test, not an expected year-round saving.\n"
        "- Built by Samiur Rahman, Doctoral Researcher, University of "
        "Gloucestershire. Research interests: supply chain, machine learning, "
        "explainable AI, hydrogen freight and Net Zero."
    )
