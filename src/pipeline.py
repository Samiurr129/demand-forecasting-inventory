"""Shared pipeline used by main.py and streamlit_app.py.

One code path means the numbers in the README, the charts and the demo
app always come from the same calculation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_daily
from .inventory import forecast_reorder_points, reorder_point, safety_stock, simulate
from .models import (HoltWinters, baseline_forecasts, fit_ml_models,
                     make_features, metrics, ml_forecast)

TEST_DAYS = 56
DEFAULTS = {
    "lead_time": 7,
    "service_level": 0.95,
    "holding_cost": 0.005,   # pounds per unit per day, illustrative
    "stockout_cost": 1.00,   # pounds per lost unit, illustrative
    "order_cost": 750.0,     # pounds per order, illustrative
}


def run_forecasts(daily: pd.DataFrame | None = None) -> dict:
    if daily is None:
        daily = load_daily()
    y = daily["units"].astype(float)
    n_train = len(y) - TEST_DAYS
    train, test = y.iloc[:n_train], y.iloc[n_train:]

    forecasts: dict[str, np.ndarray] = {}
    forecasts.update(baseline_forecasts(y, test.index))

    hw = HoltWinters(period=7).fit(train.to_numpy())
    forecasts["Holt-Winters"] = np.maximum(
        0.0, hw.forecast_test(y.to_numpy(), n_train))

    models, X = fit_ml_models(y, n_train)
    for name, model in models.items():
        forecasts[name] = ml_forecast(model, X, test.index)

    scores = {name: metrics(test.to_numpy(), f) for name, f in forecasts.items()}
    best_name = min(scores, key=lambda k: scores[k]["mae"])

    # Forecast error scale for safety stock, estimated without touching
    # the test period: one-step errors over the last 56 training days.
    # ML models are refitted on the earlier training data for this step,
    # so the estimate is genuinely out of sample.
    val_index = train.index[-TEST_DAYS:]
    if best_name in models:
        val_models, _ = fit_ml_models(y, n_train - TEST_DAYS)
        val_forecast = ml_forecast(val_models[best_name], X, val_index)
    elif best_name == "Holt-Winters":
        hw_val = HoltWinters(period=7).fit(train.to_numpy()[:-TEST_DAYS])
        val_forecast = np.maximum(0.0, hw_val.forecast_test(
            train.to_numpy(), n_train - TEST_DAYS))
    else:
        val_forecast = baseline_forecasts(y, val_index)[best_name]
    sigma_error = float(np.std(train.loc[val_index].to_numpy() - val_forecast, ddof=1))

    return {
        "daily": daily, "y": y, "train": train, "test": test,
        "n_train": n_train, "forecasts": forecasts, "scores": scores,
        "best_name": best_name, "hw": hw, "models": models, "X": X,
        "sigma_error": sigma_error,
        "train_mean": float(train.mean()), "train_std": float(train.std(ddof=1)),
    }


def run_inventory(result: dict, lead_time: int = DEFAULTS["lead_time"],
                  service_level: float = DEFAULTS["service_level"],
                  holding_cost: float = DEFAULTS["holding_cost"],
                  stockout_cost: float = DEFAULTS["stockout_cost"],
                  order_cost: float = DEFAULTS["order_cost"],
                  forecast_name: str | None = None) -> dict:
    """Compare a fixed reorder-point policy with a forecast-driven one
    over the test period, under identical costs and starting stock."""
    name = forecast_name or result["best_name"]
    demand = result["test"].to_numpy(dtype=float)
    mean_d, std_d = result["train_mean"], result["train_std"]
    rop_fixed_value = reorder_point(mean_d, std_d, lead_time, service_level)
    ss_fixed = safety_stock(std_d, lead_time, service_level)
    ss_forecast = safety_stock(result["sigma_error"], lead_time, service_level)
    order_qty = mean_d * 7  # roughly one week of average demand per order
    initial = rop_fixed_value + order_qty

    rop_fixed = np.full(len(demand), rop_fixed_value)
    lead_sums = lead_time_forecast_sums(result, name, lead_time)
    rop_forecast = forecast_reorder_points(
        lead_sums, result["sigma_error"], lead_time, service_level)

    fixed = simulate(demand, rop_fixed, order_qty, lead_time,
                     holding_cost, stockout_cost, order_cost, initial)
    forecast = simulate(demand, rop_forecast, order_qty, lead_time,
                        holding_cost, stockout_cost, order_cost, initial)
    # Fairer adaptive comparator: reorder point from the trailing
    # 28-day mean demand, updated daily, with fixed-policy safety stock.
    y = result["y"]
    n_train = result["n_train"]
    rop_trailing = np.array([
        y.iloc[i - 27:i + 1].mean() * lead_time
        for i in range(n_train, len(y))]) + ss_fixed
    trailing = simulate(demand, rop_trailing, order_qty, lead_time,
                        holding_cost, stockout_cost, order_cost, initial)
    return {
        "forecast_name": name, "order_qty": float(order_qty),
        "initial_inventory": float(initial),
        "rop_fixed": float(rop_fixed_value), "ss_fixed": float(ss_fixed),
        "ss_forecast": float(ss_forecast),
        "rop_forecast_mean": float(rop_forecast.mean()),
        "rop_forecast_series": rop_forecast,
        "fixed": fixed, "forecast": forecast, "trailing": trailing,
        "rop_trailing_mean": float(rop_trailing.mean()),
    }


def service_level_sweep(result: dict, lead_time: int = DEFAULTS["lead_time"],
                        holding_cost: float = DEFAULTS["holding_cost"],
                        stockout_cost: float = DEFAULTS["stockout_cost"],
                        order_cost: float = DEFAULTS["order_cost"],
                        forecast_name: str | None = None) -> pd.DataFrame:
    rows = []
    for service in [0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995]:
        inv = run_inventory(result, lead_time, service, holding_cost,
                            stockout_cost, order_cost, forecast_name)
        for policy in ["fixed", "forecast"]:
            r = inv[policy]
            rows.append({
                "service_level_pct": service * 100,
                "policy": "Fixed reorder point" if policy == "fixed" else "Forecast-driven",
                "total_cost": r["total_cost"], "holding_cost": r["holding_cost"],
                "stockout_cost": r["stockout_cost_total"],
                "fill_rate_pct": r["fill_rate_pct"],
                "avg_inventory": r["avg_inventory"], "lost_units": r["lost_units"],
                "safety_stock": inv["ss_fixed"] if policy == "fixed" else inv["ss_forecast"],
            })
    return pd.DataFrame(rows)


def lead_time_forecast_sums(result: dict, name: str, lead_time: int) -> np.ndarray:
    """True multi-step lead-time demand forecasts for each test day.

    The forecast made at the end of day t uses only demand observed up
    to day t. This matters: summing one-step forecasts for days t+1 to
    t+L would quietly use actual demand from inside the lead time and
    flatter the forecast-driven policy.
    """
    from .models import recursive_future_forecast

    y = result["y"]
    n_train = result["n_train"]
    sums = []
    for i in range(n_train, len(y)):
        history = y.iloc[:i + 1]
        if name == "Holt-Winters":
            future = result["hw"].forecast_future(history.to_numpy(dtype=float), lead_time)
        elif name in result["models"]:
            future = recursive_future_forecast(history, result["models"][name], lead_time, name)
        elif name in ("Seasonal naive (lag 7)", "Moving average (7d)"):
            future = recursive_future_forecast(history, None, lead_time, name)
        else:  # naive and 28-day moving average: flat forecast
            base = history.iloc[-1] if name.startswith("Naive") else history.iloc[-28:].mean()
            future = np.full(lead_time, max(0.0, float(base)))
        sums.append(float(np.sum(future)))
    return np.array(sums)
