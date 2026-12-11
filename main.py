"""Entry point: run forecasting, inventory simulation and charts.

Usage: python main.py
Writes figures/*.png and results/*.csv plus results/summary.json, and
prints the headline numbers used in the README.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.pipeline import DEFAULTS, run_forecasts, run_inventory, service_level_sweep

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RES = ROOT / "results"
NAVY, TEAL, AMBER, GREY = "#1B3A5C", "#1F8A8A", "#E0A526", "#8A94A6"
sns.set_theme(style="whitegrid", palette=[NAVY, TEAL, AMBER, GREY])
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 12, "axes.labelsize": 10})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}")


def charts(r: dict, inv: dict, sweep: pd.DataFrame) -> None:
    y, test, forecasts = r["y"], r["test"], r["forecasts"]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(y.index, y.values, color=NAVY, lw=1)
    ax.axvspan(test.index[0], test.index[-1], color=AMBER, alpha=0.25,
               label="Test period (56 days)")
    ax.set_title("Daily units sold, UCI Online Retail (cleaned)")
    ax.set_ylabel("Units per day")
    ax.legend(frameon=False)
    save(fig, "01_daily_demand.png")

    dow = y.groupby(y.index.dayofweek).mean()
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, dow.values, color=[GREY if d == "Sat" else TEAL for d in labels])
    ax.set_title("Average daily demand by day of week (Saturday: no trading)")
    ax.set_ylabel("Mean units")
    save(fig, "02_day_of_week.png")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(test.index, test.values, color=NAVY, lw=2, label="Actual")
    for name, colour in [(r["best_name"], TEAL), ("Seasonal naive (lag 7)", AMBER),
                         ("Gradient boosting", GREY)]:
        if name in forecasts:
            ax.plot(test.index, forecasts[name], color=colour, lw=1.4,
                    label=f"{name} forecast")
    ax.set_title("Test period: actual demand vs one-step-ahead forecasts")
    ax.set_ylabel("Units per day")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "03_forecast_vs_actual.png")

    scores = pd.DataFrame(r["scores"]).T.sort_values("mae")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.barh(scores.index, scores["mae"], color=TEAL)
    for i, v in enumerate(scores["mae"]):
        ax.text(v + 150, i, f"{v:,.0f}", va="center", fontsize=9)
    ax.set_xlim(0, scores["mae"].max() * 1.18)
    ax.set_title("Forecast accuracy on the test period (MAE, lower is better)")
    ax.set_xlabel("Mean absolute error (units per day)")
    save(fig, "04_model_mae.png")

    resid = test.values - forecasts[r["best_name"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(test.index, resid, color=NAVY, lw=1.2)
    axes[0].axhline(0, color=AMBER, lw=1.5)
    axes[0].set_title(f"Residuals: {r['best_name']}")
    axes[0].set_ylabel("Actual minus forecast (units)")
    sns.histplot(resid, bins=18, color=TEAL, ax=axes[1])
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("Residual (units)")
    save(fig, "05_residuals.png")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(test.index, inv["fixed"]["levels"], color=GREY, lw=1.6,
            label="Fixed reorder point")
    ax.plot(test.index, inv["trailing"]["levels"], color=AMBER, lw=1.6,
            label="Trailing 28-day average")
    ax.plot(test.index, inv["forecast"]["levels"], color=TEAL, lw=1.8,
            label="Forecast-driven")
    ax.set_title("Simulated stock on hand over the test period")
    ax.set_ylabel("Units on hand")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "06_inventory_levels.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    for policy, colour in [("Fixed reorder point", GREY), ("Forecast-driven", TEAL)]:
        sub = sweep[sweep["policy"] == policy]
        axes[0].plot(sub["service_level_pct"], sub["total_cost"] / 1000,
                     marker="o", color=colour, label=policy)
        axes[1].plot(sub["service_level_pct"], sub["fill_rate_pct"],
                     marker="o", color=colour, label=policy)
    axes[0].set_title("Simulated total cost by service level")
    axes[0].set_ylabel("Total cost (£ thousand)")
    axes[1].set_title("Fill rate by service level")
    axes[1].set_ylabel("Fill rate (%)")
    for ax in axes:
        ax.set_xlabel("Target cycle service level (%)")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "07_service_level_tradeoff.png")


def main() -> None:
    np.random.seed(42)
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    r = run_forecasts()
    inv = run_inventory(r)
    sweep = service_level_sweep(r)
    charts(r, inv, sweep)

    scores = pd.DataFrame(r["scores"]).T.sort_values("mae")
    scores.to_csv(RES / "model_scores.csv")
    fc = pd.DataFrame({"actual": r["test"].values}, index=r["test"].index)
    for name, values in r["forecasts"].items():
        fc[name] = values
    fc.to_csv(RES / "test_forecasts.csv", index_label="date")
    sweep.to_csv(RES / "service_level_sweep.csv", index=False)

    policy_rows = []
    for label, key in [("Fixed reorder point", "fixed"),
                       ("Trailing 28-day average", "trailing"),
                       ("Forecast-driven", "forecast")]:
        d = inv[key]
        policy_rows.append({
            "policy": label, "total_cost_gbp": d["total_cost"],
            "holding_cost_gbp": d["holding_cost"],
            "stockout_cost_gbp": d["stockout_cost_total"],
            "ordering_cost_gbp": d["ordering_cost"], "orders": d["orders"],
            "lost_units": d["lost_units"], "fill_rate_pct": d["fill_rate_pct"],
            "avg_inventory_units": d["avg_inventory"],
            "stockout_days": d["stockout_days"],
        })
    pd.DataFrame(policy_rows).to_csv(RES / "inventory_policies.csv", index=False)

    summary = {
        "data_start": str(r["y"].index.min().date()),
        "data_end": str(r["y"].index.max().date()),
        "days": int(len(r["y"])), "train_days": int(len(r["train"])),
        "test_days": int(len(r["test"])),
        "test_start": str(r["test"].index.min().date()),
        "train_mean_units": r["train_mean"], "train_std_units": r["train_std"],
        "test_mean_units": float(r["test"].mean()),
        "best_model": r["best_name"], "sigma_error_units": r["sigma_error"],
        "holt_winters_params": list(r["hw"].params),
        "assumptions": DEFAULTS,
        "reorder_point_fixed": inv["rop_fixed"],
        "safety_stock_fixed": inv["ss_fixed"],
        "safety_stock_forecast": inv["ss_forecast"],
        "order_qty": inv["order_qty"],
        "scores": r["scores"],
        "policies": {row["policy"]: row for row in policy_rows},
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nModel scores (test period, one-step-ahead):")
    print(scores[["mae", "rmse", "smape_pct", "mape_pct_nonzero", "bias"]]
          .round(1).to_string())
    print(f"\nBest model by MAE: {r['best_name']}")
    print(f"Train mean {r['train_mean']:,.0f} units/day, "
          f"test mean {r['test'].mean():,.0f} units/day")
    print(f"Fixed reorder point {inv['rop_fixed']:,.0f}, "
          f"safety stock (fixed) {inv['ss_fixed']:,.0f}, "
          f"safety stock (forecast) {inv['ss_forecast']:,.0f}")
    print("\nInventory simulation (illustrative costs, see README):")
    print(pd.DataFrame(policy_rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
