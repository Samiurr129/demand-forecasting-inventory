"""Inventory policy maths and simulation.

Assumptions are stated, not hidden: demand on different days is treated
as independent, lead time is fixed, unmet demand is lost (not backordered),
and one aggregate stock pool represents all products. Costs in the
simulation are illustrative planning assumptions, not observed company
costs, so every saving is a simulation result under those assumptions.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

_NORM = NormalDist()


def z_for_service(service_level: float) -> float:
    """Standard normal quantile for a cycle service level, e.g. 0.95."""
    if not 0 < service_level < 1:
        raise ValueError("service_level must be between 0 and 1")
    return _NORM.inv_cdf(service_level)


def safety_stock(sigma_daily: float, lead_time_days: int, service_level: float) -> float:
    """Safety stock = z x sigma_daily x sqrt(lead time)."""
    return z_for_service(service_level) * sigma_daily * np.sqrt(lead_time_days)


def reorder_point(mean_daily: float, sigma_daily: float,
                  lead_time_days: int, service_level: float) -> float:
    """Reorder point = mean lead-time demand + safety stock."""
    return mean_daily * lead_time_days + safety_stock(
        sigma_daily, lead_time_days, service_level)


def simulate(demand: np.ndarray, reorder_points: np.ndarray,
             order_qty: float, lead_time_days: int,
             holding_cost: float, stockout_cost: float, order_cost: float,
             initial_inventory: float) -> dict:
    """Daily lost-sales simulation of a reorder-point policy.

    Each day: deliveries due today arrive, demand is met from stock on
    hand (shortfalls are lost sales), then if inventory position
    (on hand + on order) is at or below today's reorder point, one order
    of order_qty is placed and arrives lead_time_days later.
    """
    demand = np.asarray(demand, dtype=float)
    n = len(demand)
    on_hand = float(initial_inventory)
    pipeline: dict[int, float] = {}
    on_order = 0.0
    levels, lost_total, orders = [], 0.0, 0
    holding_total = 0.0
    stockout_days = 0
    for t in range(n):
        arrived = pipeline.pop(t, 0.0)
        on_hand += arrived
        on_order -= arrived
        sold = min(on_hand, demand[t])
        lost = demand[t] - sold
        on_hand -= sold
        lost_total += lost
        if lost > 0:
            stockout_days += 1
        holding_total += on_hand * holding_cost
        levels.append(on_hand)
        if on_hand + on_order <= reorder_points[t]:
            arrival = t + lead_time_days
            pipeline[arrival] = pipeline.get(arrival, 0.0) + order_qty
            on_order += order_qty
            orders += 1
    total_demand = float(demand.sum())
    stockout_total = lost_total * stockout_cost
    ordering_total = orders * order_cost
    return {
        "levels": np.array(levels),
        "total_cost": float(holding_total + stockout_total + ordering_total),
        "holding_cost": float(holding_total),
        "stockout_cost_total": float(stockout_total),
        "ordering_cost": float(ordering_total),
        "orders": int(orders),
        "lost_units": float(lost_total),
        "fill_rate_pct": float(100 * (1 - lost_total / total_demand)) if total_demand else 100.0,
        "avg_inventory": float(np.mean(levels)),
        "stockout_days": int(stockout_days),
    }


def forecast_reorder_points(lead_time_forecast_sums: np.ndarray, sigma_error: float,
                            lead_time_days: int, service_level: float) -> np.ndarray:
    """Reorder points from forecast lead-time demand plus safety stock.

    lead_time_forecast_sums[t] must be a genuine multi-step forecast of
    demand over the lead time, made using only data available on day t.
    Safety stock uses forecast error variability instead of raw demand
    variability, which is the point of forecasting well.
    """
    return np.asarray(lead_time_forecast_sums, dtype=float) + safety_stock(
        sigma_error, lead_time_days, service_level)
