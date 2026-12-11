"""Smoke tests. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_daily
from src.inventory import reorder_point, safety_stock, simulate, z_for_service
from src.models import HoltWinters, RidgeScratch, make_features, metrics


class TestInventoryMaths(unittest.TestCase):
    def test_z_values(self):
        self.assertAlmostEqual(z_for_service(0.95), 1.6449, places=3)
        self.assertAlmostEqual(z_for_service(0.50), 0.0, places=6)

    def test_safety_stock_worked_example(self):
        # z=1.645, sigma=100, lead time 4 days: 1.645 x 100 x 2 = 329
        self.assertAlmostEqual(safety_stock(100, 4, 0.95), 328.97, places=1)
        # reorder point: mean 50 x 4 + 329 = 529
        self.assertAlmostEqual(reorder_point(50, 100, 4, 0.95), 528.97, places=1)

    def test_simulation_never_negative_stock(self):
        demand = np.array([10.0, 50.0, 10.0, 10.0])
        result = simulate(demand, np.full(4, 20.0), order_qty=30,
                          lead_time_days=2, holding_cost=0.01,
                          stockout_cost=1.0, order_cost=5.0,
                          initial_inventory=25)
        self.assertTrue((result["levels"] >= 0).all())
        self.assertGreater(result["lost_units"], 0)
        self.assertLess(result["fill_rate_pct"], 100)


class TestModels(unittest.TestCase):
    def test_metrics_perfect_forecast(self):
        m = metrics(np.array([10.0, 20.0]), np.array([10.0, 20.0]))
        self.assertEqual(m["mae"], 0.0)
        self.assertEqual(m["smape_pct"], 0.0)

    def test_holt_winters_learns_weekly_pattern(self):
        rng = np.random.default_rng(42)
        pattern = np.array([10, 12, 14, 16, 12, 0, 6], dtype=float)
        y = np.tile(pattern, 30) + rng.normal(0, 0.5, 210)
        hw = HoltWinters(period=7).fit(y[:182])
        forecast = hw.forecast_test(y, 182)
        self.assertEqual(len(forecast), 28)
        self.assertLess(np.mean(np.abs(y[182:] - forecast)), 2.0)

    def test_ridge_recovers_linear_signal(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 3))
        y = 5 + 2 * X[:, 0] - X[:, 1]
        model = RidgeScratch(alpha=0.1).fit(X[:150], y[:150])
        pred = model.predict(X[150:])
        self.assertLess(np.mean(np.abs(y[150:] - pred)), 0.5)

    def test_features_do_not_leak_target(self):
        y = pd.Series(np.arange(60, dtype=float),
                      index=pd.date_range("2024-01-01", periods=60, freq="D"))
        X = make_features(y)
        # lag_1 on the last day must be the previous day's value, 58.
        self.assertEqual(X["lag_1"].iloc[-1], 58.0)
        self.assertEqual(X["lag_7"].iloc[-1], 52.0)


class TestData(unittest.TestCase):
    def test_daily_series_shape(self):
        daily = load_daily()
        self.assertEqual(len(daily), 374)
        self.assertTrue((daily["units"] >= 0).all())
        # Saturdays are zero-demand days in the source.
        saturdays = daily[daily.index.dayofweek == 5]
        self.assertTrue((saturdays["units"] == 0).all())


if __name__ == "__main__":
    unittest.main()
