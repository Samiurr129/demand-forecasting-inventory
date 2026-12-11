"""Forecasting models.

Baselines, Holt-Winters and ridge regression are implemented from scratch
with NumPy so the logic is visible for study. Gradient boosting uses
scikit-learn when it is installed. Every model is evaluated as a rolling
one-step-ahead forecast: the forecast for day t may use actual demand up
to day t-1, never demand on day t itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
LAGS = [1, 2, 3, 7, 14, 21, 28]


def metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """MAE, RMSE, sMAPE, MAPE (non-zero actuals only) and bias."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    err = actual - forecast
    nonzero = actual != 0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "smape_pct": float(
            np.mean(2 * np.abs(err) / (np.abs(actual) + np.abs(forecast) + 1e-9)) * 100
        ),
        "mape_pct_nonzero": float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100),
        "mape_n": int(nonzero.sum()),
        "bias": float(np.mean(err)),
        "n": int(len(actual)),
    }


def baseline_forecasts(y: pd.Series, test_index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Naive, seasonal naive and moving-average one-step forecasts."""
    values = y.to_numpy(dtype=float)
    pos = {date: i for i, date in enumerate(y.index)}
    out = {"Naive (lag 1)": [], "Seasonal naive (lag 7)": [],
           "Moving average (7d)": [], "Moving average (28d)": []}
    for date in test_index:
        i = pos[date]
        out["Naive (lag 1)"].append(values[i - 1])
        out["Seasonal naive (lag 7)"].append(values[i - 7])
        out["Moving average (7d)"].append(values[i - 7:i].mean())
        out["Moving average (28d)"].append(values[i - 28:i].mean())
    return {k: np.array(v) for k, v in out.items()}


class HoltWinters:
    """Additive Holt-Winters with weekly seasonality, from scratch.

    Level, trend and seasonal components are updated one day at a time.
    Parameters are chosen by a small grid search on one-step errors in
    the training period only.
    """

    def __init__(self, period: int = 7):
        self.period = period
        self.params = (0.3, 0.05, 0.3)

    def _run(self, y: np.ndarray, alpha: float, beta: float, gamma: float,
             start_forecast_at: int | None = None):
        m = self.period
        level = y[:m].mean()
        trend = (y[m:2 * m].mean() - y[:m].mean()) / m
        seasonal = list(y[:m] - level)
        forecasts = np.full(len(y), np.nan)
        for t in range(m, len(y)):
            s = seasonal[t - m]
            forecasts[t] = level + trend + s
            prev_level = level
            level = alpha * (y[t] - s) + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
            seasonal.append(gamma * (y[t] - level) + (1 - gamma) * s)
        self._state = (level, trend, seasonal[-m:])
        if start_forecast_at is not None:
            return forecasts[start_forecast_at:]
        return forecasts

    def fit(self, y_train: np.ndarray) -> "HoltWinters":
        best, best_sse = None, np.inf
        for alpha in [0.1, 0.3, 0.5, 0.7]:
            for beta in [0.01, 0.05, 0.1]:
                for gamma in [0.1, 0.3, 0.5, 0.7]:
                    f = self._run(y_train, alpha, beta, gamma)
                    err = y_train[self.period:] - f[self.period:]
                    sse = float(np.sum(err**2))
                    if sse < best_sse:
                        best, best_sse = (alpha, beta, gamma), sse
        self.params = best
        self._run(y_train, *best)
        return self

    def forecast_test(self, y_all: np.ndarray, n_train: int) -> np.ndarray:
        """Rolling one-step forecasts over the test period.

        State is updated with each actual test value after forecasting it,
        which is the standard one-step-ahead evaluation protocol.
        """
        return self._run(y_all, *self.params, start_forecast_at=n_train)

    def forecast_future(self, y_all: np.ndarray, horizon: int) -> np.ndarray:
        """Multi-step forecast beyond the end of the observed series."""
        self._run(y_all, *self.params)
        level, trend, seasonal = self._state
        out = []
        for h in range(1, horizon + 1):
            out.append(max(0.0, level + h * trend + seasonal[(h - 1) % self.period]))
        return np.array(out)


def make_features(y: pd.Series) -> pd.DataFrame:
    """Lag and calendar features. Rolling windows are shifted by one day
    so no feature can see the target day."""
    df = pd.DataFrame(index=y.index)
    for lag in LAGS:
        df[f"lag_{lag}"] = y.shift(lag)
    df["roll_mean_7"] = y.shift(1).rolling(7).mean()
    df["roll_mean_28"] = y.shift(1).rolling(28).mean()
    df["roll_std_7"] = y.shift(1).rolling(7).std()
    dow = y.index.dayofweek
    for d in range(7):
        df[f"dow_{d}"] = (dow == d).astype(float)
    df["month"] = y.index.month.astype(float)
    df["trend"] = np.arange(len(y), dtype=float)
    doy = y.index.dayofyear.to_numpy(dtype=float)
    df["annual_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["annual_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_saturday"] = (dow == 5).astype(float)
    return df


class RidgeScratch:
    """Ridge regression by the closed-form normal equations.

    Features are standardised using training means and scales only.
    """

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeScratch":
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Xs = (X - self.mu_) / self.sd_
        self.y_mean_ = y.mean()
        yc = y - self.y_mean_
        p = X.shape[1]
        self.coef_ = np.linalg.solve(Xs.T @ Xs + self.alpha * np.eye(p), Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mu_) / self.sd_
        return np.maximum(0.0, self.y_mean_ + Xs @ self.coef_)


class _ColumnSubset:
    """Wrap a fitted model so predict() accepts the full feature frame."""

    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict(self, X):
        return self.model.predict(np.asarray(X)[:, self.cols])


def fit_ml_models(y: pd.Series, n_train: int):
    """Fit ridge and (if available) gradient boosting on the train split.

    Returns (models dict name -> fitted object, feature frame).
    """
    X = make_features(y)
    train_mask = np.zeros(len(y), dtype=bool)
    train_mask[:n_train] = True
    usable = X.notna().all(axis=1).to_numpy()
    fit_idx = np.where(train_mask & usable)[0]
    models = {}
    ridge = RidgeScratch(alpha=10.0).fit(X.to_numpy()[fit_idx], y.to_numpy()[fit_idx])
    models["Ridge (lag features)"] = ridge
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor

        # Trees cannot extrapolate beyond values seen in training, so
        # trend, month and annual terms are excluded for this model:
        # in the peak-season test period those values sit outside the
        # training range and would only cap the forecast. Lag and
        # rolling features carry the current demand level instead.
        drop = {"trend", "month", "annual_sin", "annual_cos"}
        cols = [i for i, c in enumerate(X.columns) if c not in drop]
        gbr = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=3,
            min_samples_leaf=10, random_state=SEED,
        )
        gbr.fit(X.to_numpy()[fit_idx][:, cols], y.to_numpy()[fit_idx])
        models["Gradient boosting"] = _ColumnSubset(gbr, cols)
    except ImportError:
        pass
    return models, X


def ml_forecast(model, X: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    return np.maximum(0.0, np.asarray(model.predict(X.loc[index].to_numpy()), dtype=float))


def recursive_future_forecast(y: pd.Series, model, horizon: int,
                              model_name: str, hw: HoltWinters | None = None) -> np.ndarray:
    """Forecast beyond the data. ML models feed their own forecasts back
    in as lags, so uncertainty grows with horizon."""
    if model_name == "Holt-Winters":
        return hw.forecast_future(y.to_numpy(dtype=float), horizon)
    if model_name == "Seasonal naive (lag 7)":
        vals = list(y.to_numpy(dtype=float))
        out = []
        for _ in range(horizon):
            out.append(vals[-7])
            vals.append(vals[-7])
        return np.array(out)
    if model_name == "Moving average (7d)":
        vals = list(y.to_numpy(dtype=float))
        out = []
        for _ in range(horizon):
            nxt = float(np.mean(vals[-7:]))
            out.append(nxt)
            vals.append(nxt)
        return np.array(out)
    # ML models: extend the series one day at a time.
    extended = y.copy()
    out = []
    for _ in range(horizon):
        next_date = extended.index[-1] + pd.Timedelta(days=1)
        extended.loc[next_date] = np.nan
        X = make_features(extended.fillna(0))
        # Features for next_date use lags only, so the placeholder is unused.
        pred = float(ml_forecast(model, X, pd.DatetimeIndex([next_date]))[0])
        extended.loc[next_date] = pred
        out.append(pred)
    return np.array(out)
