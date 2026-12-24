"""
Real-time forecast of each contract's settlement, using only prices known on the trade date.

Two daily series are forecast separately: the simple daily average (what MCX averages) and the daily
VWAP (what NSE averages). For a day k days ahead:

    log price = seasonal(month) * g + w(k) * recent + (1 - w(k)) * long_run,   w(k) = exp(-k / tau)

recent = last 30 days, long_run = last 365 days, both with the seasonal pattern removed.
g and tau are chosen ONCE on data before the futures launched, then frozen.
Days of the delivery month already known enter at their actual price.

Timing: the day-ahead auction for t+1 clears in the afternoon of t, before futures stop trading at
night, so prices up to t+1 are known. On expiry day trading stops at noon, so only up to t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAUNCH = pd.Timestamp("2025-07-01")
RECENT_DAYS, LONG_DAYS = 30, 365


def seasonal_factors(logp: pd.Series) -> np.ndarray:
    """Log deviation of each calendar month from its own trailing-year average (index 1..12; 0 = unknown)."""
    dev = (logp - logp.rolling(LONG_DAYS, min_periods=LONG_DAYS).mean()).dropna()
    s = dev.groupby(dev.index.month).mean().reindex(range(1, 13)).fillna(0.0)
    return np.r_[0.0, (s - s.mean()).to_numpy()]


def forecast_month(price: pd.Series, known_to: pd.Timestamp, month: pd.Timestamp, g: float, tau: float,
                   seas: np.ndarray | None = None) -> float:
    """Expected average of `price` (daily, date-indexed) over `month`, given data up to `known_to`."""
    hist = price[:known_to]
    logp = np.log(hist)
    if seas is None:
        seas = seasonal_factors(logp)
    des = logp - g * seas[logp.index.month]
    recent, long_run = des.iloc[-RECENT_DAYS:].mean(), des.iloc[-LONG_DAYS:].mean()
    days = pd.date_range(month, month + pd.offsets.MonthEnd(0))
    k = (days - known_to).days.to_numpy()
    future = k > 0
    w = np.exp(-k[future] / tau)
    # variance correction: the mean of a price exceeds the exponential of its mean log
    adj = hist.iloc[-RECENT_DAYS:].mean() / np.exp(logp.iloc[-RECENT_DAYS:].mean())
    fc = np.exp(g * seas[month.month] + w * recent + (1 - w) * long_run) * adj
    return float(np.r_[hist.reindex(days[~future]).to_numpy(), fc].mean())


def calibrate(price: pd.Series, end: pd.Timestamp = LAUNCH) -> dict:
    """Choose (g, tau) minimising absolute % error of 1-3 month-ahead forecasts before `end`."""
    p = price[price.index < end]
    actual = p.groupby(p.index.to_period("M")).mean()
    cases = []
    for m in actual.index[actual.index >= pd.Period("2023-07")]:
        for lead in (1, 31, 61):
            known = m.to_timestamp() - pd.Timedelta(days=lead)
            cases.append((known, m.to_timestamp(), actual[m], seasonal_factors(np.log(p[:known]))))
    best = min(((np.mean([abs(np.log(forecast_month(p, kn, mo, g, tau, se) / a)) for kn, mo, a, se in cases]), g, tau)
                for g in (0.0, 0.25, 0.5, 0.75, 1.0) for tau in (15, 30, 60, 120, 240, 1000)))
    return {"g": best[1], "tau": best[2], "calibration_error_%": round(best[0] * 100, 1), "cases": len(cases)}
