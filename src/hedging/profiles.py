"""
Who is being hedged: each user's share of energy by hour of day (sums to 1 over 24 hours).

solar      typical Gujarat plant, average NASA POWER output for that calendar month, using years
           before the futures launched (so it was known in advance and has no missing months)
flat       24x7 factory
two_shift  factory running 06:00-22:00
evening    evening-shift buyer, 17:00-23:00
Loads are synthetic. Solar sells power; the others buy it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

USERS = {"flat": "24x7 factory", "two_shift": "Two-shift factory", "evening": "Evening buyer", "solar": "Solar plant"}
SELLERS = {"solar"}


def solar_shape(solar: pd.DataFrame, before="2025-07-01") -> pd.DataFrame:
    s = solar[solar.ts < before]
    m = s.groupby([s.ts.dt.month, s.ts.dt.hour]).pv_kwh_per_kwp.mean().unstack()
    return m.div(m.sum(axis=1), axis=0)


def weights(user: str, month, solar: pd.DataFrame) -> np.ndarray:
    h = np.arange(24)
    if user == "solar":
        return solar.loc[pd.Timestamp(month).month].to_numpy()
    on = {"flat": h >= 0, "two_shift": (h >= 6) & (h < 22), "evening": (h >= 17) & (h < 23)}[user]
    return on / on.sum()


def user_price(prices: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Average price the user pays or earns per MWh; prices (..., days, 24)."""
    return (prices @ w).mean(axis=-1)
