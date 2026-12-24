"""
Exact settlement formulas of the two monthly electricity futures.

MCX (ELECDMBL)  simple average of prices WITHIN each day, then days weighted by daily volume:
                    S_mcx = sum_d V_d * mean_t(P_dt) / sum_d V_d
                Not spelled out in the contract specification ("volume weighted average"); inferred by
                testing candidate formulas against the official due date rates, which it reproduces.
NSE (ELECMBL)   volume-weighted average WITHIN each day, then a simple average across days
                (circular NSE/COM/68807), over PXIL + IEX + HPX:
                    S_nse = mean_d [ sum_t P_dt V_dt / sum_t V_dt ]
                Only IEX volumes are available here, so S_nse is an IEX-only proxy.

Arrays have shape (..., days, periods); the period can be an hour or a 15-minute block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mcx_settlement(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    day_vol = v.sum(axis=-1)
    return (p.mean(axis=-1) * day_vol).sum(axis=-1) / day_vol.sum(axis=-1)


def nse_settlement(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    return ((p * v).sum(axis=-1) / v.sum(axis=-1)).mean(axis=-1)


def settlements_by_month(blocks: pd.DataFrame, price: str, volume: str) -> pd.DataFrame:
    """Both settlements plus the simple average, for every month in a (date, price, volume) table."""
    rows = []
    for month, g in blocks.groupby(blocks["date"].dt.to_period("M")):
        nd = g["date"].nunique()
        p, v = (g[c].to_numpy(float).reshape(nd, -1) for c in (price, volume))
        rows.append({"month": month.to_timestamp(), "days": nd, "simple": p.mean(),
                     "mcx": mcx_settlement(p, v), "nse": nse_settlement(p, v)})
    return pd.DataFrame(rows)
