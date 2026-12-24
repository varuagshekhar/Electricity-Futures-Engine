"""
Hourly cleared-volume model, conditional on hourly prices.

    log V(d,h) - monthly mean = a[weekend,h] + b[h] * x(d,h) + g_d + u(d,h)
    a      busy/quiet profile of the day, from the last `profile_months` (it shifts fast as solar grows)
    x      log P(d,h) minus that hour's own monthly average: is this hour dearer than usual?
    b[h]   reaction of volume to such surprises, estimated within month and hour over `window_months`
    g_d    daily shock, AR(1) across days;  u  hourly shock, AR(1) across hours

Keeping a and b separate matters: a single regression on raw prices confuses the season's volume
profile with the reaction to a price surprise, and adapts too slowly when the profile moves.
Only relative volumes matter for settlement (a common scale cancels), so the level is not modelled.
Shocks are resampled from history.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import engine as _engine

from .price_model import _ar1


@dataclass
class HourlyVolumeModel:
    window_months: int = 12
    profile_months: int = 2            # best of 1/2/3/12 on pre-launch months (Jan 2024 - Jul 2025)
    engine: str = "cpp"
    a: np.ndarray | None = None        # (2, 24)
    b: np.ndarray | None = None        # (24,)
    phi_day: float = np.nan
    phi_hour: float = np.nan
    day_resid: np.ndarray | None = None
    hour_resid: np.ndarray | None = None

    def fit(self, df: pd.DataFrame, train_end) -> "HourlyVolumeModel":
        end = pd.Timestamp(train_end)
        d = df[df.date <= end]
        d = d[d.month > d.month.max() - pd.DateOffset(months=self.window_months)].sort_values("ts").copy()
        d["lv"] = np.log(d.volume_mwh.clip(lower=1.0))
        d["lv"] -= d.groupby("month").lv.transform("mean")
        key = [d.month, d.hour]
        d["x"] = d.y - d.y.groupby(key).transform("mean")
        w = d.lv - d.lv.groupby([d.month, d.weekend, d.hour]).transform("mean")
        xw = d.y - d.y.groupby([d.month, d.weekend, d.hour]).transform("mean")
        self.b = ((xw * w).groupby(d.hour).sum() / (xw ** 2).groupby(d.hour).sum()).to_numpy()
        d["net"] = d.lv - self.b[d.hour] * d.x
        last = d[d.month > d.month.max() - pd.DateOffset(months=self.profile_months)]
        self.a = last.groupby(["weekend", "hour"]).net.mean().unstack("hour").to_numpy()
        d["r"] = d.net - d.net.groupby([d.month, d.weekend, d.hour]).transform("mean")
        d["r"] -= d.r.mean()
        day = d.groupby("date").r.mean()
        self.phi_day, self.day_resid = _ar1(day.to_numpy() - day.mean())
        self.phi_hour, self.hour_resid = _ar1((d.r - d.date.map(day)).to_numpy())
        return self

    def simulate(self, month, prices: np.ndarray, seed: int = 0) -> np.ndarray:
        """Relative volumes, same shape as prices (paths, days, 24)."""
        n, nd, _ = prices.shape
        rng = np.random.default_rng(seed)
        be = _engine.get(self.engine)
        days = pd.date_range(pd.Timestamp(month), periods=nd, freq="D")
        lp = np.log(prices)
        x = lp - lp.mean(axis=1, keepdims=True)             # vs that hour's own monthly average
        g = be.ar1_paths(rng.choice(self.day_resid, (n, nd)), self.phi_day,
                         1 / np.sqrt(max(1 - self.phi_day ** 2, 1e-6)))
        u = be.ar1_paths(rng.choice(self.hour_resid, (n, nd * 24)), self.phi_hour,
                         1 / np.sqrt(max(1 - self.phi_hour ** 2, 1e-6))).reshape(n, nd, 24)
        a = self.a[(days.day_of_week >= 5).astype(int)]
        return np.exp(a[None] + self.b * x + g[:, :, None] + u)
