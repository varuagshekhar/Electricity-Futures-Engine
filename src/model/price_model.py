"""
Phase 2: hourly day-ahead price model for IEX.

log P(day d, hour h) = L_m                  monthly level (given: realised, or from futures)
                     + s(month-of-year, weekend, h)   typical daily shape
                     + D_d                  daily deviation, AR(1) across days
                     + e_{d,h}              hourly deviation, AR(1) across hours, hour-specific size
P is then capped at the regulatory ceiling.

Shocks are NOT assumed normal: simulation resamples the model's own standardised
historical residuals ("filtered historical simulation"), so fat tails and spikes
seen in the data carry into the simulations.

Fitting uses only data up to `train_end`; nothing after it leaks into the parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import engine as _engine

CAP = 10_000.0


def prepare_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """iex_hourly.parquet -> one row per (day, hour) with model keys."""
    df = hourly[["ts", "mcp_mean", "volume_mwh"]].rename(columns={"mcp_mean": "price"}).copy()
    df["date"] = df.ts.dt.normalize()
    df["hour"] = df.ts.dt.hour
    df["month"] = df.ts.dt.to_period("M").dt.to_timestamp()
    df["moy"] = df.ts.dt.month
    df["weekend"] = (df.ts.dt.day_of_week >= 5).astype(int)
    df["y"] = np.log(df.price.clip(lower=1.0))
    return df


def _ar1(x: np.ndarray) -> tuple[float, np.ndarray]:
    """OLS AR(1) without intercept on a de-meaned series; returns phi and residuals."""
    x0, x1 = x[:-1], x[1:]
    phi = float(np.dot(x0, x1) / np.dot(x0, x0))
    return phi, x1 - phi * x0


@dataclass
class HourlyPriceModel:
    shape_window_months: int = 12
    cap: float = CAP
    engine: str = "cpp"                         # "cpp" or "python" (identical results)
    # fitted parameters
    shape: pd.DataFrame | None = None            # index (moy, weekend), columns hour 0..23
    phi_day: float = np.nan
    phi_hour: float = np.nan
    sigma_hour: np.ndarray | None = None          # size of hourly shocks by hour (24,)
    day_resid: np.ndarray | None = None           # pool of daily shocks
    hour_resid_std: np.ndarray | None = None      # pool of standardised hourly shocks
    train_end: pd.Timestamp | None = None
    diagnostics: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, train_end: str) -> "HourlyPriceModel":
        self.train_end = pd.Timestamp(train_end)
        d = df[df.ts <= self.train_end + pd.Timedelta(hours=23)].copy()
        d["L"] = d.groupby("month").y.transform("mean")        # realised monthly level
        d["x"] = d.y - d.L                                       # deviation from the month's level

        # 1) shape: last N months, by month-of-year x weekend x hour.
        #    Recent months get the shape right (solar keeps deepening the trough);
        #    month-of-year comes from the same calendar month a year earlier.
        recent = d[d.month > d.month.max() - pd.DateOffset(months=self.shape_window_months)]
        base = recent.groupby(["weekend", "hour"]).x.mean().unstack("hour")      # recent average shape
        seas = (d.groupby(["moy", "weekend", "hour"]).x.mean()
                 - d.groupby(["weekend", "hour"]).x.mean()).unstack("hour")      # seasonal tilt, all years
        idx = pd.MultiIndex.from_product([range(1, 13), [0, 1]], names=["moy", "weekend"])
        self.shape = pd.DataFrame([base.loc[w].values + seas.loc[(m, w)].values for m, w in idx],
                                  index=idx, columns=range(24))

        # 2) daily deviation D_d
        d["s"] = self.shape.to_numpy()[(d.moy - 1) * 2 + d.weekend, d.hour]     # rows ordered (month, weekend)
        d["r"] = d.x - d.s
        day = d.groupby("date").r.mean()
        self.phi_day, self.day_resid = _ar1(day.values - day.values.mean())

        # 3) hourly deviation e_{d,h}, AR(1) across consecutive hours
        d["e"] = d.r - d.date.map(day)
        e = d.sort_values("ts").e.values
        self.phi_hour, u = _ar1(e)
        hours = d.sort_values("ts").hour.values[1:]
        self.sigma_hour = np.array([u[hours == h].std() for h in range(24)])
        self.hour_resid_std = u / self.sigma_hour[hours]

        self.diagnostics = {
            "train_rows": len(d), "train_from": str(d.ts.min().date()), "train_to": str(d.ts.max().date()),
            "phi_day": round(self.phi_day, 3), "phi_hour": round(self.phi_hour, 3),
            "half_life_days": round(np.log(0.5) / np.log(self.phi_day), 2) if 0 < self.phi_day < 1 else None,
            "half_life_hours": round(np.log(0.5) / np.log(self.phi_hour), 2) if 0 < self.phi_hour < 1 else None,
            "daily_shock_sd": round(float(self.day_resid.std()), 3),
            "hourly_shock_sd_min_max": (round(float(self.sigma_hour.min()), 3), round(float(self.sigma_hour.max()), 3)),
            "hourly_shock_kurtosis": round(float(pd.Series(self.hour_resid_std).kurt()), 2),
        }
        return self

    # ------------------------------------------------------------------ simulate
    def _day_shapes(self, month: pd.Timestamp, days: pd.DatetimeIndex) -> np.ndarray:
        """Typical shape for each day; self.shape rows are ordered (month-of-year, weekend)."""
        return self.shape.to_numpy()[(month.month - 1) * 2 + (days.day_of_week >= 5).astype(int)]

    def _simulate_x(self, month: pd.Timestamp, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        """Deviation-from-level paths, shape (n_paths, days, 24), in log space."""
        days = pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="D")
        nd = len(days)
        s = self._day_shapes(month, days)                                                        # (nd,24)
        # daily AR(1), started from its stationary distribution
        be = _engine.get(self.engine)
        dshock = rng.choice(self.day_resid, size=(n_paths, nd))
        D = be.ar1_paths(dshock, self.phi_day, 1 / np.sqrt(max(1 - self.phi_day ** 2, 1e-6)))
        # hourly AR(1) across all hours of the month
        z = rng.choice(self.hour_resid_std, size=(n_paths, nd * 24))
        sig = np.tile(self.sigma_hour, nd)
        E = be.ar1_paths(z * sig[None, :], self.phi_hour, 1.0)
        return s[None] + D[:, :, None] + E.reshape(n_paths, nd, 24)

    def simulate_month(self, month, target_mean: float, n_paths: int = 2000, seed: int = 0) -> np.ndarray:
        """
        Simulated hourly prices (n_paths, days, 24) for `month`, with the level set so that the
        average simulated simple monthly mean (after the cap) equals `target_mean`.
        """
        month = pd.Timestamp(month)
        rng = np.random.default_rng(seed)
        x = self._simulate_x(month, n_paths, rng)
        # solve for the level: capped mean is monotone in L, so a few bisection steps suffice
        be = _engine.get(self.engine)
        L = be.solve_level(x, None, self.cap, self.cap, target_mean, np.log(100.0), np.log(self.cap * 3), 40)
        return be.prices(x, None, L, self.cap, self.cap)


def naive_shape_benchmark(df: pd.DataFrame, month: pd.Timestamp, target_mean: float) -> np.ndarray:
    """Benchmark: last month's average hourly shape, rescaled to the target mean. Returns (24,)."""
    prev = df[df.month == month - pd.DateOffset(months=1)]
    shape = prev.groupby("hour").price.mean().values
    return shape / shape.mean() * target_mean
