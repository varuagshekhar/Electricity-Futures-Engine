"""
Two-regime extension of the hourly price model.

Each (day, hour) is either CAPPED (price = ceiling) or NORMAL (price from HourlyPriceModel,
fitted on uncapped hours only). The capped state:
  * is persistent: per hour of day, a two-state Markov chain across days
    (P[capped today | capped yesterday] = p11, estimated from data);
  * is more likely in high-price months: monthly capped share = logistic(a + b * log(monthly mean)),
    fitted on months under the Rs 10,000 ceiling;
  * is concentrated in certain hours: hour profile from the most recent 12 months.
Given a target monthly mean, the normal-state level is solved so the simulated mean matches it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import engine as _engine

from .price_model import CAP, HourlyPriceModel, _ar1


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


@dataclass
class CapRegimePriceModel(HourlyPriceModel):
    cap_tol: float = 0.5
    share_half_life_months: float = 6.0
    rho: float = 0.0                         # link of capped state to the common daily shock
    p11: np.ndarray | None = None            # (24,) persistence of the capped state
    hour_profile: np.ndarray | None = None   # (24,) relative propensity to cap, mean 1
    share_coef: tuple = (np.nan, np.nan)     # logistic: capped share vs log monthly mean
    regime_diag: dict = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, train_end: str) -> "CapRegimePriceModel":
        self.train_end = pd.Timestamp(train_end)
        d = df[df.ts <= self.train_end + pd.Timedelta(hours=23)].copy()
        d["capped"] = d.price >= self.cap - self.cap_tol

        # ---- capped-state model (Rs 10,000 era only)
        c = d[d.ts >= "2023-04-01"].sort_values("ts")
        m = c.groupby("month").agg(share=("capped", "mean"), mean=("price", "mean"))
        X = np.c_[np.ones(len(m)), np.log(m["mean"])]
        age = ((m.index.max() - m.index) / pd.Timedelta(days=30.44)).values
        w = np.sqrt(0.5 ** (age / self.share_half_life_months))       # recent months count more
        a, b = np.linalg.lstsq(X * w[:, None], _logit(m.share.values) * w, rcond=None)[0]
        self.share_coef = (float(a), float(b))
        recent = c[c.month > c.month.max() - pd.DateOffset(months=self.shape_window_months)]
        prof = recent.groupby("hour").capped.mean().reindex(range(24)).fillna(0).values
        self.hour_profile = prof / prof.mean() if prof.mean() > 0 else np.ones(24)
        c["prev"] = c.groupby("hour").capped.shift(1)
        p11 = c[c.prev == True].groupby("hour").capped.mean().reindex(range(24))   # noqa: E712
        self.p11 = p11.fillna(p11.mean()).clip(0.05, 0.98).values

        # ---- normal-state model: same structure, fitted on uncapped hours only
        unc = d.copy()
        unc.loc[unc.capped, "y"] = np.nan
        self._fit_normal(unc)
        fitted = np.c_[np.ones(len(m)), np.log(m["mean"])] @ np.array(self.share_coef)
        self.regime_diag = {
            "share_logit_a": round(a, 3), "share_logit_b": round(b, 3),
            "share_fit_corr": round(float(np.corrcoef(fitted, _logit(m.share.values))[0, 1]), 3),
            "p11_mean": round(float(self.p11.mean()), 3),
        }
        self.diagnostics.update(self.regime_diag)
        return self

    def _fit_normal(self, d: pd.DataFrame) -> None:
        """HourlyPriceModel.fit logic, tolerant of missing (capped) observations."""
        d = d.copy()
        d["L"] = d.groupby("month").y.transform("mean")
        d["x"] = d.y - d.L
        recent = d[d.month > d.month.max() - pd.DateOffset(months=self.shape_window_months)]
        base = recent.groupby(["weekend", "hour"]).x.mean().unstack("hour")
        overall = d.groupby(["weekend", "hour"]).x.mean()
        seas = (d.groupby(["moy", "weekend", "hour"]).x.mean() - overall).unstack("hour").fillna(0)
        base = base.T.fillna(base.T.mean()).T.fillna(0)   # hour never uncapped recently -> neighbour avg
        idx = pd.MultiIndex.from_product([range(1, 13), [0, 1]], names=["moy", "weekend"])
        self.shape = pd.DataFrame([base.loc[w].values + seas.loc[(mm, w)].values for mm, w in idx],
                                  index=idx, columns=range(24))
        d["s"] = self.shape.to_numpy()[(d.moy - 1) * 2 + d.weekend, d.hour]     # rows ordered (month, weekend)
        d["r"] = d.x - d.s
        day = d.groupby("date").r.mean().dropna()
        self.phi_day, self.day_resid = _ar1(day.values - day.values.mean())
        d["e"] = d.r - d.date.map(day)
        d = d.sort_values("ts")
        e = d.e.values; h = d.hour.values
        ok = ~np.isnan(e[:-1]) & ~np.isnan(e[1:])               # only consecutive uncapped pairs
        x0, x1 = e[:-1][ok], e[1:][ok]
        self.phi_hour = float(np.dot(x0, x1) / np.dot(x0, x0))
        u = x1 - self.phi_hour * x0; hu = h[1:][ok]
        self.sigma_hour = np.array([u[hu == k].std() if (hu == k).sum() > 30 else np.nan for k in range(24)])
        self.sigma_hour = np.where(np.isnan(self.sigma_hour), np.nanmean(self.sigma_hour), self.sigma_hour)
        self.hour_resid_std = u / self.sigma_hour[hu]
        self.diagnostics = {
            "train_from": str(d.ts.min().date()), "train_to": str(d.ts.max().date()),
            "phi_day": round(self.phi_day, 3), "phi_hour": round(self.phi_hour, 3),
            "half_life_days": round(np.log(0.5) / np.log(self.phi_day), 2) if 0 < self.phi_day < 1 else None,
            "half_life_hours": round(np.log(0.5) / np.log(self.phi_hour), 2) if 0 < self.phi_hour < 1 else None,
            "daily_shock_sd": round(float(self.day_resid.std()), 3),
            "hourly_shock_kurtosis": round(float(pd.Series(self.hour_resid_std).kurt()), 2),
        }


    def _uniforms(self, n_paths: int, nd: int) -> np.ndarray:
        """
        Uniform draws for the capped-state chain. A high common daily shock (the same one that
        lifts that day's normal-state prices, stored in self._last_D) makes capping more likely in
        every hour of that day: u = Phi(-rho * z_day + sqrt(1 - rho^2) * eps).
        """
        from scipy.stats import norm
        rng = self._rng
        eps = rng.standard_normal((n_paths, nd, 24))
        D = self._last_D
        z = (D - D.mean()) / (D.std() + 1e-12)
        return norm.cdf(-self.rho * z[:, :, None] + np.sqrt(1 - self.rho ** 2) * eps)

    def _simulate_x(self, month, n_paths, rng):
        out = super()._simulate_x(month, n_paths, rng)
        # recover the daily component for the copula (mean over hours minus the shape)
        days = pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="D")
        s = self._day_shapes(month, days)
        self._last_D = (out - s[None]).mean(axis=2)
        return out

    def calibrate_rho(self, df: pd.DataFrame, grid=(0.0, 0.3, 0.5, 0.7, 0.85, 0.95), n_paths: int = 300) -> float:
        """Pick rho so the day-to-day variability of the capped share matches training months."""
        d = df[(df.ts >= "2023-04-01") & (df.ts <= self.train_end + pd.Timedelta(hours=23))].copy()
        d["capped"] = d.price >= self.cap - self.cap_tol
        daily = d.groupby(["month", "date"]).capped.mean()
        mstats = daily.groupby("month").agg(["mean", "std"])
        mstats = mstats[mstats["mean"] > 0.05].tail(12)
        target_sd = float(mstats["std"].mean())
        means = d.groupby("month").price.mean().reindex(mstats.index)
        best, best_err = 0.0, np.inf
        for r in grid:
            self.rho = r
            sds = []
            for mo, tm in means.items():
                sim = self.simulate_month(mo, tm, n_paths, seed=7)
                sds.append(((sim >= self.cap - self.cap_tol).mean(axis=2)).std(axis=1).mean())
            err = abs(np.mean(sds) - target_sd)
            if err < best_err:
                best, best_err = r, err
        self.rho = best
        self.diagnostics.update({"rho": best, "target_daily_capshare_sd": round(target_sd, 3)})
        return best

    def capped_share_for(self, target_mean: float) -> float:
        a, b = self.share_coef
        return float(1 / (1 + np.exp(-(a + b * np.log(target_mean)))))

    def _hour_probs(self, share: float) -> np.ndarray:
        """Per-hour stationary capped probability with mean = share."""
        lo, hi = 0.0, 50.0
        for _ in range(50):
            k = (lo + hi) / 2
            pi = np.clip(k * self.hour_profile, 0, 0.97)
            lo, hi = (k, hi) if pi.mean() < share else (lo, k)
        return np.clip(((lo + hi) / 2) * self.hour_profile, 0, 0.97)

    def simulate_month(self, month, target_mean: float, n_paths: int = 2000, seed: int = 0) -> np.ndarray:
        month = pd.Timestamp(month)
        rng = np.random.default_rng(seed)
        x = self._simulate_x(month, n_paths, rng)                  # normal-state deviations
        nd = x.shape[1]
        self._rng = rng
        pi = self._hour_probs(self.capped_share_for(target_mean))
        p11 = np.maximum(self.p11, pi + 1e-6)                       # keep chain valid
        p01 = np.clip(pi * (1 - p11) / np.maximum(1 - pi, 1e-6), 0, 1)
        be = _engine.get(self.engine)
        U = self._uniforms(n_paths, nd)
        S = be.markov_states(U, pi, p11, p01)
        L = be.solve_level(x, S, self.cap, self.cap - 1, target_mean, np.log(100.0), np.log(self.cap * 3), 40)
        return be.prices(x, S, L, self.cap, self.cap - 1)
