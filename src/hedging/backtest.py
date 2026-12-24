"""
Phase 5: how much price risk do monthly futures remove for real users?

For each month, standing on the day before delivery and using only data known then:
  1. simulate hourly prices and volumes, including uncertainty about the month's overall level
     (sized by our own past forecast errors);
  2. choose hedge ratios for each user;
  3. apply them to what actually happened: real prices, official settlements, traded futures prices.

Surprise = realised price after hedging minus the price expected on the day before delivery.
"live"    16 contracts with real futures prices.
"replay"  the 13 months before launch, with our forecast standing in for the missing futures price.

Run:  python -m src.hedging.backtest
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.hedging.optimiser import cvar, min_cvar, min_variance, min_variance_capped
from src.hedging.profiles import SELLERS, USERS, solar_shape, user_price, weights
from src.model.cap_regime import CapRegimePriceModel
from src.model.price_model import prepare_hourly
from src.model.volume_model import HourlyVolumeModel
from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.forecast import calibrate, forecast_month
from src.valuation.risk_premium import load, traded_price
from src.valuation.settlement import mcx_settlement, nse_settlement, settlements_by_month

N_SCEN = 2000
RHO = 0.7                 # Phase 4 value, calibrated on pre-launch data
STRATEGIES = ["No hedge", "1:1 MCX", "1:1 NSE", "Best MCX", "Best NSE", "Best mix", "Capped mix", "Cost-at-risk mix"]


def level_errors(simple: pd.Series, params: dict) -> pd.Series:
    """log(actual / forecast) of the monthly average price, forecast made the day before each month."""
    out = {}
    for m in pd.date_range("2023-05-01", simple.index.max().replace(day=1) - pd.DateOffset(months=1), freq="MS"):
        f = forecast_month(simple, m, m, params["g"], params["tau"])
        out[m] = np.log(simple[m:m + pd.offsets.MonthEnd(0)].mean() / f)
    return pd.Series(out)


def scenarios(df, month, target_mcx: float, errors: np.ndarray, seed: int = 42, n: int = N_SCEN, asof=None):
    """
    Prices, volumes (n, days, 24) whose average MCX settlement equals target_mcx.
    Models are fitted on data up to `asof`, the decision date: the date of the futures prices used,
    so that no information after the trade enters the hedge (default: the day before delivery).
    """
    end = month - pd.Timedelta(days=1) if asof is None else pd.Timestamp(asof)
    pm = CapRegimePriceModel().fit(df, end); pm.rho = RHO
    vm = HourlyVolumeModel().fit(df, end)
    mult = np.exp(errors - errors.mean())
    each = int(np.ceil(n / len(mult)))
    centre = target_mcx
    for _ in range(4):
        p = np.concatenate([pm.simulate_month(month, float(np.clip(centre * k, 500, 9500)), each, seed=seed + i)
                            for i, k in enumerate(mult)])
        v = vm.simulate(month, p, seed=seed + 999)
        centre *= target_mcx / mcx_settlement(p, v).mean()
    return p, v


def hedge_ratios(x, S, seller) -> dict:
    z = np.zeros(2)
    return {"No hedge": z, "1:1 MCX": np.array([1.0, 0.0]), "1:1 NSE": np.array([0.0, 1.0]),
            "Best MCX": np.r_[min_variance(x, S[:, :1]), 0.0], "Best NSE": np.r_[0.0, min_variance(x, S[:, 1:])],
            "Best mix": min_variance(x, S), "Capped mix": min_variance_capped(x, S), "Cost-at-risk mix": min_cvar(x, S, seller)}


def one_month(df, solar, month, F, S_real, errors, sample, asof=None, seed=42) -> tuple[list[dict], dict]:
    p, v = scenarios(df, month, F[0], errors, seed, asof=asof)
    S = np.c_[mcx_settlement(p, v), nse_settlement(p, v)]
    profile = {"sample": sample, "month": month, "decision_date": asof, "F_mcx": F[0], "F_nse": F[1], "S_mcx": S_real[0], "S_nse": S_real[1],
               "E_nse": S[:, 1].mean(), **{f"h{i:02d}": x for i, x in enumerate(p.mean(axis=(0, 1)))}}
    if np.isnan(F[1]):
        F = np.array([F[0], S[:, 1].mean()])
    actual = df[df.month == month].price.to_numpy().reshape(-1, 24)
    rows = []
    for user in USERS:
        w, seller = weights(user, month, solar), user in SELLERS
        x, x_real = user_price(p, w), float(user_price(actual, w))
        for name, h in hedge_ratios(x, S, seller).items():
            dev = (x - x.mean()) - (S - S.mean(axis=0)) @ h
            rows.append({"sample": sample, "month": month, "user": user, "strategy": name, "h_mcx": h[0], "h_nse": h[1],
                         "expected": x.mean(), "realised": x_real, "hedge_gain": float(h @ (S_real - F)), "surprise": x_real - x.mean() - float(h @ (S_real - F)),
                         "sim_sd": dev.std(), "sim_cvar": cvar(-dev if seller else dev)})
    return rows, profile


def month_jobs(t: dict) -> list[tuple]:
    """(month, futures prices, settlements, past forecast errors, sample, decision date) for every backtest month."""
    simple = t["daily"]["MCX"]
    params = calibrate(simple)
    errs = level_errors(simple, params)
    own = settlements_by_month(t["iex_dam_15min"], "mcp_rs_mwh", "mcv_mw").set_index("month")
    nse_ddr = t["nse_ddr_monthly"].set_index("month").nse_ddr
    jobs = []
    for m in pd.date_range("2024-07-01", "2026-11-01", freq="MS"):
        end, past = m - pd.Timedelta(days=1), errs[errs.index < m].to_numpy()
        if ("MCX", m) in t["settle"].index:
            hits = [traded_price(t["futures"], ex, m, end) for ex in ("MCX", "NSE")]
            F = np.array([h[1] for h in hits])
            asof = max(h[0] for h in hits)          # decide when both prices are known, not later
            # a month's forecast error is known only once its last day-ahead price is (published the day before)
            known = errs.index + pd.offsets.MonthEnd(0) <= asof + pd.Timedelta(days=1)
            past = errs[known & (errs.index < m)].to_numpy()
            jobs.append((m, F, np.array([t["settle"]["MCX", m], t["settle"]["NSE", m]]), past, "live", asof))
        else:
            F = np.array([forecast_month(simple, m, m, params["g"], params["tau"]), np.nan])
            jobs.append((m, F, np.array([own.mcx[m], nse_ddr[m]]), past, "replay", end))
    return jobs


def run(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest rows, and the expected hourly prices per month (used by new_contracts)."""
    t = load()
    df = prepare_hourly(t["iex_hourly"])
    solar = solar_shape(pd.read_parquet(CLEAN / "solar_hourly_ist.parquet"))
    res = Parallel(n_jobs=min(6, os.cpu_count() or 1))(delayed(one_month)(df, solar, *j, seed) for j in month_jobs(t))
    return pd.DataFrame([r for rows, _ in res for r in rows]), pd.DataFrame([p for _, p in res])


def summarise(b: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Typical surprise (root mean square, Rs/MWh) and the share removed, with a paired bootstrap range."""
    rng, rows = np.random.default_rng(seed), []
    rms = lambda a, axis=None: np.sqrt((a ** 2).mean(axis=axis))
    for (sample, user), g in b.groupby(["sample", "user"], sort=False):
        w = g.pivot(index="month", columns="strategy", values="surprise")
        idx = rng.integers(0, len(w), (5000, len(w)))
        for s in STRATEGIES:
            q = g[g.strategy == s]
            boot = 1 - rms(w[s].to_numpy()[idx], 1) / rms(w["No hedge"].to_numpy()[idx], 1)
            hurt = -w[s] if user in SELLERS else w[s]
            rows.append({"sample": sample, "user": user, "strategy": s, "months": len(w), "h_mcx": q.h_mcx.mean(),
                         "h_nse": q.h_nse.mean(), "surprise_rs": rms(w[s]), "removed_%": 100 * (1 - rms(w[s]) / rms(w["No hedge"])),
                         "low_%": 100 * np.percentile(boot, 2.5), "high_%": 100 * np.percentile(boot, 97.5),
                         "variance_removed_%": 100 * (1 - w[s].var() / w["No hedge"].var()), "worst_month_rs": hurt.max(),
                         "sim_sd_rs": np.sqrt((q.sim_sd ** 2).mean()), "sim_cvar_rs": q.sim_cvar.mean()})
    return pd.DataFrame(rows)


def main():
    b, profiles = run(); s = summarise(b)
    profiles.to_csv(REPORTS / "expected_profiles.csv", index=False, float_format="%.4f")
    b.to_csv(REPORTS / "hedge_backtest_by_month.csv", index=False, float_format="%.3f")
    s.to_csv(REPORTS / "hedge_backtest_summary.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return b, s


if __name__ == "__main__":
    main()
