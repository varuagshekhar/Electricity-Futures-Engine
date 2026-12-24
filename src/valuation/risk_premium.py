"""
Phase 4: do India's electricity futures trade above or below where prices end up?

1. Realised premium   = futures price / final settlement - 1, per contract, at fixed dates.
2. Forecast contest   = futures vs our real-time forecast vs "last 30 days" as predictors of settlement.
3. Relative value     = NSE price implied by MCX's price through the price + volume simulation,
                        compared with NSE's market price and with the realised ratio.

Run:  python -m src.valuation.risk_premium
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from src.model.cap_regime import CapRegimePriceModel
from src.model.price_model import prepare_hourly
from src.model.volume_model import HourlyVolumeModel
from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.forecast import calibrate, forecast_month
from src.valuation.settlement import mcx_settlement, nse_settlement, settlements_by_month

STALE_DAYS = 7            # a price counts only if the contract traded within this many calendar days
HORIZONS = {"2 months before delivery": 2, "1 month before delivery": 1, "day before delivery": 0}
N_PATHS = 2000


def load() -> dict:
    t = {n: pd.read_parquet(CLEAN / f"{n}.parquet") for n in
         ("iex_daily", "iex_dam_15min", "iex_hourly", "mcx_futures_daily", "nse_futures_daily",
          "mcx_ddr_monthly", "nse_ddr_monthly")}
    d = t["iex_daily"].set_index("date")
    t["daily"] = {"MCX": d.mcp_mean, "NSE": d.mcp_vwap}
    t["futures"] = pd.concat([t["mcx_futures_daily"], t["nse_futures_daily"]], ignore_index=True)
    s = pd.concat([t["mcx_ddr_monthly"].assign(exchange="MCX", settle=lambda x: x.mcx_ddr),
                   t["nse_ddr_monthly"].assign(exchange="NSE", settle=lambda x: x.nse_ddr)])
    months = t["mcx_ddr_monthly"].month
    t["settle"] = s[s.month.isin(months)].set_index(["exchange", "month"]).settle
    return t


def traded_price(fut: pd.DataFrame, ex: str, month: pd.Timestamp, asof: pd.Timestamp):
    """Last close on a day the contract really traded, at most STALE_DAYS old; else None."""
    g = fut[(fut.exchange == ex) & (fut.contract_month == month) & fut.traded & (fut.trade_date <= asof)
            & (fut.trade_date > asof - pd.Timedelta(days=STALE_DAYS))]
    return None if g.empty else (g.trade_date.iloc[-1], float(g.close.iloc[-1]))


def premium_table(t: dict, params: dict) -> pd.DataFrame:
    rows = []
    for (ex, month), settle in t["settle"].items():
        for name, back in HORIZONS.items():
            asof = month - pd.DateOffset(months=back) - pd.Timedelta(days=1)
            hit = traded_price(t["futures"], ex, month, asof)
            if hit is None:
                continue
            date, price = hit
            daily, known = t["daily"][ex], date + pd.Timedelta(days=1)
            rows.append({"exchange": ex, "month": month, "horizon": name, "trade_date": date, "futures": price,
                         "settlement": settle, "premium_%": (price / settle - 1) * 100,
                         "model": forecast_month(daily, known, month, params[ex]["g"], params[ex]["tau"]),
                         "last30": daily[:known].iloc[-30:].mean()})
    return pd.DataFrame(rows)


def summarise(tab: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for (ex, hz), g in tab.groupby(["exchange", "horizon"], sort=False):
        x = g["premium_%"].to_numpy()
        boot = rng.choice(x, (20000, len(x))).mean(axis=1)
        err = {k: (g[k] / g.settlement - 1).abs().mean() * 100 for k in ("futures", "model", "last30")}
        rows.append({"exchange": ex, "horizon": hz, "contracts": len(x), "mean_premium_%": x.mean(),
                     "median_%": np.median(x), "sd_%": x.std(ddof=1),
                     # smallest true premium this many contracts would detect 80% of the time
                     "detectable_%": 2.8 * x.std(ddof=1) / np.sqrt(len(x)), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                     "p_value": stats.ttest_1samp(x, 0).pvalue, "share_above": (x > 0).mean() * 100,
                     "err_futures_%": err["futures"], "err_model_%": err["model"], "err_last30_%": err["last30"]})
    return pd.DataFrame(rows)


def relative_value(t: dict) -> pd.DataFrame:
    """NSE/MCX settlement ratio: model (fitted on earlier months only) vs realised vs market."""
    df = prepare_hourly(t["iex_hourly"])
    real = settlements_by_month(t["iex_dam_15min"], "mcp_rs_mwh", "mcv_mw").set_index("month")
    first = CapRegimePriceModel().fit(df, "2025-06-30")
    rho = first.calibrate_rho(df)                       # pre-launch data only, then frozen
    months = list(t["mcx_ddr_monthly"].month)
    rows = Parallel(n_jobs=min(4, os.cpu_count() or 1), prefer="threads")(
        delayed(_relative_value_month)(t, df, real, rho, m) for m in months)
    return pd.DataFrame(rows).assign(rho=rho)


def _relative_value_month(t, df, real, rho, month) -> dict:
    end = month - pd.Timedelta(days=1)
    pm = CapRegimePriceModel().fit(df, end); pm.rho = rho
    vm = HourlyVolumeModel().fit(df, end)

    def ratio(target_mcx):
        """Simulate so that the expected MCX settlement equals target_mcx; return E[NSE] / E[MCX]."""
        simple = target_mcx
        for _ in range(3):
            p = pm.simulate_month(month, simple, N_PATHS, seed=42)
            v = vm.simulate(month, p, seed=43)
            m = mcx_settlement(p, v).mean()
            simple = min(simple * target_mcx / m, 9500.0)
        return nse_settlement(p, v).mean() / m

    prev, mcx, nse = real.loc[month - pd.DateOffset(months=1)], t["settle"]["MCX", month], t["settle"]["NSE", month]
    row = {"month": month, "ratio_real": nse / mcx, "ratio_model_at_actual_level": ratio(mcx),
           "ratio_last_month": prev.nse / prev.mcx}
    m_hit, n_hit = (traded_price(t["futures"], ex, month, end) for ex in ("MCX", "NSE"))
    if m_hit and n_hit:
        r = ratio(m_hit[1])
        row |= {"mcx_price": m_hit[1], "nse_price": n_hit[1], "ratio_market": n_hit[1] / m_hit[1],
                "ratio_model": r, "nse_implied": r * m_hit[1], "nse_rich_%": (n_hit[1] / (r * m_hit[1]) - 1) * 100}
    return row


def main():
    t = load()
    params = {ex: calibrate(s) for ex, s in t["daily"].items()}
    print("Forecast settings (pre-launch data only):", json.dumps(params))
    tab = premium_table(t, params)
    summ = summarise(tab)
    rv = relative_value(t)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(summ.round(2).to_string(index=False))
    print(rv.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    tab.to_csv(REPORTS / "risk_premium_by_contract.csv", index=False, float_format="%.2f")
    summ.round(3).to_csv(REPORTS / "risk_premium_summary.csv", index=False)
    rv.to_csv(REPORTS / "relative_value.csv", index=False, float_format="%.4f")
    e = lambda c, ref="ratio_real": (rv[c] / rv[ref] - 1).abs().mean() * 100
    print("NSE/MCX ratio, mean abs error %:", {c: round(float(e(c)), 1) for c in
          ("ratio_model_at_actual_level", "ratio_last_month", "ratio_market", "ratio_model")})
    return tab, summ, rv, params


if __name__ == "__main__":
    main()
