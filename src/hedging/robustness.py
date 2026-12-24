"""
Do the Phase 5 conclusions survive? Reads the saved backtest, so it runs in seconds.

A. Model-free: expected user price = futures price x last month's (user price / settlement) ratio.
B. Leave out September 2026, the most extreme month.
C. Which exchange is better, month-by-month paired comparison.
D. What the hedge costs, and whether the market is deep enough for a 10 MW user.

Run:  python -m src.hedging.robustness
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.hedging.backtest import STRATEGIES
from src.hedging.profiles import USERS, solar_shape, user_price, weights
from src.model.price_model import prepare_hourly
from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.risk_premium import load, traded_price
from src.valuation.settlement import settlements_by_month

LOT_MWH, SIZE_MW, SOLAR_KWH_PER_KWP_DAY = 50, 10, 4.6
rms = lambda a: float(np.sqrt(np.mean(np.square(a))))


def model_free(t, df, solar, own) -> pd.DataFrame:
    rows = []
    for m in t["mcx_ddr_monthly"].month:
        prev, end = m - pd.DateOffset(months=1), m - pd.Timedelta(days=1)
        F = {ex: traded_price(t["futures"], ex, m, end)[1] for ex in ("MCX", "NSE")}
        S = {ex: t["settle"][ex, m] for ex in ("MCX", "NSE")}
        for u in USERS:
            x_prev, x = (float(user_price(df[df.month == k].price.to_numpy().reshape(-1, 24), weights(u, k, solar))) for k in (prev, m))
            e = x - F["MCX"] * x_prev / own.mcx[prev]
            rows.append({"month": m, "user": u, "No hedge": e, "1:1 MCX": e - (S["MCX"] - F["MCX"]), "1:1 NSE": e - (S["NSE"] - F["NSE"])})
    return pd.DataFrame(rows)


def main():
    t = load(); df = prepare_hourly(t["iex_hourly"])
    solar = solar_shape(pd.read_parquet(CLEAN / "solar_hourly_ist.parquet"))
    own = settlements_by_month(t["iex_dam_15min"], "mcp_rs_mwh", "mcv_mw").set_index("month")
    b = pd.read_csv(REPORTS / "hedge_backtest_by_month.csv", parse_dates=["month"])
    live = b[b["sample"] == "live"]
    mf = model_free(t, df, solar, own)
    wide = {u: g.pivot(index="month", columns="strategy", values="surprise") for u, g in live.groupby("user")}
    rng, rows = np.random.default_rng(0), []
    for u in USERS:
        w, g = wide[u], mf[mf.user == u]
        no_sep = w.drop(pd.Timestamp("2026-09-01"))
        i = rng.integers(0, len(w), (5000, len(w)))
        r = lambda s: np.sqrt((w[s].to_numpy()[i] ** 2).mean(1))
        diff = 100 * (r("1:1 MCX") - r("1:1 NSE")) / r("No hedge")        # + means NSE removes more
        rem = lambda x, s: 100 * (1 - rms(x[s]) / rms(x["No hedge"]))
        rows.append({"user": u, **{f"{ex}_{k}": rem(x, f"1:1 {ex}") for k, x in (("main", w), ("model_free", g), ("no_sep26", no_sep)) for ex in ("MCX", "NSE")},
                     "nse_minus_mcx": rem(w, "1:1 NSE") - rem(w, "1:1 MCX"), "diff_low": np.percentile(diff, 2.5), "diff_high": np.percentile(diff, 97.5)})
    rob = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    f1 = lambda x: f"{x:.1f}"
    print("Share of surprise removed, one-for-one hedges, live contracts (%)"); print(rob.to_string(index=False, float_format=f1))

    gain = live.groupby(["user", "strategy"]).hedge_gain.mean().unstack()[STRATEGIES]
    print("\nAverage futures gain (+) or loss (-) per MWh, long side (sellers have the opposite sign)"); print(gain.to_string(float_format=f1))

    depth = []
    for ex in ("MCX", "NSE"):
        f = t["futures"]; f = f[(f.exchange == ex)]
        for m in t["mcx_ddr_monthly"].month:
            g = f[(f.contract_month == m) & (f.trade_date < m)].tail(5)
            depth.append({"exchange": ex, "month": m, "avg_lots_last5": g.volume_lots.fillna(0).mean(), "oi_lots": g.oi_lots.iloc[-1]})
    d = pd.DataFrame(depth)
    need = {"24x7 factory": SIZE_MW * 24 * 30 / LOT_MWH, "Solar plant": SIZE_MW * SOLAR_KWH_PER_KWP_DAY * 30 / LOT_MWH}
    print("\nLots needed by a 10 MW user:", {k: round(v) for k, v in need.items()})
    print(d.groupby("exchange")[["avg_lots_last5", "oi_lots"]].describe().T.to_string(float_format=f1))
    rob.to_csv(REPORTS / "hedge_robustness.csv", index=False, float_format="%.2f")
    d.to_csv(REPORTS / "market_depth.csv", index=False, float_format="%.1f")


if __name__ == "__main__":
    main()
