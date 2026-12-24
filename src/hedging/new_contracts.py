"""
Phase 6: what would a solar-hours or an evening-peak contract add?

Hypothetical monthly contracts, each settling on the simple average IEX price in its own hours:
    solar    09:00-17:00        evening  18:00-24:00
Hedges are set by matching hours, not by the price model: the user's hourly weights are fitted by
least squares with the hourly weights of the contracts available. Nothing is tuned on outcomes.

A contract that does not exist has no market price, so it is given a fair one: the price expected the
day before delivery, consistent with that day's MCX futures price. Existing contracts use real prices,
and are also shown at fair prices so that like is compared with like.

Expected prices by hour come from the simulator ("model") or from last month's daily pattern ("last_month").

Run after src.hedging.backtest, which saves reports/expected_profiles.csv:
      python -m src.hedging.new_contracts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.hedging.profiles import USERS, solar_shape, weights
from src.model.price_model import prepare_hourly
from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.risk_premium import load
from src.valuation.settlement import settlements_by_month

SOLAR_HOURS, EVENING_HOURS = (9, 17), (18, 24)
# better existing contract (Phase 5) and the one new contract that fits each user's hours.
# The 24x7 user is left out: at a fair price an all-hours contract fits it perfectly by construction.
FIT = {"two_shift": ("MCX", "All-hours + solar"), "evening": ("MCX", "All-hours + evening"), "solar": ("NSE", "All-hours + solar")}
PROFILE_FILE = REPORTS / "expected_profiles.csv"
H = [f"h{i:02d}" for i in range(24)]


def window(start: int, end: int) -> np.ndarray:
    h = np.arange(24)
    w = ((h >= start) & (h < end)).astype(float)
    return w / w.sum()


def match_hours(user: np.ndarray, contracts: np.ndarray) -> np.ndarray:
    """Hedge ratios (MWh of each contract per MWh of energy) whose combined hours best fit the user's."""
    return np.linalg.lstsq(contracts.T, user, rcond=None)[0]


def load_months() -> pd.DataFrame:
    """One row per month with actual and both kinds of expected hourly profile (24-vectors)."""
    e = pd.read_csv(PROFILE_FILE, parse_dates=["month"])
    t = load(); df = prepare_hourly(t["iex_hourly"])
    act = df.groupby(["month", "hour"]).price.mean().unstack()
    own = settlements_by_month(t["iex_dam_15min"], "mcp_rs_mwh", "mcv_mw").set_index("month")
    rows = []
    for r in e.itertuples():
        prev = r.month - pd.DateOffset(months=1)
        rows.append({"sample": r.sample, "month": r.month, "actual": act.loc[r.month].to_numpy(),
                     "model": np.array([getattr(r, h) for h in H]),
                     "last_month": act.loc[prev].to_numpy() * r.F_mcx / own.mcx[prev],
                     "gain_mcx": r.S_mcx - r.F_mcx, "gain_nse": r.S_nse - (r.E_nse if np.isnan(r.F_nse) else r.F_nse),
                     "gain_nse_fair": r.S_nse - r.E_nse})
    return pd.DataFrame(rows)


def evaluate(months: pd.DataFrame, user_w, basis: str = "model", solar=SOLAR_HOURS, evening=EVENING_HOURS) -> pd.DataFrame:
    """Surprise per month for each hedge. user_w: function month -> 24 weights."""
    flat, sol, eve = window(0, 24), window(*solar), window(*evening)
    out = {}
    for r in months.itertuples():
        w, miss = user_w(r.month), r.actual - getattr(r, basis)       # miss = actual minus expected, by hour
        e = float(w @ miss)
        def new(*c):
            c = np.array(c); return e - float(match_hours(w, c) @ (c @ miss))
        out[r.month] = {"No hedge": e, "MCX": e - r.gain_mcx, "NSE": e - r.gain_nse,
                        "All-hours, fair price": e - float(flat @ miss), "NSE, fair price": e - r.gain_nse_fair,
                        "All-hours + solar": new(flat, sol), "All-hours + evening": new(flat, eve),
                        "All-hours + both": new(flat, sol, eve)}
    return pd.DataFrame(out).T


rms = lambda x, axis=0: np.sqrt((np.asarray(x) ** 2).mean(axis=axis))


def removed(s: pd.DataFrame) -> pd.Series:
    return pd.Series(100 * (1 - rms(s) / rms(s["No hedge"])), index=s.columns)


def gain_range(s: pd.DataFrame, new: str, old: str, seed: int = 0) -> tuple[float, float]:
    """95% paired bootstrap range of the extra share removed by `new` over `old`."""
    i = np.random.default_rng(seed).integers(0, len(s), (5000, len(s)))
    f = lambda c: rms(s[c].to_numpy()[i], 1)
    return tuple(np.percentile(100 * (f(old) - f(new)) / f("No hedge"), [2.5, 97.5]))


def main():
    months = load_months()
    shape = solar_shape(pd.read_parquet(CLEAN / "solar_hourly_ist.parquet"))
    live = months[months["sample"] == "live"]
    who = {u: (lambda m, u=u: weights(u, m, shape)) for u in USERS}
    rows = []
    for name, ms, basis in (("live", live, "model"), ("live, last month's pattern", live, "last_month"),
                            ("live, without Sep 2026", live[live.month != "2026-09-01"], "model"),
                            ("replay", months[months["sample"] == "replay"], "model")):
        for u, (old, new) in FIT.items():
            f = who[u]; s = evaluate(ms, f, basis); r = removed(s)
            fair = max(r["All-hours, fair price"], r["NSE, fair price"])
            lo, hi = gain_range(s, new, old)
            rows.append({"check": name, "user": u, "unhedged_rs": rms(s["No hedge"]), **r.drop("No hedge").to_dict(),
                         "best_existing": r[old], "best_existing_fair": fair, "with_new": r[new], "left_rs": rms(s[new]), "gain_low": lo, "gain_high": hi})
    res = pd.DataFrame(rows)

    sens = []
    for sol in ((8, 16), (9, 17), (10, 16), (10, 18)):
        sens.append({"test": "solar plant, solar window", "hours": sol, "removed": removed(evaluate(live, who["solar"], solar=sol))["All-hours + solar"]})
    for eve in ((17, 22), (17, 23), (18, 22), (18, 24), (19, 23)):
        sens.append({"test": "evening buyer 17-23, evening window", "hours": eve, "removed": removed(evaluate(live, who["evening"], evening=eve))["All-hours + evening"]})
    for use in ((16, 22), (17, 23), (18, 22), (16, 24), (19, 24)):
        s = removed(evaluate(live, lambda m: window(*use)))
        sens.append({"test": "evening contract 18-24, buyer hours", "hours": use, "removed": s["All-hours + evening"], "mcx_alone": s["MCX"]})
    sens = pd.DataFrame(sens)
    ratios = pd.DataFrame({u: match_hours(np.mean([f(m) for m in live.month], axis=0), np.array([window(0, 24), window(*SOLAR_HOURS), window(*EVENING_HOURS)]))
                           for u, f in who.items()}, index=["all_hours", "solar", "evening"]).T
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    f1 = lambda x: f"{x:.1f}"
    print(res.to_string(index=False, float_format=f1)); print(sens.to_string(index=False, float_format=f1)); print(ratios.round(2).to_string())
    eve_cap = [(m.strftime("%y-%m"), round(float(window(*EVENING_HOURS) @ a))) for m, a in zip(live.month, live.actual)]
    print("Evening average price:", eve_cap)
    res.to_csv(REPORTS / "new_contracts.csv", index=False, float_format="%.2f")
    sens.to_csv(REPORTS / "new_contracts_sensitivity.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
