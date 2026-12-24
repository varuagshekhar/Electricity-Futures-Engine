"""
Settlement audit: which formula do the exchanges really use, and why do MCX and NSE differ?

1. Candidate formulas (A-D) on IEX 15-minute data, scored against the official due date rates.
2. The MCX rule is FROZEN on FREEZE_DATE. Any official settlement for a month that ends after that
   date is an out-of-sample test of the frozen rule (add the new MCX DDR file, rebuild, rerun).
3. Spread attribution, an exact accounting identity for every month since April 2022:

       M - N = (M - Mf) + (Mf - A) + (A - B) + (B - N)
               residual   across     within    exchange
               vs rule    days       days      composition

   M  official MCX settlement (or the frozen rule's value before MCX launched)
   Mf frozen MCX rule on IEX data: days weighted by volume, simple average within each day
   A  simple average of all IEX blocks
   B  simple average of daily IEX volume-weighted prices (NSE's rule, IEX volumes only)
   N  official NSE settlement (three exchanges)

   The two middle terms are covariances, not fitted quantities:
       Mf - A = cov_days(daily mean price, daily volume) / mean daily volume
       A - B  = - mean_days[ cov_blocks(price, volume) / mean block volume ]

Run:  python -m src.valuation.settlement_audit
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.settlement import mcx_settlement, nse_settlement

FREEZE_DATE = pd.Timestamp("2026-12-24")
FROZEN_RULE = "MCX = sum_d V_d * mean_t(P_dt) / sum_d V_d   (IEX DAM, 15-minute blocks, V = cleared volume)"

CANDIDATES = {
    "A simple average of all blocks": lambda p, v: p.mean(),
    "B volume-weighted average of all blocks": lambda p, v: (p * v).sum() / v.sum(),
    "C simple average of daily VWAPs (NSE rule)": lambda p, v: nse_settlement(p, v),
    "D volume-weighted average of daily simple means (frozen MCX rule)": lambda p, v: mcx_settlement(p, v),
}


def monthly_arrays(q: pd.DataFrame):
    """Complete calendar months only (every day present, 96 blocks each)."""
    for month, g in q.groupby(q.date.dt.to_period("M")):
        nd = g.date.nunique()
        if len(g) != nd * 96 or nd != month.days_in_month:
            continue
        yield month.to_timestamp(), nd, g.mcp_rs_mwh.to_numpy(float).reshape(nd, 96), g.mcv_mw.to_numpy(float).reshape(nd, 96)


def candidate_table(q, mcx_ddr, nse_ddr) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for month, nd, p, v in monthly_arrays(q):
        rows.append({"month": month, "days": nd, **{k: f(p, v) for k, f in CANDIDATES.items()}})
    c = pd.DataFrame(rows)
    official = {"MCX": mcx_ddr.set_index("month").mcx_ddr, "NSE": nse_ddr.set_index("month").nse_ddr}
    score = []
    for ex, s in official.items():
        x = c.set_index("month").join(s.rename("official"), how="inner").dropna()
        if ex == "NSE":
            x = x[x.index.isin(official["MCX"].index)]   # same months as MCX, for a like-for-like table
        for k in CANDIDATES:
            e = (x[k] / x.official - 1) * 100
            score.append({"official": ex, "formula": k, "months": len(x), "mean_abs_err_%": e.abs().mean(),
                          "max_abs_err_%": e.abs().max(), "rmse_rs": np.sqrt(((x[k] - x.official) ** 2).mean()),
                          "within_0.1%": int((e.abs() < 0.1).sum())})
    return c, pd.DataFrame(score)


def attribution(q, mcx_ddr, nse_ddr) -> pd.DataFrame:
    M_off = mcx_ddr.set_index("month").mcx_ddr
    N_off = nse_ddr.set_index("month").nse_ddr
    rows = []
    for month, nd, p, v in monthly_arrays(q):
        if month not in N_off.index:
            continue
        dmean, dvol = p.mean(1), v.sum(1)
        A = p.mean()
        Mf = mcx_settlement(p, v)
        B = nse_settlement(p, v)
        # covariance forms of the two weighting effects (identities, checked below)
        across = np.mean((dmean - dmean.mean()) * (dvol - dvol.mean())) / dvol.mean()
        within = -np.mean([np.mean((p[d] - p[d].mean()) * (v[d] - v[d].mean())) / v[d].mean() for d in range(nd)])
        M = M_off.get(month, np.nan)
        official_mcx = not np.isnan(M)
        M = M if official_mcx else Mf
        N = N_off[month]
        rows.append({"month": month, "official_mcx": official_mcx, "M": M, "N": N, "spread": M - N,
                     "residual_vs_rule": M - Mf, "across_days": Mf - A, "within_day": A - B, "exchange_mix": B - N,
                     "across_days_cov": across, "within_day_cov": within,
                     "spread_%": (M / N - 1) * 100})
    a = pd.DataFrame(rows)
    a["identity_error"] = a.spread - a[["residual_vs_rule", "across_days", "within_day", "exchange_mix"]].sum(axis=1)
    return a


def drivers(q, a) -> pd.DataFrame:
    """Month-level correlates of the within-day weighting effect (57 months, IEX data)."""
    q = q.assign(month=q.date.dt.to_period("M").dt.to_timestamp(), hour=q.ts.dt.hour)
    mm = q.groupby("month").agg(cap_share=("mcp_rs_mwh", lambda s: (s >= 9999.5).mean()),
                                price_vol_corr=("mcp_rs_mwh", lambda s: s.corr(q.loc[s.index, "mcv_mw"])))
    mid = q[q.hour.between(11, 14)].groupby("month").mcp_rs_mwh.mean()
    eve = q[q.hour.between(18, 22)].groupby("month").mcp_rs_mwh.mean()
    mm["midday_to_evening"] = mid / eve
    x = a.set_index("month").join(mm)
    x["within_day_%"] = x.within_day / x.N * 100
    rows = []
    for col, label in (("price_vol_corr", "price-volume correlation"), ("cap_share", "share of blocks at the cap"),
                       ("midday_to_evening", "midday / evening price ratio")):
        r, pr = stats.pearsonr(x[col], x["within_day_%"])
        s, ps = stats.spearmanr(x[col], x["within_day_%"])
        rows.append({"driver": label, "months": len(x), "pearson_r": r, "pearson_p": pr, "spearman_rho": s, "spearman_p": ps})
    return pd.DataFrame(rows)


def main():
    q = pd.read_parquet(CLEAN / "iex_dam_15min.parquet")
    mcx_ddr = pd.read_parquet(CLEAN / "mcx_ddr_monthly.parquet")
    nse_ddr = pd.read_parquet(CLEAN / "nse_ddr_monthly.parquet")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

    cand, score = candidate_table(q, mcx_ddr, nse_ddr)
    print("1. Candidate settlement formulas vs official due date rates"); print(score.round(3).to_string(index=False))

    frozen = cand.set_index("month")["D volume-weighted average of daily simple means (frozen MCX rule)"]
    off = mcx_ddr.set_index("month")
    oos = off[off.expiry > FREEZE_DATE]
    fz = {"rule": FROZEN_RULE, "frozen_on": str(FREEZE_DATE.date()),
          "in_sample_months": int((off.expiry <= FREEZE_DATE).sum()),
          "out_of_sample": [{"month": str(m.date()), "official": float(r.mcx_ddr), "rule": float(frozen.get(m, np.nan)),
                             "error_%": float((frozen.get(m, np.nan) / r.mcx_ddr - 1) * 100)} for m, r in oos.iterrows()],
          "pending_predictions": {str(m.date()): float(v) for m, v in frozen.items() if m > off.index.max()},
          "note": "A prediction appears once a month's IEX data is complete; compare it with MCX's official DDR when published."}
    print("\n2. Frozen MCX rule:", json.dumps(fz, indent=1))

    a = attribution(q, mcx_ddr, nse_ddr)
    assert a.identity_error.abs().max() < 1e-6, "accounting identity broken"
    assert np.allclose(a.across_days, a.across_days_cov) and np.allclose(a.within_day, a.within_day_cov), "covariance forms broken"
    live = a[a.official_mcx]
    print("\n3. Spread attribution, months with official MCX settlements (Rs/MWh)")
    print(live[["month", "M", "N", "spread", "residual_vs_rule", "across_days", "within_day", "exchange_mix", "spread_%"]].round(1).to_string(index=False))
    share = live[["residual_vs_rule", "across_days", "within_day", "exchange_mix"]].abs().sum() / live[["residual_vs_rule", "across_days", "within_day", "exchange_mix"]].abs().sum().sum() * 100
    print("Share of total absolute movement (%):", share.round(1).to_dict())

    d = drivers(q, a)
    print("\n4. What moves the within-day effect (all months since Apr 2022)"); print(d.round(3).to_string(index=False))

    REPORTS.mkdir(exist_ok=True)
    score.to_csv(REPORTS / "settlement_candidates.csv", index=False, float_format="%.4f")
    a.drop(columns=["across_days_cov", "within_day_cov"]).to_csv(REPORTS / "settlement_attribution.csv", index=False, float_format="%.3f")
    d.to_csv(REPORTS / "settlement_drivers.csv", index=False, float_format="%.4f")
    (REPORTS / "mcx_rule_frozen.json").write_text(json.dumps(fz, indent=1))
    print("\nfigure: within-day share =", round(plot_attribution(a), 1), "%")
    return score, a, d


def plot_attribution(a: pd.DataFrame | None = None):
    """Signed stacked bars of the three weighting effects per month, with the total spread as dots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analysis.explore import AXIS, FIG, INK, INK2, _source
    if a is None:
        a = pd.read_csv(REPORTS / "settlement_attribution.csv", parse_dates=["month"])
    parts = [("within_day", "Within each day: busy hours are cheap hours", "#257de0"),
             ("across_days", "Across days: busy days vs quiet days", "#f47230"),
             ("exchange_mix", "Exchange mix and data residual (NSE uses 3 exchanges)", "#00b894")]
    live = a[a.official_mcx]
    share = live.within_day.abs().sum() / live[["within_day", "across_days", "exchange_mix", "residual_vs_rule"]].abs().sum().sum() * 100
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = a.month
    pos = np.zeros(len(a)); neg = np.zeros(len(a))
    for col, label, color in parts:
        val = a[col].to_numpy()
        base = np.where(val >= 0, pos, neg)
        ax.bar(x, val, bottom=base, width=24, color=color, label=label, edgecolor="white", linewidth=0.6)
        pos += np.where(val >= 0, val, 0); neg += np.where(val < 0, val, 0)
    ax.scatter(x, a.spread, s=14, color=INK, zorder=4, label="Total gap, MCX minus NSE")
    ax.axhline(0, color=AXIS, lw=1)
    launch = pd.Timestamp("2025-07-15")
    ax.axvline(launch, color=AXIS, ls="--", lw=1)
    ax.annotate("futures launch", (launch, ax.get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_title(f"Within-day volume weighting explains {share:.0f}% of the MCX-NSE settlement gap since launch",
                 loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_ylabel("Rs/MWh"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    _source(ax, "Source: IEX 15-minute prices and volumes; official MCX and NSE due date rates. Before launch, MCX = its settlement rule\n"
                "applied to IEX data. Parts add up exactly to the total; the frozen-rule residual (under Rs 1) is not drawn.")
    fig.savefig(FIG / "11_settlement_attribution.png", bbox_inches="tight")
    plt.close(fig)
    return share


if __name__ == "__main__":
    main()
