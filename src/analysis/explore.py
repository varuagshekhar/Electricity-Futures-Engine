"""
Phase 2, step 1: exploratory charts of IEX day-ahead prices.

Each function draws one figure, saves it to reports/figures/, and returns the
numbers behind it so the notebook can quote them.
Run all:   python -m src.analysis.explore
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pipeline.paths import CLEAN, REPORTS
from src.valuation.settlement import settlements_by_month

FIG = REPORTS / "figures"

# ---- one visual system for every chart (grey + one accent; NSE blue, MCX orange)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREY = "#9a9a9a"
NSE_BLUE, MCX_ORANGE = "#257de0", "#f47230"
BLUE_RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]   # light -> dark, one hue
CAP_LEVELS = (10000.0, 12000.0, 20000.0)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def _load():
    q = pd.read_parquet(CLEAN / "iex_dam_15min.parquet")
    q["year"] = q.date.dt.year
    q["month"] = q.date.dt.to_period("M").dt.to_timestamp()
    return q


def _source(ax, text, y=-0.16):
    ax.annotate(text, xy=(0, y), xycoords="axes fraction", fontsize=8, color=INK2, va="top")


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# 1 ------------------------------------------------------------------ daily shape by year
def fig1_daily_shape(q):
    full = q[q.year.isin(q.groupby("year").month.nunique().loc[lambda s: s >= 9].index)]
    shape = full.groupby(["year", "hour"]).mcp_rs_mwh.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    years = list(shape.columns)
    for i, y in enumerate(years):
        c = BLUE_RAMP[max(0, len(BLUE_RAMP) - len(years) + i)]
        ax.plot(shape.index, shape[y], color=c, lw=2.6 if y == years[-1] else 1.8)
    # end labels, nudged apart so none overlap (min 300 Rs apart)
    ends = sorted(((shape[y].iloc[-1], y) for y in years))
    placed = []
    for val, y in ends:
        pos = max(val, placed[-1] + 300) if placed else val
        placed.append(pos)
        ax.annotate(str(y), (23.25, pos), color=INK2, fontsize=9, va="center")
    mid = shape.loc[11:14].mean()
    ax.set_title(f"The midday price trough deepened: 11:00-15:00 averaged "
                 f"Rs {mid.iloc[0]:,.0f} in {years[0]} vs Rs {mid.iloc[-1]:,.0f} in {years[-1]}")
    ax.set_xlabel("Hour of day (IST, block start)"); ax.set_ylabel("Average price (Rs/MWh)")
    ax.set_xlim(0, 24.5); ax.set_ylim(0); ax.set_xticks(range(0, 24, 3))
    _source(ax, "Source: IEX day-ahead market, 15-minute clearing prices, averaged by hour. Years with 9+ months of data (2022 = Apr-Dec).")
    _save(fig, "01_daily_shape_by_year")
    return shape.round(0)


# 2 ------------------------------------------------------------------ price and volume by hour
def fig2_price_volume_by_hour(q, year=2026):
    y = q[q.year == year].groupby("hour").agg(price=("mcp_rs_mwh", "mean"), vol=("mcv_mw", "mean"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"hspace": 0.25})
    a1.bar(y.index, y.price, color=GREY, width=0.8)
    a1.bar(y.price.idxmax(), y.price.max(), color=NSE_BLUE, width=0.8)
    a1.set_ylabel("Avg price (Rs/MWh)")
    a1.set_title(f"{year}: the cheapest hour ({y.price.idxmin()}:00, Rs {y.price.min():,.0f}) sits beside "
                 f"the busiest ({y.vol.idxmax()}:00, {y.vol.max():,.0f} MW)")
    a2.bar(y.index, y.vol, color=GREY, width=0.8)
    a2.bar(y.vol.idxmax(), y.vol.max(), color=NSE_BLUE, width=0.8)
    a2.set_ylabel("Avg cleared volume (MW)"); a2.set_xlabel("Hour of day (IST)")
    a2.set_xticks(range(0, 24, 3))
    _source(a2, f"Source: IEX day-ahead market, Jan-Dec {year}. Two panels share the hour axis; each has its own scale.", y=-0.3)
    _save(fig, "02_price_and_volume_by_hour")
    return y.round(0)


# 3 ------------------------------------------------------------------ price-volume correlation
def fig3_price_volume_correlation(q):
    """Correlation by YEAR (monthly values swing with the seasons, so compare whole years)."""
    yearly = q.groupby("year").apply(lambda g: g.mcp_rs_mwh.corr(g.mcv_mw), include_groups=False)
    monthly = q.groupby("month").apply(lambda g: g.mcp_rs_mwh.corr(g.mcv_mw), include_groups=False)
    strong = (monthly < -0.5).groupby(monthly.index.year).sum()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(0, color=AXIS, lw=1)
    colors = [NSE_BLUE if y == yearly.index.max() else GREY for y in yearly.index]
    ax.bar(yearly.index.astype(str), yearly.values, color=colors, width=0.6)
    for x, (y, v) in enumerate(yearly.items()):
        ax.annotate(f"{v:+.2f}", (x, v), textcoords="offset points", xytext=(0, 5 if v > 0 else -13),
                    ha="center", fontsize=9, color=INK)
        ax.annotate(f"{int(strong.get(y, 0))} months < -0.5", (x, -0.95), ha="center", fontsize=8, color=INK2)
    ax.set_ylim(-1, 0.5)
    ax.set_title(f"Price-volume correlation fell from {yearly.iloc[0]:+.2f} in {yearly.index[0]} to "
                 f"{yearly.iloc[-1]:+.2f} in {yearly.index[-1]}: cheap hours now carry the volume")
    ax.set_ylabel("Correlation of 15-min price and volume")
    _source(ax, "Source: IEX day-ahead market. Pearson correlation across all 15-minute blocks in each year (2022 = Apr-Dec).")
    _save(fig, "03_price_volume_correlation")
    return pd.DataFrame({"yearly_corr": yearly.round(3), "months_below_minus_0_5": strong})


# 4 ------------------------------------------------------------------ price ceiling
def fig4_price_cap(q):
    mmax = q.groupby("month").mcp_rs_mwh.transform("max")
    cap = np.where(np.isin(mmax, CAP_LEVELS), mmax, np.nan)
    q = q.assign(at_cap=q.mcp_rs_mwh >= cap - 0.5)
    share = q.groupby("month").at_cap.mean() * 100
    caps = q.groupby("month").mcp_rs_mwh.max()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(share.index, share.values, width=25, color=GREY)
    top = share.idxmax()
    ax.bar(top, share[top], width=25, color=NSE_BLUE)
    ax.annotate(f"{share[top]:.0f}%", (top, share[top]), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=9, color=INK)
    for k, (d, lvl) in enumerate(caps[caps != caps.shift()].items()):
        ax.axvline(d, color=AXIS, lw=1, ls="--")
        ax.annotate(f"cap Rs {lvl:,.0f}", (d, ax.get_ylim()[1] * (0.95 - 0.07 * k)), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_title(f"The price ceiling binds often: {share[top]:.0f}% of blocks sat at the cap in {top:%b %Y}")
    ax.set_ylabel("Share of 15-min blocks at the ceiling (%)")
    _source(ax, "Source: IEX day-ahead market. Ceiling = the monthly maximum clearing price when it equals a known cap (Rs 20,000 / 12,000 / 10,000).")
    _save(fig, "04_price_cap_binding")
    return share.round(1)


# 5 ------------------------------------------------------------------ two settlement averages
def fig5_settlement_gap(q):
    m = pd.read_parquet(CLEAN / "iex_monthly.parquet")
    ddr = pd.read_parquet(CLEAN / "nse_ddr_monthly.parquet")
    mcx = pd.read_parquet(CLEAN / "mcx_ddr_monthly.parquet")[["month", "mcx_ddr"]]
    own = settlements_by_month(q, "mcp_rs_mwh", "mcv_mw")
    last_full = q.month.max()
    m = m[m.month < last_full].merge(ddr, on="month", how="left").merge(mcx, on="month", how="left").merge(own[["month", "mcx", "nse"]], on="month")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(m.month, m.mcx, color=MCX_ORANGE, label="MCX formula: simple within the day, days weighted by volume")
    ax.plot(m.month, m.nse, color=NSE_BLUE, label="NSE formula: volume-weighted within the day, days equal")
    ax.scatter(m.month, m.nse_ddr, s=26, facecolor="white", edgecolor=NSE_BLUE, zorder=3, label="NSE official settlement (DDR)")
    ax.scatter(m.month, m.mcx_ddr, s=26, facecolor="white", edgecolor=MCX_ORANGE, zorder=3, label="MCX official settlement (DDR)")
    gap = (m.mcx / m.nse - 1) * 100
    g = gap.idxmax()
    ax.annotate(f"+{gap[g]:.0f}%", (m.month[g], m.mcx[g]), textcoords="offset points",
                xytext=(6, 4), fontsize=9, color=INK)
    ax.set_title(f"The two contracts settle on different prices: MCX's ran up to "
                 f"{gap.max():.0f}% above NSE's ({m.month[g]:%b %Y})")
    ax.set_ylabel("Monthly average price (Rs/MWh)"); ax.set_ylim(0)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    _source(ax, "Source: IEX day-ahead prices (lines); official NSE and MCX due date rates (dots). Complete months only.")
    _save(fig, "05_settlement_gap")
    return m.assign(gap_pct=gap.round(1))[["month", "mcx", "nse", "mcx_ddr", "nse_ddr", "gap_pct"]]


def covariance_identity_check(q):
    """VWAP - simple mean == Cov(price, volume) / mean(volume), exactly, within each month."""
    def f(g):
        p, v = g.mcp_rs_mwh, g.mcv_mw
        return pd.Series({"vwap_minus_mean": (p * v).sum() / v.sum() - p.mean(),
                          "cov_over_mean_vol": ((p - p.mean()) * (v - v.mean())).mean() / v.mean()})
    t = q.groupby("month").apply(f, include_groups=False)
    t["difference"] = t.vwap_minus_mean - t.cov_over_mean_vol
    return t.round(6)


def main():
    q = _load()
    fig1_daily_shape(q); fig2_price_volume_by_hour(q); fig3_price_volume_correlation(q)
    fig4_price_cap(q); fig5_settlement_gap(q)
    t = covariance_identity_check(q)
    print(f"Saved 5 figures to {FIG}")
    print("Covariance identity max abs difference:", float(t.difference.abs().max()))


if __name__ == "__main__":
    main()
