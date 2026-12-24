"""
Phase 1 gate: checks on the clean tables, written to reports/data_quality.md.
Run after build_dataset:   python -m src.pipeline.quality_checks
Exit code 1 if any HARD check fails.
"""
from __future__ import annotations

import sys

import pandas as pd

from src.valuation.settlement import settlements_by_month

from .paths import CLEAN, REPORTS


def main() -> int:
    q = pd.read_parquet(CLEAN / "iex_dam_15min.parquet")
    monthly = pd.read_parquet(CLEAN / "iex_monthly.parquet")
    ddr = pd.read_parquet(CLEAN / "nse_ddr_monthly.parquet")
    nse = pd.read_parquet(CLEAN / "nse_futures_daily.parquet")
    mcx = pd.read_parquet(CLEAN / "mcx_futures_daily.parquet")
    mcx_ddr = pd.read_parquet(CLEAN / "mcx_ddr_monthly.parquet")
    solar = pd.read_parquet(CLEAN / "solar_hourly_ist.parquet")

    hard, lines = [], []
    def check(name, ok, detail, is_hard=True):
        lines.append(f"| {'PASS' if ok else ('FAIL' if is_hard else 'WARN')} | {name} | {detail} |")
        if is_hard and not ok:
            hard.append(name)

    # ---- IEX completeness
    days = pd.date_range(q.date.min(), q.date.max(), freq="D")
    per_day = q.groupby("date").size()
    check("IEX: every calendar day present", len(per_day) == len(days),
          f"{len(per_day)} of {len(days)} days, {q.date.min().date()} to {q.date.max().date()}")
    check("IEX: 96 blocks every day", (per_day == 96).all(), f"days with other counts: {(per_day != 96).sum()}")
    check("IEX: no duplicate timestamps", not q.ts.duplicated().any(), f"{q.ts.duplicated().sum()} duplicates")
    check("IEX: no missing prices", q.mcp_rs_mwh.notna().all(), f"{q.mcp_rs_mwh.isna().sum()} missing")
    check("IEX: prices within 0-20,000", q.mcp_rs_mwh.between(0, 20000).all(),
          f"min {q.mcp_rs_mwh.min():,.0f}, max {q.mcp_rs_mwh.max():,.0f}")

    # ---- price cap regimes
    capq = q.groupby(q.date.dt.to_period("Q")).mcp_rs_mwh.max()
    regimes = capq.groupby((capq != capq.shift()).cumsum()).agg(lambda s: f"{s.index[0]}-{s.index[-1]}: {s.iloc[0]:,.0f}")
    check("IEX: price ceiling regimes identified", True, "; ".join(regimes), is_hard=False)

    # ---- futures coverage
    for name, df in (("NSE", nse), ("MCX", mcx)):
        settled = df[df.expiry <= df.trade_date.max()]
        n_months = settled.contract_month.nunique()
        has_expiry_row = settled[settled.trade_date == settled.expiry].contract_month.nunique()
        check(f"{name}: settled contracts have expiry-day rows", has_expiry_row == n_months,
              f"{has_expiry_row} of {n_months} contracts, data {df.trade_date.min().date()} to {df.trade_date.max().date()}")

    # ---- reconciliation: NSE DDR vs IEX volume-weighted proxy
    x = monthly.merge(ddr, on="month", how="inner")
    x = x[x.month < q.date.max().to_period("M").to_timestamp()]  # complete months only
    gap = (x.mean_of_daily_vwap / x.nse_ddr - 1) * 100
    check("NSE DDR vs IEX daily-VWAP average (IEX is ~90% of volume)", gap.abs().mean() < 1.5,
          f"mean abs gap {gap.abs().mean():.2f}%, max {gap.abs().max():.2f}%", is_hard=False)

    # ---- reconciliation: official MCX DDR vs its formula (simple within day, volume-weighted across days)
    y = settlements_by_month(q, "mcp_rs_mwh", "mcv_mw").merge(mcx_ddr, on="month")
    gap2 = (y.mcx / y.mcx_ddr - 1).abs() * 100
    check("MCX DDR reproduced from IEX prices", gap2.max() < 0.1,
          f"{len(y)} months, mean abs gap {gap2.mean():.3f}%, max {gap2.max():.3f}% "
          f"(plain simple average: max {((y.simple / y.mcx_ddr - 1).abs() * 100).max():.1f}%)")

    # ---- solar
    check("Solar: hourly series covers futures period", solar.ts.min() <= pd.Timestamp("2025-07-01")
          and solar.ts.max() >= pd.Timestamp("2026-11-30"), f"{solar.ts.min()} to {solar.ts.max()}", is_hard=False)

    # ---- headline facts for the write-up
    y26 = q[q.date >= "2026-01-01"]
    prof = y26.groupby("hour").agg(price=("mcp_rs_mwh", "mean"), vol=("mcv_mw", "mean"))
    facts = [
        f"- 2026 average price by hour: lowest {prof.price.min():,.0f} Rs/MWh at {prof.price.idxmin()}:00, "
        f"highest {prof.price.max():,.0f} at {prof.price.idxmax()}:00.",
        f"- 2026 average cleared volume: {prof.vol.max():,.0f} MW at {prof.vol.idxmax()}:00 vs {prof.vol.min():,.0f} MW at {prof.vol.idxmin()}:00.",
        f"- Share of 2026 blocks at the Rs 10,000 ceiling: {(y26.mcp_rs_mwh >= 9999.5).mean() * 100:.1f}%.",
        "- Time-average vs volume-weighted monthly price (last 6 complete months):",
    ]
    t = monthly[monthly.month < q.date.max().to_period("M").to_timestamp()].tail(6)
    for _, r in t.iterrows():
        facts.append(f"  - {r.month:%b %Y}: simple {r.mean_of_daily_mean:,.0f} vs volume-weighted {r.mean_of_daily_vwap:,.0f} "
                     f"({(r.mean_of_daily_mean / r.mean_of_daily_vwap - 1) * 100:+.0f}%)")

    REPORTS.mkdir(exist_ok=True)
    md = ["# Data quality report", "", f"Generated from data/clean on {pd.Timestamp.now():%Y-%m-%d %H:%M}.", "",
          "| Result | Check | Detail |", "| --- | --- | --- |", *lines, "", "## Headline facts", "", *facts, ""]
    (REPORTS / "data_quality.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("\nHARD CHECKS:", "ALL PASSED" if not hard else "FAILED -> " + ", ".join(hard))
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
