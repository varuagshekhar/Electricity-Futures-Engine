"""
Out-of-sample test of the hourly price model.
Fit on data up to TRAIN_END, then for each later month simulate with that month's
realised average level and compare the simulated WITHIN-MONTH behaviour with reality.

Run:  python -m src.model.validate_price_model
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.model.cap_regime import CapRegimePriceModel
from src.model.price_model import HourlyPriceModel, naive_shape_benchmark, prepare_hourly
from src.pipeline.paths import CLEAN, REPORTS

TRAIN_END = "2026-06-30"
N_PATHS = 2000


def main(model_cls=CapRegimePriceModel, tag="cap_regime") -> pd.DataFrame:
    df = prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))
    model = model_cls().fit(df, TRAIN_END)
    if hasattr(model, "calibrate_rho"):
        model.calibrate_rho(df)
    print(f"MODEL: {tag}")
    print("Fitted parameters:", json.dumps(model.diagnostics, indent=1))

    test_months = sorted(m for m in df.month.unique() if m > pd.Timestamp(TRAIN_END)
                         and df[df.month == m].date.nunique() >= 28)
    rows = []
    for month in test_months:
        act = df[df.month == month].sort_values("ts")
        P = act.price.values.reshape(-1, 24)                       # actual (days, 24)
        target = P.mean()
        sim = model.simulate_month(month, target, N_PATHS, seed=42)
        nd = min(len(P), sim.shape[1]); P, sim = P[:nd], sim[:, :nd]

        prof_act = P.mean(axis=0); prof_sim = sim.mean(axis=(0, 1))
        prof_naive = naive_shape_benchmark(df, month, target)
        day_act = P.mean(axis=1); day_sim = sim.mean(axis=2)
        lo, hi = np.percentile(day_sim, [5, 95])
        cap_act = (P >= 9999.5).mean() * 100; cap_sim = (sim >= 9999.5).mean() * 100
        spread_act = (P.max(1) - P.min(1)).mean(); spread_sim = (sim.max(2) - sim.min(2)).mean()
        rows.append({
            "month": f"{month:%Y-%m}",
            "profile_rmse_model": np.sqrt(((prof_sim - prof_act) ** 2).mean()),
            "profile_rmse_naive": np.sqrt(((prof_naive - prof_act) ** 2).mean()),
            "daily_avg_in_90pct_band_%": ((day_act >= lo) & (day_act <= hi)).mean() * 100,
            "daily_avg_sd_actual": day_act.std(), "daily_avg_sd_model": day_sim.std(axis=1).mean(),
            "hours_at_cap_actual_%": cap_act, "hours_at_cap_model_%": cap_sim,
            "intraday_range_actual": spread_act, "intraday_range_model": spread_sim,
        })
    res = pd.DataFrame(rows).round(1)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))

    beats = (res.profile_rmse_model < res.profile_rmse_naive).mean() * 100
    cov = res["daily_avg_in_90pct_band_%"].mean()
    cap_gap = (res["hours_at_cap_model_%"] - res["hours_at_cap_actual_%"]).abs().mean()
    summary = {
        "model_beats_naive_on_profile_%_of_months": round(beats, 0),
        "avg_coverage_of_daily_averages_%": round(cov, 1),
        "avg_abs_gap_hours_at_cap_pp": round(cap_gap, 1),
        "gate_coverage_80_to_97": bool(80 <= cov <= 97),
        "gate_cap_within_5pp": bool(cap_gap <= 5),
    }
    print("\nSUMMARY", json.dumps(summary, indent=1))
    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / f"price_model_validation_{tag}.csv", index=False)
    (REPORTS / f"price_model_params_{tag}.json").write_text(json.dumps({**model.diagnostics, **summary}, indent=1, default=str))
    return res


def plot_validation(tag="cap_regime"):
    """Hourly profile: actual vs model 5-95% band, one panel per test month."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analysis.explore import AXIS, FIG, GREY, INK, INK2, NSE_BLUE
    df = prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))
    model = CapRegimePriceModel().fit(df, TRAIN_END); model.calibrate_rho(df)
    months = sorted(m for m in df.month.unique() if m > pd.Timestamp(TRAIN_END) and df[df.month == m].date.nunique() >= 28)
    fig, axes = plt.subplots(1, len(months), figsize=(13, 3.6), sharey=True)
    inside = 0
    for ax, month in zip(axes, months):
        act = df[df.month == month].sort_values("ts").price.values.reshape(-1, 24)
        sim = model.simulate_month(month, act.mean(), N_PATHS, seed=42)
        prof = sim.mean(axis=1)                                  # (paths, 24): each path's hourly profile
        lo, mid, hi = np.percentile(prof, [5, 50, 95], axis=0)
        ax.fill_between(range(24), lo, hi, color=GREY, alpha=0.35, lw=0)
        ax.plot(range(24), mid, color=GREY, lw=1.5)
        ax.plot(range(24), act.mean(0), color=NSE_BLUE, lw=2)
        inside += ((act.mean(0) >= lo) & (act.mean(0) <= hi)).sum()
        ax.set_title(f"{month:%b %Y}", fontsize=10); ax.set_xticks([0, 6, 12, 18])
        ax.axhline(10000, color=AXIS, lw=1, ls="--")
    axes[0].set_ylabel("Rs/MWh")
    total = 24 * len(months)
    fig.suptitle(f"Out-of-sample: actual hourly profile (blue) vs model 5-95% band (grey); "
                 f"{inside} of {total} hour-months inside the band", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.text(0.01, -0.04, f"Model fitted on IEX data to {TRAIN_END}; each month simulated 2,000 times at its realised average level. Dashed line = Rs 10,000 cap.",
             fontsize=8, color=INK2)
    fig.savefig(FIG / "06_price_model_validation.png", bbox_inches="tight")
    plt.close(fig)
    return inside, total


if __name__ == "__main__":
    main(HourlyPriceModel, "single_regime")
    print("\n" + "=" * 100 + "\n")
    main(CapRegimePriceModel, "cap_regime")
    print("validation figure:", plot_validation())
