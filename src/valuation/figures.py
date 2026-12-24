"""Phase 4 charts, drawn from the saved result tables. Run: python -m src.valuation.figures"""
from __future__ import annotations

import pandas as pd

from src.analysis.explore import AXIS, GREY, INK, INK2, MCX_ORANGE, NSE_BLUE, _save, plt
from src.pipeline.paths import REPORTS


def fig_premium():
    t = pd.read_csv(REPORTS / "risk_premium_by_contract.csv", parse_dates=["month"])
    s = pd.read_csv(REPORTS / "risk_premium_summary.csv")
    hz = "day before delivery"
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, sharey=True)
    for ax, (ex, color) in zip(axes, (("MCX", MCX_ORANGE), ("NSE", NSE_BLUE))):
        g = t[(t.exchange == ex) & (t.horizon == hz)]
        r = s[(s.exchange == ex) & (s.horizon == hz)].iloc[0]
        x = range(len(g))
        ax.axhspan(r.ci_low, r.ci_high, color=GREY, alpha=0.22, lw=0)
        ax.bar(x, g["premium_%"], width=0.55, color=color, zorder=2)
        ax.axhline(0, color=AXIS, lw=1, zorder=3)
        ax.set_title(f"{ex}: average {r['mean_premium_%']:+.1f}% (95% range {r.ci_low:+.1f}% to {r.ci_high:+.1f}%)", fontsize=10)
        ax.set_ylabel("% above settlement"); ax.grid(axis="x", visible=False)
        ax.set_xticks(list(x), [f"{m:%b}\n{m:%Y}" if m.month in (1, 8) else f"{m:%b}" for m in g.month])
    fig.suptitle("Just before delivery, futures show no premium we can tell apart from zero",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, -0.02, "Bars: last traded price before the delivery month vs final settlement. Grey band: 95% bootstrap range of the average. "
             "Source: MCX, NSE; 16 contracts.", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, "07_risk_premium")


def fig_ratio():
    r = pd.read_csv(REPORTS / "relative_value.csv", parse_dates=["month"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    series = (("ratio_real", "Actual settlements", INK, "-", 2.6), ("ratio_market", "Futures market, before delivery", NSE_BLUE, "-", 2),
              ("ratio_model", "Our model, before delivery", GREY, "--", 2))
    for col, label, color, ls, lw in series:
        ax.plot(r.month, r[col] * 100, color=color, ls=ls, lw=lw, label=label, marker="o", ms=4)
    ax.axhline(100, color=AXIS, lw=1)
    lo = r.loc[r.ratio_real.idxmin()]
    ax.annotate(f"{lo.ratio_real * 100:.0f}%", (lo.month, lo.ratio_real * 100), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=9, color=INK)
    ax.set_ylabel("NSE price as % of MCX price"); ax.set_ylim(60, 110)
    ax.set_title("From April 2026 NSE settled far below MCX; market and model both caught up late")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.annotate("Source: official NSE and MCX due date rates; last traded futures before each delivery month; model fitted on earlier months only.",
                xy=(0, -0.13), xycoords="axes fraction", fontsize=8, color=INK2, va="top")
    _save(fig, "08_nse_mcx_ratio")


if __name__ == "__main__":
    fig_premium(); fig_ratio()
