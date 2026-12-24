"""Phase 5 and 6 charts, drawn from the saved results. Run: python -m src.hedging.figures"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.explore import GREY, INK, INK2, MCX_ORANGE, NSE_BLUE, _save, plt
from src.hedging.profiles import USERS
from src.pipeline.paths import REPORTS


def fig_removed():
    s = pd.read_csv(REPORTS / "hedge_backtest_summary.csv")
    s = s[s["sample"] == "live"].set_index(["user", "strategy"])
    users = list(USERS); x = np.arange(len(users))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for off, strat, color, label in ((-0.19, "1:1 MCX", MCX_ORANGE, "MCX futures"), (0.19, "1:1 NSE", NSE_BLUE, "NSE futures")):
        v = [s.loc[(u, strat), "removed_%"] for u in users]
        ax.bar(x + off, v, width=0.36, color=color, label=label, zorder=2)
        for i, val in zip(x, v):
            ax.annotate(f"{val:.0f}%", (i + off, val), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [f"{USERS[u]}\nRs {s.loc[(u, 'No hedge'), 'surprise_rs']:,.0f}/MWh at risk" for u in users])
    ax.set_ylabel("Share of price surprise removed (%)"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("The right exchange depends on when you use power")
    ax.annotate("One MWh of futures per MWh of energy, set the day before delivery. 16 contracts, Aug 2025 - Nov 2026. Ranges are wide; see report.",
                xy=(0, -0.2), xycoords="axes fraction", fontsize=8, color=INK2, va="top")
    _save(fig, "09_hedge_effectiveness")


def fig_new_contracts():
    t = pd.read_csv(REPORTS / "new_contracts.csv")
    t = t[t.check == "live"].set_index("user")
    users = ["evening", "solar", "two_shift"]; x = np.arange(len(users))
    added = {"evening": "evening-peak contract", "solar": "solar-hours contract", "two_shift": "solar-hours contract"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for off, col, color, label in ((-0.19, "best_existing", GREY, "Best contract available today"),
                                   (0.19, "with_new", NSE_BLUE, "All-hours contract plus the new one")):
        ax.bar(x + off, t.loc[users, col], width=0.36, color=color, label=label, zorder=2)
        for i, v in zip(x, t.loc[users, col]):
            ax.annotate(f"{v:.0f}%", (i + off, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [f"{USERS[u]}\n+ {added[u]}" for u in users])
    ax.set_ylabel("Share of price surprise removed (%)"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Solar-hours and evening contracts would clearly help the users they fit")
    ax.annotate("New contracts are hypothetical and assumed fairly priced: solar 09:00-17:00, evening 18:00-24:00. "
                "16 contract months, Aug 2025 - Nov 2026.", xy=(0, -0.18), xycoords="axes fraction", fontsize=8, color=INK2, va="top")
    _save(fig, "10_new_contracts")


if __name__ == "__main__":
    fig_removed(); fig_new_contracts()
