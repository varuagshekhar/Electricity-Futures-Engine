"""The README and paper must quote the numbers actually in reports/."""
import re

import pandas as pd
import pytest

from src.pipeline.paths import REPO, REPORTS

README = (REPO / "README.md").read_text(encoding="utf-8")
PAPER = re.sub(r"<[^>]+>", "", (REPO / "docs" / "paper.html").read_text(encoding="utf-8"))


def test_hedge_numbers():
    s = pd.read_csv(REPORTS / "hedge_backtest_summary.csv").query("sample == 'live'").set_index(["user", "strategy"])
    want = {("flat", "1:1 MCX"): 87, ("flat", "1:1 NSE"): 35, ("two_shift", "1:1 MCX"): 60, ("two_shift", "1:1 NSE"): 52,
            ("evening", "1:1 MCX"): 39, ("evening", "1:1 NSE"): 17, ("solar", "1:1 MCX"): 19, ("solar", "1:1 NSE"): 57,
            ("flat", "Best mix"): 66, ("two_shift", "Best mix"): 58, ("evening", "Best mix"): 17, ("solar", "Best mix"): 32,
            ("flat", "Cost-at-risk mix"): 64, ("two_shift", "Cost-at-risk mix"): 57, ("evening", "Cost-at-risk mix"): 17,
            ("solar", "Cost-at-risk mix"): 34}
    for k, v in want.items():
        assert s.loc[k, "removed_%"] == pytest.approx(v, abs=0.51) and f"{v}%" in PAPER, k
    for u, v in {"flat": 746, "two_shift": 677, "evening": 865, "solar": 627}.items():
        assert round(s.loc[(u, "No hedge"), "surprise_rs"]) == v and f"Rs {v}/MWh" in PAPER


def test_premium_numbers():
    s = pd.read_csv(REPORTS / "risk_premium_summary.csv").query("horizon == 'day before delivery'").set_index("exchange")
    for ex, vals in {"MCX": (1.0, -6.2, 8.7), "NSE": (5.3, -0.9, 11.4)}.items():
        got = s.loc[ex, ["mean_premium_%", "ci_low", "ci_high"]].tolist()
        assert got == pytest.approx(vals, abs=0.06)
        assert all(f"{v:+.1f}%" in README for v in vals)


def test_new_contract_numbers():
    t = pd.read_csv(REPORTS / "new_contracts.csv").query("check == 'live'").set_index("user")
    for u, (old, new) in {"evening": (39, 66), "solar": (57, 76)}.items():
        assert t.loc[u, "best_existing"] == pytest.approx(old, abs=0.51) and t.loc[u, "with_new"] == pytest.approx(new, abs=0.51)
        assert f"{old}% to {new}%" in PAPER


def test_september_gap():
    r = pd.read_csv(REPORTS / "relative_value.csv").set_index("month")["ratio_real"]
    assert round(100 * (1 / r["2026-09-01"] - 1)) == 46
