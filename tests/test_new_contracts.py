"""Phase 6 tests: hour matching and the hypothetical-contract comparison."""
import numpy as np
import pandas as pd
import pytest

from src.hedging.new_contracts import evaluate, match_hours, window
from src.pipeline.paths import REPORTS


def test_window_and_hour_matching():
    assert window(18, 24).sum() == pytest.approx(1) and window(18, 24)[:18].sum() == 0
    base = np.array([window(0, 24), window(18, 24)])
    assert np.allclose(match_hours(window(18, 24), base), [0, 1], atol=1e-9)
    assert np.allclose(match_hours(0.3 * base[0] + 0.7 * base[1], base), [0.3, 0.7])


def _months():
    rng = np.random.default_rng(0)
    return pd.DataFrame([{"month": m, "actual": rng.uniform(1000, 9000, 24), "model": np.full(24, 5000.0),
                          "gain_mcx": 10.0, "gain_nse": 20.0, "gain_nse_fair": 20.0}
                         for m in pd.date_range("2026-01-01", periods=6, freq="MS")])


def test_contract_covering_the_users_hours_leaves_no_surprise():
    s = evaluate(_months(), lambda m: window(18, 24))
    assert np.allclose(s["All-hours + evening"], 0, atol=1e-8) and (s["No hedge"].abs() > 1).all()


def test_existing_contracts_use_their_real_gains():
    s = evaluate(_months(), lambda m: window(9, 17))
    assert np.allclose(s["No hedge"] - s["MCX"], 10) and np.allclose(s["No hedge"] - s["NSE"], 20)


def test_agrees_with_phase5_backtest():
    a = pd.read_csv(REPORTS / "new_contracts.csv").query("check == 'live'").set_index("user")
    b = pd.read_csv(REPORTS / "hedge_backtest_summary.csv").query("sample == 'live'").set_index(["user", "strategy"])["removed_%"]
    for u in a.index:
        assert a.loc[u, "MCX"] == pytest.approx(b[u, "1:1 MCX"], abs=0.1)
        assert a.loc[u, "NSE"] == pytest.approx(b[u, "1:1 NSE"], abs=0.1)
