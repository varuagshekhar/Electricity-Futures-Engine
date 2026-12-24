"""Phase 5 tests: optimiser, profiles, and the plan's sanity check on the saved backtest."""
import numpy as np
import pandas as pd
import pytest

from src.hedging.optimiser import cvar, min_cvar, min_variance
from src.hedging.profiles import USERS, solar_shape, user_price, weights
from src.pipeline.paths import CLEAN, REPORTS


@pytest.fixture(scope="module")
def solar():
    return solar_shape(pd.read_parquet(CLEAN / "solar_hourly_ist.parquet"))


def test_profiles_sum_to_one_and_solar_is_daytime(solar):
    for u in USERS:
        for m in pd.date_range("2026-01-01", periods=12, freq="MS"):
            w = weights(u, m, solar)
            assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert weights("solar", "2026-06-01", solar)[10:16].sum() > 0.6


def test_flat_user_pays_the_simple_average(solar):
    p = np.random.default_rng(0).uniform(1000, 9000, (4, 30, 24))
    assert np.allclose(user_price(p, weights("flat", "2026-06-01", solar)), p.mean((1, 2)))


def test_min_variance_recovers_known_mix():
    rng = np.random.default_rng(1); S = rng.normal(4000, 500, (4000, 2))
    x = 1.4 * S[:, 0] - 0.3 * S[:, 1] + rng.normal(0, 5, 4000)
    assert np.allclose(min_variance(x, S), [1.4, -0.3], atol=0.01)


def test_cvar_by_hand():
    assert cvar(np.arange(1, 101.0), 0.95) == pytest.approx(np.mean([96, 97, 98, 99, 100]))


@pytest.mark.parametrize("seller", [False, True])
def test_cost_at_risk_hedge_is_no_worse_than_alternatives(seller):
    rng = np.random.default_rng(2); S = rng.normal(4000, 500, (800, 2))
    x = 0.8 * S[:, 0] + rng.gumbel(0, 200, 800)
    risk = lambda h: cvar((-1 if seller else 1) * ((x - x.mean()) - (S - S.mean(0)) @ h))
    best = risk(min_cvar(x, S, seller))
    for h in (np.zeros(2), np.array([1.0, 0.0]), min_variance(x, S)):
        assert best <= risk(h) + 1e-6


def test_backtest_sanity_flat_user_hedged_almost_fully_by_mcx():
    s = pd.read_csv(REPORTS / "hedge_backtest_summary.csv").set_index(["sample", "user", "strategy"])["removed_%"]
    for sample in ("live", "replay"):
        assert s[sample, "flat", "1:1 MCX"] > 80
        assert s[sample, "flat", "1:1 MCX"] > s[sample, "solar", "1:1 MCX"]


def test_capped_mix_respects_limits_and_matches_unconstrained_inside():
    from src.hedging.optimiser import min_variance, min_variance_capped
    rng = np.random.default_rng(1)
    S = rng.normal(5000, 800, (4000, 2)); S[:, 1] = 0.6 * S[:, 0] + 0.4 * S[:, 1]
    for x in (0.3 * S[:, 0] + 0.2 * S[:, 1] + rng.normal(0, 50, 4000),      # optimum inside the box
              2.5 * S[:, 0] - 1.5 * S[:, 1]):                              # optimum far outside
        h, u = min_variance_capped(x, S), min_variance(x, S)
        assert (h >= -1e-9).all() and (h <= 1 + 1e-9).all() and h.sum() <= 1 + 1e-6
        if (u >= 0).all() and u.sum() <= 1:
            assert np.allclose(h, u, atol=1e-4)
