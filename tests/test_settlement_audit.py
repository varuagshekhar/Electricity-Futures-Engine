"""Settlement audit: identities, the frozen MCX rule, and the attribution."""
import numpy as np
import pandas as pd
import pytest

from src.pipeline.paths import CLEAN
from src.valuation.settlement import mcx_settlement, nse_settlement
from src.valuation.settlement_audit import attribution, candidate_table, monthly_arrays


def test_weighting_effects_equal_covariances_on_random_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(1000, 9000, (30, 96)); v = rng.uniform(1000, 12000, (30, 96))
    dmean, dvol = p.mean(1), v.sum(1)
    across = np.mean((dmean - dmean.mean()) * (dvol - dvol.mean())) / dvol.mean()
    within = -np.mean([np.mean((p[d] - p[d].mean()) * (v[d] - v[d].mean())) / v[d].mean() for d in range(30)])
    assert mcx_settlement(p, v) - p.mean() == pytest.approx(across, abs=1e-9)
    assert p.mean() - nse_settlement(p, v) == pytest.approx(within, abs=1e-9)


@pytest.fixture(scope="module")
def data():
    return (pd.read_parquet(CLEAN / "iex_dam_15min.parquet"), pd.read_parquet(CLEAN / "mcx_ddr_monthly.parquet"),
            pd.read_parquet(CLEAN / "nse_ddr_monthly.parquet"))


def test_only_complete_months_are_used(data):
    q, _, _ = data
    for month, nd, p, v in monthly_arrays(q):
        assert nd == month.days_in_month and p.shape == (nd, 96)


def test_frozen_mcx_rule_is_the_only_formula_within_0_1pct(data):
    _, score = candidate_table(*data)
    m = score[score.official == "MCX"].set_index("formula")
    best = m["mean_abs_err_%"].idxmin()
    assert best.startswith("D ") and m.loc[best, "within_0.1%"] == m.loc[best, "months"]
    assert (m.drop(best)["mean_abs_err_%"] > 1.0).all()


def test_attribution_adds_up_exactly(data):
    a = attribution(*data)
    parts = a[["residual_vs_rule", "across_days", "within_day", "exchange_mix"]].sum(axis=1)
    assert np.allclose(parts, a.spread, atol=1e-6)
    assert a[a.official_mcx].residual_vs_rule.abs().max() < 1.0      # frozen rule within Rs 1 of official MCX
