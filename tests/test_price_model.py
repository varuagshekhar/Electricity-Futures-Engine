"""Phase 2 tests for the price models. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.model.cap_regime import CapRegimePriceModel
from src.model.price_model import CAP, HourlyPriceModel, _ar1, prepare_hourly
from src.pipeline.paths import CLEAN


def test_ar1_recovers_known_coefficient():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal()
    phi, _ = _ar1(x)
    assert abs(phi - 0.7) < 0.02


@pytest.fixture(scope="module")
def models():
    df = prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))
    single = HourlyPriceModel().fit(df, "2026-06-30")
    regime = CapRegimePriceModel().fit(df, "2026-06-30")
    regime.rho = 0.85
    return df, single, regime


@pytest.mark.parametrize("which", ["single", "regime"])
def test_simulation_respects_cap_and_hits_target_mean(models, which):
    _, single, regime = models
    m = single if which == "single" else regime
    sim = m.simulate_month("2026-09-01", 6000.0, n_paths=300, seed=1)
    assert sim.shape == (300, 30, 24)
    assert sim.max() <= CAP + 1e-9 and sim.min() > 0
    assert abs(sim.mean() / 6000.0 - 1) < 0.01


def test_simulation_is_reproducible(models):
    _, _, regime = models
    a = regime.simulate_month("2026-08-01", 4500.0, n_paths=50, seed=3)
    b = regime.simulate_month("2026-08-01", 4500.0, n_paths=50, seed=3)
    assert np.array_equal(a, b)


def test_higher_price_months_cap_more_often(models):
    _, _, regime = models
    assert regime.capped_share_for(7000) > regime.capped_share_for(4000)


def test_no_future_data_used_in_fit(models):
    _, single, _ = models
    assert pd.Timestamp(single.diagnostics["train_to"]) <= pd.Timestamp("2026-06-30")
