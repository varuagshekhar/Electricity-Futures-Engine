"""Phase 3: the C++ engine must reproduce the Python reference exactly. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src import engine
from src.engine import reference as ref
from src.model.cap_regime import CapRegimePriceModel
from src.model.price_model import HourlyPriceModel, prepare_hourly
from src.pipeline.paths import CLEAN

cpp = pytest.importorskip("src.engine._powersim", reason="C++ engine not built")
TOL = 1e-9


def test_ar1_matches_reference():
    rng = np.random.default_rng(0)
    innov = rng.standard_normal((500, 744))
    assert np.allclose(cpp.ar1_paths(innov, 0.83, 1.7), ref.ar1_paths(innov, 0.83, 1.7), atol=TOL, rtol=0)


def test_ar1_matches_closed_form_mean_reversion():
    """With no shocks after t=0, x_t = x_0 * phi^t exactly."""
    innov = np.zeros((1, 50)); innov[0, 0] = 2.0
    out = cpp.ar1_paths(innov, 0.6, 1.0)[0]
    assert np.allclose(out, 2.0 * 0.6 ** np.arange(50), atol=1e-12)


def test_ar1_stationary_variance():
    """Long-run variance of an AR(1) with unit shocks is 1 / (1 - phi^2)."""
    rng = np.random.default_rng(1)
    x = cpp.ar1_paths(rng.standard_normal((2000, 600)), 0.7, 1 / np.sqrt(1 - 0.49))
    assert abs(x[:, 100:].var() / (1 / (1 - 0.49)) - 1) < 0.02


def test_markov_matches_reference_and_stationary_share():
    rng = np.random.default_rng(2)
    U = rng.random((3000, 31, 24))
    pi = np.full(24, 0.3); p11 = np.full(24, 0.8); p01 = pi * (1 - p11) / (1 - pi)
    a, b = cpp.markov_states(U, pi, p11, p01), ref.markov_states(U, pi, p11, p01)
    assert np.array_equal(a, b)
    assert abs(a.mean() - 0.3) < 0.01


@pytest.mark.parametrize("with_states", [False, True])
def test_solve_level_and_prices_match_reference(with_states):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((400, 30, 24)) * 0.5
    S = (rng.random(x.shape) < 0.2).astype(np.uint8) if with_states else None
    upper = 9999.0 if with_states else 10000.0
    Lc = cpp.solve_level(x, S, 10000.0, upper, 5000.0, np.log(100), np.log(30000), 40)
    Lr = ref.solve_level(x, S, 10000.0, upper, 5000.0, np.log(100), np.log(30000), 40)
    assert abs(Lc - Lr) < 1e-9
    assert np.allclose(cpp.prices(x, S, Lc, 10000.0, upper), ref.prices(x, S, Lr, 10000.0, upper), rtol=1e-12)


@pytest.fixture(scope="module")
def df():
    return prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))


@pytest.mark.parametrize("cls", [HourlyPriceModel, CapRegimePriceModel])
def test_full_simulation_identical_across_engines(df, cls):
    m = cls().fit(df, "2026-06-30")
    if isinstance(m, CapRegimePriceModel):
        m.rho = 0.85
    m.engine = "cpp";    a = m.simulate_month("2026-09-01", 6500.0, n_paths=500, seed=11)
    m.engine = "python"; b = m.simulate_month("2026-09-01", 6500.0, n_paths=500, seed=11)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-6)


def test_engine_selector():
    assert engine.get("python") is ref
    assert engine.get("cpp") is cpp
