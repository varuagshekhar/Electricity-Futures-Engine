"""Phase 4 tests: settlement formulas, volume model, forecast timing, premium rules."""
import numpy as np
import pandas as pd
import pytest

from src.model.price_model import prepare_hourly
from src.model.volume_model import HourlyVolumeModel
from src.pipeline.paths import CLEAN
from src.valuation.forecast import forecast_month
from src.valuation.risk_premium import traded_price
from src.valuation.settlement import mcx_settlement, nse_settlement, settlements_by_month


def test_settlement_formulas_by_hand():
    p = np.array([[100.0, 300.0], [400.0, 600.0]]); v = np.array([[3.0, 1.0], [6.0, 6.0]])
    assert mcx_settlement(p, v) == pytest.approx((200 * 4 + 500 * 12) / 16)
    assert nse_settlement(p, v) == pytest.approx((150 + 500) / 2)


def test_settlements_equal_simple_average_when_volume_is_flat():
    p = np.random.default_rng(0).uniform(1000, 9000, (5, 30, 24)); v = np.ones_like(p)
    assert np.allclose(mcx_settlement(p, v), p.mean((1, 2))) and np.allclose(nse_settlement(p, v), p.mean((1, 2)))


def test_mcx_formula_reproduces_every_official_settlement():
    q = pd.read_parquet(CLEAN / "iex_dam_15min.parquet")
    x = settlements_by_month(q[q.date >= "2025-08-01"], "mcp_rs_mwh", "mcv_mw").merge(
        pd.read_parquet(CLEAN / "mcx_ddr_monthly.parquet"), on="month")
    assert len(x) >= 16 and ((x.mcx / x.mcx_ddr - 1).abs() < 0.001).all()


def test_volume_model_uses_no_later_data_and_is_reproducible():
    df = prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))
    a = HourlyVolumeModel().fit(df, "2026-05-31")
    b = HourlyVolumeModel().fit(df[df.date <= "2026-05-31"], "2026-05-31")
    assert np.array_equal(a.a, b.a) and np.array_equal(a.b, b.b)
    p = np.random.default_rng(0).uniform(1000, 9000, (20, 30, 24))
    v = a.simulate("2026-06-01", p, seed=1)
    assert v.shape == p.shape and (v > 0).all() and np.array_equal(v, a.simulate("2026-06-01", p, seed=1))


def _daily():
    d = pd.date_range("2023-01-01", "2026-06-30")
    return pd.Series(np.random.default_rng(1).uniform(3000, 5000, len(d)), index=d)


def test_forecast_ignores_prices_after_the_known_date():
    s, known, month = _daily(), pd.Timestamp("2026-04-10"), pd.Timestamp("2026-04-01")
    changed = s.copy(); changed[known + pd.Timedelta(days=1):] = 9999.0
    assert forecast_month(s, known, month, 0.5, 60) == forecast_month(changed, known, month, 0.5, 60)


def test_forecast_equals_actual_once_month_is_complete():
    s, month = _daily(), pd.Timestamp("2026-04-01")
    assert forecast_month(s, pd.Timestamp("2026-04-30"), month, 0.5, 60) == pytest.approx(s["2026-04"].mean())


def test_stale_and_untraded_prices_are_rejected():
    m = pd.Timestamp("2026-04-01")
    f = pd.DataFrame({"exchange": "NSE", "contract_month": m, "close": [4000.0, 4100.0], "traded": [True, False],
                      "trade_date": pd.to_datetime(["2026-03-10", "2026-03-30"])})
    assert traded_price(f, "NSE", m, pd.Timestamp("2026-03-31")) is None
    assert traded_price(f, "NSE", m, pd.Timestamp("2026-03-12"))[1] == 4000.0
