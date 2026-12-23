"""Phase 1 tests: run with `pytest -q` after building the dataset."""
import pandas as pd
import pytest

from src.pipeline.build_dataset import _num
from src.pipeline.paths import CLEAN


def test_num_parses_exchange_formats():
    out = _num(pd.Series(["3,465.00", "-", "", "12.07"]))
    assert out.iloc[0] == 3465.0 and pd.isna(out.iloc[1]) and pd.isna(out.iloc[2]) and out.iloc[3] == 12.07


@pytest.fixture(scope="module")
def iex():
    return pd.read_parquet(CLEAN / "iex_dam_15min.parquet")


def test_iex_96_blocks_per_day(iex):
    assert (iex.groupby("date").size() == 96).all()


def test_iex_blocks_numbered_1_to_96(iex):
    assert iex.block.min() == 1 and iex.block.max() == 96


def test_monthly_mean_matches_15min_data(iex):
    m = pd.read_parquet(CLEAN / "iex_monthly.parquet").set_index("month")
    jan = iex[(iex.date >= "2026-01-01") & (iex.date < "2026-02-01")].mcp_rs_mwh.mean()
    assert abs(m.loc["2026-01-01", "mcp_mean"] - jan) < 1e-6


def test_vwap_below_time_average_in_2026(iex):
    """Cheap solar hours carry most volume, so volume-weighting lowers the average."""
    m = pd.read_parquet(CLEAN / "iex_monthly.parquet")
    m26 = m[(m.month >= "2026-03-01") & (m.month <= "2026-10-01")]
    assert (m26.mcp_vwap < m26.mcp_mean).all()


def test_futures_one_row_per_date_and_contract():
    for f in ("nse_futures_daily", "mcx_futures_daily"):
        d = pd.read_parquet(CLEAN / f"{f}.parquet")
        assert not d.duplicated(["trade_date", "expiry"]).any()
