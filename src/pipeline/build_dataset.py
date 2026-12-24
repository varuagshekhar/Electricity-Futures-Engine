"""
Phase 1: turn the raw exchange downloads into clean, analysis-ready tables.

Inputs  (data/Raw/...)                      Outputs (data/clean/...)
  iex_dam/IEX_DAM_YYYY-MM.xlsx         ->  iex_dam_15min.parquet  (one row per 15-min block)
                                           iex_hourly.parquet, iex_daily.parquet, iex_monthly.parquet
  nse_futures/*.csv (+ by_contract/)   ->  nse_futures_daily.parquet
  mcx_futures/*.csv                    ->  mcx_futures_daily.parquet
  nse_ddr/NSE_DDR_YYYY.csv             ->  nse_ddr_monthly.parquet
  mcx_ddr/DueDateRate_*.xls           ->  mcx_ddr_monthly.parquet
  solar_nasa_power/*.csv               ->  solar_hourly_ist.parquet

All timestamps are Indian Standard Time (IST), stored without a timezone.
Run from the repo folder:   python -m src.pipeline.build_dataset
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .paths import CLEAN, RAW

BLOCK_RE = re.compile(r"^\d\d:\d\d - \d\d:\d\d$")


# ---------------------------------------------------------------- helpers
def _num(s: pd.Series) -> pd.Series:
    """'3,465.00' -> 3465.0 ; '-' or '' -> NaN"""
    s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s.replace({"-": np.nan, "": np.nan, "nan": np.nan}), errors="coerce")


def _strip_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().lstrip("\ufeff").strip() for c in df.columns]
    return df


# ---------------------------------------------------------------- IEX
def load_iex() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "iex_dam").glob("IEX_DAM_*.xlsx")):
        raw = pd.read_excel(f, header=None, skiprows=5, dtype=str)
        raw = raw[raw[2].astype(str).str.match(BLOCK_RE)]  # drop daily Max/Min/Avg rows
        df = pd.DataFrame({
            "date": pd.to_datetime(raw[0], format="%d-%m-%Y"),
            "block_label": raw[2].values,
            "purchase_bid_mw": _num(raw[3]).values,
            "sell_bid_mw": _num(raw[4]).values,
            "mcv_mw": _num(raw[5]).values,
            "scheduled_mw": _num(raw[6]).values,
            "mcp_rs_mwh": _num(raw[7]).values,
        })
        start = df["block_label"].str.slice(0, 5)
        df["ts"] = df["date"] + pd.to_timedelta(start + ":00")
        df["source_file"] = f.name
        frames.append(df)
    iex = pd.concat(frames, ignore_index=True)
    iex = iex.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    iex["block"] = (iex["ts"].dt.hour * 4 + iex["ts"].dt.minute // 15 + 1).astype("int16")  # 1..96
    iex["hour"] = iex["ts"].dt.hour.astype("int8")  # 0..23, hour starting
    # energy cleared in the block (MWh) = MW x 0.25 h
    iex["mcv_mwh"] = iex["mcv_mw"] * 0.25
    return iex[["ts", "date", "hour", "block", "block_label", "mcp_rs_mwh", "mcv_mw", "mcv_mwh",
                "scheduled_mw", "purchase_bid_mw", "sell_bid_mw", "source_file"]]


def aggregate_iex(iex: pd.DataFrame) -> dict[str, pd.DataFrame]:
    def agg(g):
        w = g["mcv_mwh"]
        return pd.Series({
            "mcp_mean": g["mcp_rs_mwh"].mean(),                       # simple (time) average
            "mcp_vwap": (g["mcp_rs_mwh"] * w).sum() / w.sum(),        # volume-weighted
            "mcp_min": g["mcp_rs_mwh"].min(),
            "mcp_max": g["mcp_rs_mwh"].max(),
            "volume_mwh": w.sum(),
            "n_blocks": len(g),
        })
    hourly = iex.groupby(iex["ts"].dt.floor("h")).apply(agg, include_groups=False).rename_axis("ts").reset_index()
    daily = iex.groupby("date").apply(agg, include_groups=False).reset_index()
    monthly = iex.groupby(iex["date"].dt.to_period("M")).apply(agg, include_groups=False).rename_axis("month").reset_index()
    # Monthly average of DAILY averages (how exchanges usually build a monthly DDR)
    d = daily.copy()
    d["month"] = d["date"].dt.to_period("M")
    monthly = monthly.merge(
        d.groupby("month").agg(mean_of_daily_mean=("mcp_mean", "mean"), mean_of_daily_vwap=("mcp_vwap", "mean")),
        on="month")
    monthly["month"] = monthly["month"].dt.to_timestamp()
    return {"iex_hourly": hourly, "iex_daily": daily, "iex_monthly": monthly}


# ---------------------------------------------------------------- NSE futures
def load_nse_futures() -> pd.DataFrame:
    files = sorted((RAW / "nse_futures").glob("*.csv")) + sorted((RAW / "nse_futures" / "by_contract").glob("*.csv"))
    frames = []
    for f in files:
        d = _strip_cols(pd.read_csv(f, dtype=str))
        frames.append(pd.DataFrame({
            "trade_date": pd.to_datetime(d["Trade Date"].str.strip(), format="%d-%b-%Y"),
            "expiry": pd.to_datetime(d["Expiry Date"].str.strip(), format="%d-%m-%Y"),
            "open": _num(d["Open Price"]), "high": _num(d["High Price"]), "low": _num(d["Low Price"]),
            "close": _num(d["Close Price"]), "settle": _num(d["Daily Settlement Price"]),
            "oi_lots": _num(d["Open Interest(OI)"]), "volume_lots": _num(d["No. of contracts"]),
            "turnover_rs_cr": _num(d["Turnover (Rs.)"]),
            "source_file": f.name,
        }))
    nse = pd.concat(frames, ignore_index=True)
    # files overlap: keep the copy with the most information for each (date, contract)
    nse["_info"] = nse[["open", "close", "settle", "oi_lots"]].notna().sum(axis=1)
    nse = (nse.sort_values("_info").drop_duplicates(["trade_date", "expiry"], keep="last")
              .drop(columns="_info").sort_values(["trade_date", "expiry"]).reset_index(drop=True))
    nse["contract_month"] = nse["expiry"].dt.to_period("M").dt.to_timestamp()
    nse["traded"] = nse["volume_lots"].fillna(0) > 0
    nse["exchange"] = "NSE"
    return nse


# ---------------------------------------------------------------- MCX futures
def load_mcx_futures() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "mcx_futures").glob("*.csv")):
        d = _strip_cols(pd.read_csv(f, dtype=str))
        vol_000 = _num(d["Volume(In 000's)"].str.replace("MWH", "", regex=False))
        frames.append(pd.DataFrame({
            "trade_date": pd.to_datetime(d["Date"].str.strip(), format="%d %b %Y"),
            "expiry": pd.to_datetime(d["Expiry Date"].str.strip(), format="%d%b%Y"),
            "open": _num(d["Open"]), "high": _num(d["High"]), "low": _num(d["Low"]),
            "close": _num(d["Close"]), "prev_close": _num(d["Previous Close"]),
            "volume_lots": _num(d["Volume(Lots)"]), "volume_mwh": vol_000 * 1000,
            "value_rs_lakh": _num(d["Value(Lacs)"]), "oi_lots": _num(d["Open Interest(Lots)"]),
            "source_file": f.name,
        }))
    mcx = pd.concat(frames, ignore_index=True)
    mcx = mcx.drop_duplicates(["trade_date", "expiry"]).sort_values(["trade_date", "expiry"]).reset_index(drop=True)
    mcx["contract_month"] = mcx["expiry"].dt.to_period("M").dt.to_timestamp()
    mcx["traded"] = mcx["volume_lots"].fillna(0) > 0
    mcx["exchange"] = "MCX"
    return mcx


# ---------------------------------------------------------------- NSE DDR
def load_nse_ddr() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "nse_ddr").glob("NSE_DDR_*.csv")):
        d = _strip_cols(pd.read_csv(f, dtype=str))
        frames.append(pd.DataFrame({
            "month": pd.to_datetime(d.iloc[:, 0].str.strip(), format="%b-%Y"),
            "nse_ddr": _num(d.iloc[:, 1]),
            "source_file": f.name,
        }))
    return pd.concat(frames).drop_duplicates("month").sort_values("month").reset_index(drop=True)


# ---------------------------------------------------------------- MCX DDR
def load_mcx_ddr() -> pd.DataFrame:
    """MCX's 'xls' export is really an HTML table: Date (= expiry) | Commodity | Unit | Due Date Rate."""
    rows = []
    for f in sorted((RAW / "mcx_ddr").glob("DueDateRate_*.xls")):
        for tr in re.findall(r"<tr>(.*?)</tr>", f.read_text(encoding="utf-8"), re.S):
            cells = [c.strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            if len(cells) == 4 and cells[1] == "ELECDMBL":
                rows.append({"expiry": pd.to_datetime(cells[0], format="%m/%d/%Y %I:%M:%S %p"),
                             "mcx_ddr": float(cells[3].replace(",", "")), "source_file": f.name})
    d = pd.DataFrame(rows).drop_duplicates("expiry").sort_values("expiry").reset_index(drop=True)
    d.insert(0, "month", d["expiry"].dt.to_period("M").dt.to_timestamp())
    return d


# ---------------------------------------------------------------- Solar
def load_solar() -> pd.DataFrame:
    """NASA POWER hourly irradiance (UTC) -> IST clock hours + simple PV output per kWp."""
    frames = []
    for f in sorted((RAW / "solar_nasa_power").glob("POWER_Point_Hourly_*.csv")):
        lines = f.read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith("-END HEADER-")) + 1
        d = pd.read_csv(f, skiprows=start)
        frames.append(d)
    s = pd.concat(frames, ignore_index=True).replace(-999, np.nan)
    utc = pd.to_datetime(dict(year=s.YEAR, month=s.MO, day=s.DY, hour=s.HR))
    s = s.assign(utc=utc).drop_duplicates("utc").set_index("utc").sort_index()
    # Each UTC value is an hourly average. IST = UTC + 5:30, so each IST clock hour
    # straddles two UTC hours: split into half-hours, shift, re-average by IST hour.
    half = s[["ALLSKY_SFC_SW_DWN", "T2M"]].resample("30min").ffill()
    half.index = half.index + pd.Timedelta(hours=5, minutes=30)
    ist = half.resample("h").mean()
    ghi = ist["ALLSKY_SFC_SW_DWN"].clip(lower=0)            # W/m2 ~ Wh/m2 per hour
    t_cell = ist["T2M"] + ghi / 800.0 * 20.0                # NOCT-style cell temperature
    temp_factor = 1 - 0.004 * (t_cell - 25.0)                # -0.4%/C for c-Si
    pv = (ghi / 1000.0) * 0.86 * temp_factor                 # kWh per kWp in that hour (14% losses)
    out = pd.DataFrame({"ts": ist.index, "ghi_wm2": ghi.values, "t2m_c": ist["T2M"].values,
                        "pv_kwh_per_kwp": pv.clip(lower=0).values})
    return out.dropna(subset=["ghi_wm2"]).reset_index(drop=True)


# ---------------------------------------------------------------- main
def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    tables = {}
    print("IEX ...", flush=True)
    iex = load_iex(); tables["iex_dam_15min"] = iex
    tables.update(aggregate_iex(iex))
    print("NSE futures ...", flush=True); tables["nse_futures_daily"] = load_nse_futures()
    print("MCX futures ...", flush=True); tables["mcx_futures_daily"] = load_mcx_futures()
    print("NSE DDR ...", flush=True); tables["nse_ddr_monthly"] = load_nse_ddr()
    print("MCX DDR ...", flush=True); tables["mcx_ddr_monthly"] = load_mcx_ddr()
    print("Solar ...", flush=True); tables["solar_hourly_ist"] = load_solar()
    for name, df in tables.items():
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        print(f"  {name:22s} {len(df):>8,} rows -> data/clean/{name}.parquet")


if __name__ == "__main__":
    main()
