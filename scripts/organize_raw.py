"""
Sort the manually downloaded raw files into one folder per source, with names
that say what each file contains. Files are MOVED, never deleted. Every move is
recorded in data/Raw/manifest.csv so nothing is lost and it can be undone.

Usage (from the repo folder):
    python scripts/organize_raw.py            # dry run: prints the plan
    python scripts/organize_raw.py --apply    # performs the moves
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "Raw"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def iex_month(p: Path) -> str | None:
    """Return 'YYYY-MM' from the first data row of an IEX DAM export."""
    df = pd.read_excel(p, header=None, nrows=7)
    m = re.match(r"(\d\d)-(\d\d)-(\d{4})", str(df.iloc[5, 0]))
    return f"{m.group(3)}-{m.group(2)}" if m else None


def first_col(df: pd.DataFrame, name: str) -> pd.Series:
    cols = {c.strip().lstrip("\ufeff"): c for c in df.columns}
    return df[cols[name]].astype(str).str.strip()


def plan() -> list[tuple[Path, Path, str]]:
    moves, seen = [], {}
    for p in sorted(RAW.iterdir()):
        if p.is_dir() or p.name == "manifest.csv":
            continue
        n = p.name
        try:
            if n.startswith("DAM_Market Snapshot") and n.endswith(".xlsx"):
                ym = iex_month(p)
                dest = RAW / "iex_dam" / f"IEX_DAM_{ym}.xlsx"
                note = "IEX day-ahead 15-min, month " + ym
            elif n.startswith("BhavCopyCommodiyWise"):
                d = pd.read_csv(p, dtype=str)
                exp = first_col(d, "Expiry Date").iloc[0]
                dest = RAW / "mcx_futures" / f"MCX_ELECDMBL_{exp}.csv"
                note = "MCX daily prices, contract " + exp
            elif n.startswith("FUTENR"):
                d = pd.read_csv(p, dtype=str)
                exp = first_col(d, "Expiry Date").iloc[0]
                dest = RAW / "nse_futures" / "by_contract" / f"NSE_ELECMBL_{exp}.csv"
                note = "NSE daily prices, contract " + exp
            elif n.startswith("NSE_ELECMBL"):
                dest = RAW / "nse_futures" / n
                note = "NSE daily prices, all contracts"
            elif n.startswith("NSE_DDR"):
                dest = RAW / "nse_ddr" / n
                note = "NSE monthly DDR"
            elif n.startswith("POWER_Point_Hourly"):
                dest = RAW / "solar_nasa_power" / n
                note = "NASA POWER hourly irradiance (UTC)"
            elif n.lower().endswith(".pdf"):
                dest = RAW / "docs" / n
                note = "circular / brochure"
            else:
                dest = RAW / "_unsorted" / n
                note = "unrecognised"
        except OSError:
            dest = RAW / "_unreadable" / n
            note = "could not be read (cloud-only?)"
        # identical content already planned -> duplicate
        if dest.parent.name not in ("_unreadable", "docs"):
            h = md5(p) if "unreadable" not in note else None
            if h and h in seen:
                dest = RAW / "_duplicates" / n
                note = "identical to " + seen[h]
            elif h:
                seen[h] = dest.name
        # same target name but different content -> keep both
        taken = {m[1] for m in moves}
        if dest in taken:
            dest = dest.with_name(dest.stem + "__" + md5(p)[:6] + dest.suffix)
            note += " (second version, compare)"
        moves.append((p, dest, note))
    return moves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    moves = plan()
    for src, dst, note in moves:
        print(f"{src.name:45s} -> {dst.relative_to(RAW)}   [{note}]")
    if not args.apply:
        print("\nDry run only. Re-run with --apply to move the files.")
        return
    rows = []
    for src, dst, note in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        rows.append({"original_name": src.name, "new_path": str(dst.relative_to(RAW)), "note": note})
    man = RAW / "manifest.csv"
    old = pd.read_csv(man) if man.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)]).to_csv(man, index=False)
    print(f"\nMoved {len(rows)} files. Log: {man}")


if __name__ == "__main__":
    sys.exit(main())
