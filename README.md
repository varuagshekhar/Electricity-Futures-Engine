# Which electricity future should you hedge with?

**A pricing and hedging engine for India's electricity futures (Python, C++)**

India launched monthly electricity futures on MCX and NSE in July 2025. They pay out on a monthly average price, but factories,
solar plants and evening buyers face prices that swing from about Rs 1,500/MWh at midday to Rs 8,400 in the evening. This project
measures how much price risk the futures really remove, and for whom.

**[Read the paper (PDF)](docs/paper.pdf)**

![Share of price surprise removed by each exchange](reports/figures/09_hedge_effectiveness.png)

## Findings
1. **The two contracts average prices differently.** MCX averages simply within each day and weights days by volume; NSE weights
   hours by volume and treats days equally. The MCX rule, not spelled out in its specification, reproduces all 16 official
   settlements to within 0.02%. In September 2026 MCX settled 46% above NSE.
   The gap splits exactly into four parts; since launch, weighting *hours* by volume (busy hours are now cheap hours)
   accounts for 89% of it. The MCX rule was frozen on 24 December 2026 so later settlements can test it.
2. **So the right exchange depends on when you use power.** One-for-one, MCX removes 87% of a 24x7 factory's price surprise (NSE 35%),
   while NSE removes 57% of a solar plant's (MCX 19%).
   The choice only started to matter once the settlements split in April 2026: before that, MCX and NSE removed 60% and 61% of
   the solar plant's surprise; afterwards 0% and 55%.
3. **Evening buyers are poorly served.** The better contract removes only 39%. A hypothetical evening-peak contract would raise that
   to 66%, and a solar-hours contract would raise the solar plant's figure from 57% to 76%.
4. **Simple beat clever.** Simulation-optimised mixes of both contracts did worse on real months than the right contract one-for-one,
   and needed impractical positions (for the evening buyer, 2.4 MWh of futures per MWh used, long one exchange and short the other).
   Capping positions at 0-1 MWh fixes the evening case (17% -> 38%, equal to MCX one-for-one) but not the solar case (32% -> 35%),
   where the model's hedge ratio itself is wrong.
5. **No detectable risk premium** just before delivery: +1.0% on MCX (95% range -6.2% to +8.7%), +5.3% on NSE (-0.9% to +11.4%).

"Price surprise" is the realised price minus the price expected the day before delivery, measured as a root mean square.
All hedging results use 16 contract months, so ranges are wide; they are given in the paper and in `reports/`.

## How it works
| Part | Code | Report |
| --- | --- | --- |
| Data pipeline: 165,888 fifteen-minute prices, futures, settlements | `src/pipeline` | [data quality](reports/data_quality.md) |
| Hourly price model with a price-cap state, and a volume model | `src/model` | [price model](reports/phase2_price_model.md) |
| C++ simulation engine, about 5-9x faster than NumPy end to end | `src/engine` | [engine](reports/phase3_engine.md) |
| Settlement formulas, forecasts, risk premium | `src/valuation` | [valuation](reports/phase4_valuation.md) |
| Settlement audit: candidate formulas, frozen MCX rule, gap attribution | `src/valuation/settlement_audit.py` | [audit](reports/settlement_audit.md) |
| Hedge optimiser and backtest | `src/hedging` | [hedging](reports/phase5_hedging.md) |
| Solar-hours and evening-peak contracts | `src/hedging/new_contracts.py` | [new contracts](reports/phase6_new_contracts.md) |

## Run it
Needs Python 3.12 and a C++ compiler (on Windows, Visual Studio Build Tools).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python setup.py build_ext --inplace
python reproduce.py
```

`reproduce.py` rebuilds every table and figure from the raw files and runs the tests.

**The data is not included**, because it belongs to the exchanges. Download it for free and place it beside this folder:

| Folder | Files | Source |
| --- | --- | --- |
| `../data/Raw/iex_dam` | `IEX_DAM_YYYY-MM.xlsx`, one per month from April 2022 | IEX, day-ahead market snapshot |
| `../data/Raw/mcx_futures` | `MCX_ELECDMBL_*.csv`, one per contract | MCX, bhavcopy, commodity-wise |
| `../data/Raw/mcx_ddr` | `DueDateRate_*.xls` | MCX, due date rate |
| `../data/Raw/nse_futures` | `NSE_ELECMBL_*.csv`, per-contract files in `by_contract` | NSE, commodity derivatives history |
| `../data/Raw/nse_ddr` | `NSE_DDR_YYYY.csv` | NSE, historical monthly DDR |
| `../data/Raw/solar_nasa_power` | `POWER_Point_Hourly_*.csv` | NASA POWER, hourly |

## Limits
Sixteen contracts in one unusual year. Factory loads are synthetic, solar output risk is excluded, and trading costs are not
deducted. New contracts are assumed fairly priced. This is research, not investment advice.
