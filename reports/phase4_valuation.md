# Phase 4: futures valuation and risk premium

## 1. How the contracts really settle
| | Within a day | Across days | Check against official prices |
| --- | --- | --- | --- |
| MCX | simple average of 96 blocks | weighted by daily volume | 16 of 16 months within 0.02% |
| NSE | weighted by block volume | simple average | IEX-only proxy: 0.74% average gap since 2022 |

The MCX specification only says "volume weighted average". The exact rule was inferred by testing candidate
formulas. This corrects Phases 1-2, which treated MCX as a plain simple average (wrong by up to 6.8%).

## 2. Is there a risk premium?
Futures price divided by final settlement, minus 1. Only prices from days the contract really traded.

| Exchange | When | Contracts | Average | 95% range | p-value |
| --- | --- | --- | --- | --- | --- |
| MCX | day before delivery | 16 | +1.0% | -6.2% to +8.7% | 0.80 |
| NSE | day before delivery | 16 | +5.3% | -0.9% to +11.4% | 0.13 |
| MCX | 1 month before | 14 | +3.6% | -10.1% to +18.4% | 0.64 |
| NSE | 1 month before | 10 | +7.7% | -3.8% to +19.0% | 0.24 |

**No premium distinguishable from zero.** That is not proof of none: with 16 contracts, only a premium of about
11% (MCX) or 9% (NSE) would be detected reliably. Two months ahead there are only 6 MCX and 2 NSE usable prices.
MCX traded 19% below settlement there (p = 0.03), but that is too few contracts, and one of six tests, to rely on.

## 3. Do futures forecast well?
Average miss versus final settlement:

| Exchange | When | Futures | Our forecast | Last 30 days |
| --- | --- | --- | --- | --- |
| MCX | day before delivery | 10.9% | 14.3% | 15.5% |
| NSE | day before delivery | 9.5% | 10.3% | 10.5% |
| MCX | 1 month before | 22.8% | 21.3% | 22.6% |
| NSE | 1 month before | 16.4% | 11.1% | 13.2% |

Just before delivery futures were the best forecast; a month earlier they were not. Differences are small-sample.

## 4. NSE price relative to MCX
NSE settled at 96-105% of MCX through early 2026 (95% in March), then fell to 68-85% from April. Average miss when
predicting that ratio before delivery: our model 6.1%, the futures market 6.3%, "same as last month" 5.5%.
So the model matches the market but does not beat it, and gives no evidence of a tradable mispricing.

## Known weaknesses
- The volume model was redesigned after its first version missed by 11.6% on these 16 months, so its 6.1% is not a
  clean out-of-sample score. Its two-month profile was chosen on pre-launch months only (3.0% vs 3.7% for last month).
- Sixteen contracts, in a year when the market changed sharply.
- NSE settlement uses three exchanges; only IEX volumes are modelled.
- Premiums ignore margin, fees and bid-ask spread.

Reproduce: `python -m src.valuation.risk_premium`, then `python -m src.valuation.figures`.
