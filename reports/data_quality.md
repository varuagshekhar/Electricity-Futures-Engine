# Data quality report

Generated from data/clean on 2026-12-23 19:49.

| Result | Check | Detail |
| --- | --- | --- |
| PASS | IEX: every calendar day present | 1728 of 1728 days, 2022-04-01 to 2026-12-23 |
| PASS | IEX: 96 blocks every day | days with other counts: 0 |
| PASS | IEX: no duplicate timestamps | 0 duplicates |
| PASS | IEX: no missing prices | 0 missing |
| PASS | IEX: prices within 0-20,000 | min 21, max 20,000 |
| PASS | IEX: price ceiling regimes identified | 2022Q2-2022Q2: 20,000; 2022Q3-2023Q1: 12,000; 2023Q2-2026Q4: 10,000 |
| PASS | NSE: settled contracts have expiry-day rows | 16 of 16 contracts, data 2025-07-14 to 2026-11-30 |
| PASS | MCX: settled contracts have expiry-day rows | 16 of 16 contracts, data 2025-07-10 to 2026-11-27 |
| PASS | NSE DDR vs IEX daily-VWAP average (IEX is ~90% of volume) | mean abs gap 0.74%, max 2.44% |
| WARN | MCX expiry close vs IEX simple monthly mean (proxy until MCX DDR file added) | mean abs gap 1.43%, max 6.37%: download MCX DDR to confirm |
| WARN | Solar: hourly series covers futures period | 2022-04-01 05:00:00 to 2026-10-01 05:00:00 |

## Headline facts

- 2026 average price by hour: lowest 1,535 Rs/MWh at 13:00, highest 8,372 at 19:00.
- 2026 average cleared volume: 10,537 MW at 12:00 vs 4,037 MW at 23:00.
- Share of 2026 blocks at the Rs 10,000 ceiling: 27.3%.
- Time-average vs volume-weighted monthly price (last 6 complete months):
  - Jun 2026: simple 5,168 vs volume-weighted 3,892 (+33%)
  - Jul 2026: simple 4,996 vs volume-weighted 3,825 (+31%)
  - Aug 2026: simple 4,881 vs volume-weighted 3,608 (+35%)
  - Sep 2026: simple 7,343 vs volume-weighted 4,927 (+49%)
  - Oct 2026: simple 6,657 vs volume-weighted 4,602 (+45%)
  - Nov 2026: simple 4,088 vs volume-weighted 3,525 (+16%)
