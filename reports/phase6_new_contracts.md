# Phase 6: would solar-hours and evening-peak contracts help?

India's listed electricity futures are monthly and cover all hours. A web search on 24 December 2026 found no solar-hours or
evening-peak contract from NSE or MCX. This tests two hypothetical ones, each settling on the simple average IEX price in its hours:
**solar 09:00-17:00** and **evening 18:00-24:00**.

Hedge sizes come only from matching hours: the user's hourly pattern is fitted with the hours of the contracts available. No price
model or past outcome sets them. For example, an evening buyer uses roughly 0.4 MWh of the all-hours contract and 0.7 of the evening one.

## Result (16 contract months, Aug 2025 - Nov 2026)
| User | New contract | Best available today | With the new contract | Extra (95% range) | Left over |
| --- | --- | --- | --- | --- | --- |
| Evening buyer, 17:00-23:00 | evening | 39% | **66%** | +27 points (+6 to +53) | Rs 293/MWh |
| Solar plant | solar | 57% | **76%** | +18 points (+8 to +34) | Rs 153/MWh |
| Two-shift factory, 06:00-22:00 | solar | 60% | 66% | +6 points (-7 to +22): not proven | Rs 228/MWh |

Each user needs only the one contract that fits its hours; adding both gave no meaningful extra benefit.
The 24x7 factory is left out: MCX already removes 87%, and a fairly priced all-hours contract fits it by construction.

## Is the comparison fair?
A contract that does not exist has no market price. It is given the price expected the day before delivery, consistent with that
day's MCX futures price. Real contracts carry real pricing errors. With fair prices for the existing contracts too:
evening 37% -> 66%, solar 40% -> 76%, two-shift 54% -> 66%.

## Checks (best available today -> with the new contract)
| Check | Evening buyer | Solar plant | Two-shift |
| --- | --- | --- | --- |
| Main result | 39 -> 66 | 57 -> 76 | 60 -> 66 |
| Expected prices from last month's pattern, not our model | 37 -> 66 | 40 -> 80 | 55 -> 59 |
| Without September 2026 | 25 -> 59 | 50 -> 71 | 41 -> 49 |
| 13 months before launch | 5 -> 61 | 42 -> 81 | 57 -> 66 |

## The hours chosen matter
| Evening contract 18:00-24:00, buyer active | MCX alone | With evening contract |
| --- | --- | --- |
| 16:00-22:00 | 45% | 47% |
| 17:00-23:00 | 39% | 66% |
| 18:00-22:00 | 19% | 60% |
| 19:00-24:00 | 19% | 71% |
| 16:00-24:00 | 50% | 74% |

A buyer who starts at 16:00 and stops at 22:00 gains almost nothing. For the 17:00-23:00 buyer, other evening windows remove 57-78%.
(A window of exactly 17:00-23:00 scores 100% by construction and is not a finding.) Solar windows between 08:00 and 18:00 remove 61-80%.

## Known weaknesses
- Fair pricing is assumed. A thin new market could be mispriced, costly to trade, or hard to exit.
- Factory and buyer loads are synthetic; solar output risk from cloudy months is excluded.
- 16 contract months, so ranges are wide.
- The Rs 10,000 price cap already limits evening prices. Changing it would change the value of an evening contract.

Reproduce: `python -m src.hedging.backtest`, `python -m src.hedging.new_contracts`, then `python -m src.hedging.figures`.
