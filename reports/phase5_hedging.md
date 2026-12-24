# Phase 5: hedge engine and backtest

**Question:** how much of a user's price surprise do monthly futures remove?
Surprise = realised price per MWh (after hedging) minus the price expected the day before delivery.
Hedges use only data known then, real traded futures prices, and official settlements. 16 contracts, Aug 2025 - Nov 2026.

## Result: one MWh of futures per MWh of energy
| User | Surprise without hedge | MCX removes | NSE removes | NSE minus MCX (95% range) |
| --- | --- | --- | --- | --- |
| 24x7 factory | Rs 746/MWh | **87%** | 35% | -52 points (-94 to -38) |
| Two-shift factory | Rs 677/MWh | 60% | 52% | -8 points (-30 to +34): no clear winner |
| Evening buyer, 17:00-23:00 | Rs 865/MWh | **39%** | 17% | -22 points (-41 to -10) |
| Solar plant (seller) | Rs 628/MWh | 19% | **57%** | +38 points (+19 to +66) |

Figures are reductions in typical (root mean square) surprise. What is left is the hourly mismatch: about
Rs 100/MWh for the 24x7 factory on MCX, Rs 270 for solar on NSE, and Rs 530 for the evening buyer on MCX.

**Why:** a hedge works when the contract weights hours the way the user does. MCX counts every hour equally, like a
24x7 factory. NSE gives more weight to busy midday hours, like a solar plant. Neither covers evening peaks well.

## The optimiser did not beat the simple rule
| User | Best one-for-one | Best mix of both (min variance) | Cost-at-risk mix |
| --- | --- | --- | --- |
| 24x7 factory | 87% | 66% | 64% |
| Two-shift factory | 60% | 58% | 57% |
| Evening buyer | 39% | 17% | 14% |
| Solar plant | 57% | 32% | 34% |

In the simulations the mixes look best; on real months they do not. The model gets the link between the month's overall level
and each part of the day wrong. It advised selling 0.59 MWh of NSE futures per MWh of solar; hindsight says about 1.1.
For the evening buyer it advised 1.6 on NSE; hindsight says about 0.9. Splitting across exchanges is therefore not supported.

## Checks
| Check (one-for-one) | 24x7: MCX / NSE | Two-shift | Evening | Solar |
| --- | --- | --- | --- | --- |
| Main result | 87 / 35 | 60 / 52 | 39 / 17 | 19 / 57 |
| Expected price without our model | 85 / 38 | 55 / 41 | 38 / 20 | 27 / 43 |
| Without September 2026 | 79 / 17 | 41 / 47 | 25 / 2 | 7 / 50 |
| 13 months before launch (forecast replaces futures price) | 84 / 72 | 57 / 56 | 5 / -4 | 36 / 42 |

A different random seed moves these by less than 1 point. The solar and 24x7 rankings hold in every check. Before launch
the exchanges were much closer, because the two settlement prices had not yet split.

## Practicalities
- A 10 MW 24x7 factory needs about 144 lots a month and a 10 MW solar plant about 28. In the five days before delivery,
  average daily volume was about 860 lots on MCX and 1,220 on NSE, but as low as 234 and 104 for the thinnest contracts.
- Futures gains averaged +Rs 83/MWh for MCX buyers and -Rs 160/MWh for NSE buyers. Neither differs reliably from zero (Phase 4).
- Not charged in the backtest: bid-ask spread, brokerage, exchange fees, margin funding. These shift average cost, not the
  risk removed. Illustration: 10% margin on Rs 4,500 for two months at an assumed 10% a year costs about Rs 7.5/MWh.

## Known weaknesses
- 16 contracts; ranges are wide. The MCX range for solar includes zero benefit.
- Factory loads are synthetic. Solar uses a typical-year shape, so output (volume) risk from cloudy months is excluded.
- Hedges are held from the day before delivery to settlement, with no rebalancing.

Reproduce: `python -m src.hedging.backtest`, `python -m src.hedging.robustness`, `python -m src.hedging.figures`.

## Refinements (24 December 2026)
**Decision timing.** Each hedge is now decided on the date of the last futures trade used (1-3 days before delivery), with
models fitted only on data up to that date and only forecast errors of complete months. Six of 16 months were affected.
One-for-one results moved by at most 0.1 points; the evening buyer's cost-at-risk mix fell from 17% to 14%.

**Budget-free check** (`hedge_robustness_basis.csv`). The expected price is centred on the MCX futures price, which could
favour MCX. Measuring instead the distance between each user's realised price and each settlement (no expected price) gives
the same winners: MCX for the 24x7 factory (Rs 98 vs 1,064/MWh) and evening buyer (Rs 2,414 vs 3,223, mostly a predictable
offset), NSE for the solar plant (Rs 1,605 vs 2,427). The two-shift factory favours NSE on this measure, consistent with "no clear winner".

**Leave one month out** (`hedge_robustness_leave_one_out.csv`). No single month changes the winner for the 24x7 factory,
evening buyer or solar plant. For the two-shift factory, dropping September 2026 does.

**Before vs after April 2026** (`hedge_robustness_split_april_2026.csv`, share removed, MCX / NSE)
| User | Aug 2025 - Mar 2026 | Apr - Nov 2026 |
| --- | --- | --- |
| 24x7 factory | 94% / 75% | 85% / 26% |
| Two-shift factory | 80% / 72% | 54% / 45% |
| Evening buyer | 21% / 19% | 54% / 15% |
| Solar plant | 60% / 61% | 0% / 55% |

The exchanges were close to interchangeable until the settlements split; afterwards the choice decides most of the result.

**Position sizes of the optimised mixes** (`hedge_robustness_position_size.csv`). Evening buyer: gross 2.4 MWh of futures
per MWh on average (max 4.0), opposite positions in 10 of 16 months. Solar plant: opposite positions in all 16 months.

**Capped mix** (`Capped mix` in `hedge_backtest_summary.csv`). Least-variance mix with 0 <= h_mcx, h_nse <= 1 and
h_mcx + h_nse <= 1, solved exactly (`optimiser.min_variance_capped`). Share removed, live months:

| User | One-for-one (better) | Free mix | Capped mix | Capped positions (mean MCX / NSE) |
| --- | --- | --- | --- | --- |
| 24x7 factory | 87% | 66% | 73% | 0.61 / 0.39 |
| Two-shift factory | 60% | 58% | 59% | 0.14 / 0.80 |
| Evening buyer | 39% | 17% | 38% | 0.92 / 0.06 |
| Solar plant | 57% | 32% | 35% | 0.00 / 0.59 |

Oversized long-short positions explain the evening buyer's loss; for the solar plant the model's hedge ratio is the problem.
Inside the simulations the capped mix is worse than the free mix (evening SD Rs 504 vs 309/MWh); on real months it is better.
