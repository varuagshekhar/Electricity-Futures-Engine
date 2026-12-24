# Phase 2: hourly price model

## Model
log price(day, hour) = monthly level + typical daily shape + daily shock + hourly shock, capped at Rs 10,000,
with a second "capped" state for scarcity hours.

| Component | How it is estimated | Fitted value (train Apr 2022 - Jun 2026) |
| --- | --- | --- |
| Daily shape | Last 12 months by weekday/weekend x hour, plus a month-of-year tilt from all years | - |
| Daily shock | AR(1) across days, shocks resampled from history | phi = 0.64 (half-life about 1.6 days) |
| Hourly shock | AR(1) across hours, size varies by hour, resampled from history | phi = 0.79 (half-life about 2.9 hours); kurtosis 5.6 (fat tails) |
| Capped state, persistence | Markov chain per hour across days | P(capped today given capped yesterday) = 0.76 on average |
| Capped state, frequency | Logistic link to the month's price level, recent months weighted more | correlation of fit 0.84 |
| Capped state, scarcity days | Capping linked across hours and to the daily price shock | rho = 0.85 |

## Out-of-sample test (Jul - Nov 2026, never used in fitting)

| Check | Gate | Single-regime model | Two-regime model |
| --- | --- | --- | --- |
| Actual daily averages inside model 90% band | 80-97% | 86.4% | **81.1%** |
| Error in share of hours at the cap | <= 5 points | 14.3 points (fail) | **3.8 points** |
| Hourly profile closer than naive benchmark | - | 3 of 5 months | 3 of 5 months |

Figure: `reports/figures/06_price_model_validation.png` (78 of 120 hour-month averages inside the 5-95% band).

## Known weaknesses
- In the heaviest-cap months (Sep and Oct 2026) the model's day-to-day variation is too small.
- The 06:00 morning peak and the depth of the midday trough are under-predicted in some months.
- Capped observations are treated as a separate state, not as censored values of a latent price.
- The monthly level is taken as given; linking it to futures prices is part of Phase 4.
- Hourly volume is not yet modelled; it is needed for NSE's volume-weighted settlement in Phase 5.
