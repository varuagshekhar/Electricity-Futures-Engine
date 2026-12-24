# Settlement audit

Run: `python -m src.valuation.settlement_audit`. Outputs: `settlement_candidates.csv`, `settlement_attribution.csv`,
`settlement_drivers.csv`, `mcx_rule_frozen.json`, `figures/11_settlement_attribution.png`.

## 1. Which formula do the exchanges use?
Four candidates computed from IEX 15-minute prices and volumes, scored against the 16 official due date rates (Aug 2025 - Nov 2026).

| Formula | MCX mean / max error | MCX months within 0.1% | NSE mean / max error |
| --- | --- | --- | --- |
| A. Simple average of all blocks | 1.24% / 6.85% | 1 | 18.4% / 48.4% |
| B. Volume-weighted average of all blocks | 13.7% / 32.4% | 0 | 0.81% / 2.10% |
| C. Simple average of daily volume-weighted prices (NSE rule) | 13.7% / 31.9% | 0 | 0.81% / 1.71% |
| D. Days weighted by volume, simple average within each day | **0.005% / 0.018%** | **16** | 17.6% / 46.2% |

D is the only formula that matches MCX, and it matches every month. For NSE, B and C are indistinguishable with IEX data alone;
NSE publishes rule C over three exchanges (IEX, PXIL, HPX), which explains the remaining 0.8%.

## 2. Frozen rule
Rule D was frozen on 24 December 2026 (`mcx_rule_frozen.json`). For every MCX settlement published afterwards: add the new
`DueDateRate_*.xls` to `data/Raw/mcx_ddr/`, rebuild the data, rerun the audit. The new month appears under `out_of_sample`
with its error. This is the only test of the rule on months not used to find it.

## 3. Where the MCX-NSE gap comes from
An exact identity for every month:

    MCX - NSE = (MCX - rule D) + (rule D - A) + (A - C) + (C - NSE)
                frozen-rule      across days    within days   exchange mix
                residual

The middle two terms are covariances (checked in `tests/test_settlement_audit.py`):
- across days = cov(daily mean price, daily volume) / mean daily volume
- within days = - mean over days of [ cov(block price, block volume) / mean block volume ]

Since launch (16 months), share of total absolute movement: **within days 89%**, across days 7%, exchange mix 3.5%,
frozen-rule residual under 0.1%. In September 2026 the gap was Rs 2,285/MWh, of which Rs 2,416 came from within-day weighting.

## 4. What moves the within-day effect (57 months, Apr 2022 - Nov 2026)
| Driver | Pearson r | Spearman rho |
| --- | --- | --- |
| Price-volume correlation within the month | -0.81 | -0.97 |
| Share of blocks at the Rs 10,000 ceiling | 0.60 | 0.57 |
| Midday (11:00-15:00) / evening (18:00-23:00) price | -0.62 | -0.67 |

The first is nearly mechanical: the within-day effect is a covariance, and the correlation is its scaled form. The other two are
economic: the gap is larger when evenings hit the ceiling and midday prices are deep. These are associations, not causal estimates.
