# Phase 3: C++ simulation engine

## What moved to C++ (src/engine/powersim.cpp, bound to Python with pybind11)
| Function | What it does |
| --- | --- |
| `ar1_paths` | Day-to-day and hour-to-hour shock recursions |
| `markov_states` | Capped / normal state chain for every hour across days |
| `solve_level` | Bisection for the price level that matches the target monthly mean (40 passes) |
| `prices` | Final capped prices for the solved level |

Paths are independent, so each function parallelises across paths with OpenMP. Random numbers are
still drawn in Python and passed in, so the C++ and Python versions receive identical inputs.

## Correctness (tests/test_engine.py)
- Each kernel matches the NumPy reference (`src/engine/reference.py`) to within 1e-9.
- AR(1) matches the closed form x_t = x_0 * phi^t and the stationary variance 1 / (1 - phi^2).
- The capped-state chain reproduces its stationary share (0.30 within 0.01).
- A full simulated month is identical across engines for both price models.

## Speed (reports/engine_benchmark.csv; Windows laptop, 18 logical CPUs)
| Test | Paths | Python (s) | C++ (s) | Speed-up |
| --- | --- | --- | --- | --- |
| Hourly AR(1) recursion | 50,000 | 0.789 | 0.054 | 14.5x |
| Capped-state chain | 50,000 | 0.239 | 0.039 | 6.1x |
| Level search (40 passes) | 50,000 | 22.495 | 2.492 | 9.0x |
| Full month, two-regime model | 2,000 | 1.922 | 0.213 | 9.0x |
| Full month, two-regime model | 20,000 | 10.344 | 2.128 | 4.9x |

End-to-end gains shrink with more paths because random-number generation and the copula transform
still run in Python. Timings vary between runs: a second run gave 7.8x and 4.5x for the full month.
