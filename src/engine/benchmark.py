"""
Phase 3 benchmark: C++ engine vs Python reference.
  - kernels: the four hot loops on identical random inputs
  - end-to-end: a full month simulated by the two-regime model (random draws included)
Run:  python -m src.engine.benchmark       -> reports/engine_benchmark.csv
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd

from src.engine import reference as ref
from src.pipeline.paths import CLEAN, REPORTS


def _time(fn, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best


def main():
    from src.engine import _powersim as cpp
    from src.model.cap_regime import CapRegimePriceModel
    from src.model.price_model import prepare_hourly

    rows = []
    for n in (1_000, 10_000, 50_000):
        rng = np.random.default_rng(0)
        innov = rng.standard_normal((n, 31 * 24))
        U = rng.random((n, 31, 24)); pi = np.full(24, 0.3); p11 = np.full(24, 0.8); p01 = pi * 0.2 / 0.7
        x = rng.standard_normal((n, 31, 24)) * 0.5
        S = (U < 0.25).astype(np.uint8)
        kern = {
            "hourly AR(1) recursion": (lambda: ref.ar1_paths(innov, 0.8, 1.0), lambda: cpp.ar1_paths(innov, 0.8, 1.0)),
            "capped-state chain": (lambda: ref.markov_states(U, pi, p11, p01), lambda: cpp.markov_states(U, pi, p11, p01)),
            "level search (40 passes)": (lambda: ref.solve_level(x, S, 1e4, 9999, 5000, 4.6, 10.3, 40),
                                         lambda: cpp.solve_level(x, S, 1e4, 9999, 5000, 4.6, 10.3, 40)),
        }
        for name, (fp, fc) in kern.items():
            tp, tc = _time(fp, 2), _time(fc, 3)
            rows.append({"test": name, "paths": n, "python_s": tp, "cpp_s": tc, "speedup_x": tp / tc})

    df = prepare_hourly(pd.read_parquet(CLEAN / "iex_hourly.parquet"))
    m = CapRegimePriceModel().fit(df, "2026-06-30"); m.rho = 0.85
    for n in (2_000, 20_000):
        m.engine = "python"; tp = _time(lambda: m.simulate_month("2026-08-01", 4900.0, n, seed=1), 1)
        m.engine = "cpp";    tc = _time(lambda: m.simulate_month("2026-08-01", 4900.0, n, seed=1), 2)
        rows.append({"test": "full month, two-regime model", "paths": n, "python_s": tp, "cpp_s": tc, "speedup_x": tp / tc})

    res = pd.DataFrame(rows)
    res["machine"] = f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs"
    REPORTS.mkdir(exist_ok=True)
    res.round(4).to_csv(REPORTS / "engine_benchmark.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.drop(columns="machine").round(3).to_string(index=False))
    print("\nMachine:", res.machine.iloc[0])


if __name__ == "__main__":
    main()
