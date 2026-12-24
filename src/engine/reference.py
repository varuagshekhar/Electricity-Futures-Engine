"""Pure-Python (NumPy) reference implementation. The C++ engine must match these exactly."""
from __future__ import annotations

import numpy as np


def ar1_paths(innov: np.ndarray, phi: float, init_scale: float) -> np.ndarray:
    out = np.empty_like(innov, dtype=float)
    out[:, 0] = innov[:, 0] * init_scale
    for t in range(1, innov.shape[1]):
        out[:, t] = phi * out[:, t - 1] + innov[:, t]
    return out


def markov_states(U: np.ndarray, pi: np.ndarray, p11: np.ndarray, p01: np.ndarray) -> np.ndarray:
    S = np.empty(U.shape, dtype=np.uint8)
    S[:, 0] = U[:, 0] < pi
    for d in range(1, U.shape[1]):
        S[:, d] = np.where(S[:, d - 1] == 1, U[:, d] < p11, U[:, d] < p01)
    return S


def _prices(x, states, L, cap, upper):
    p = np.minimum(np.exp(L + x), upper)
    return p if states is None else np.where(states == 1, cap, p)


def solve_level(x, states, cap, upper, target, lo, hi, iters=40) -> float:
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _prices(x, states, mid, cap, upper).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def prices(x, states, L, cap, upper) -> np.ndarray:
    return _prices(x, states, L, cap, upper)
