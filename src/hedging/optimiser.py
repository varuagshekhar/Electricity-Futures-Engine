"""
Hedge ratios from simulated scenarios.

h = MWh of futures per MWh of the user's own energy. A buyer goes long, a seller short; either way
    price after hedging = X - h . (S - F)
with X the user's own average price, S the settlement and F the futures price paid or received.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def min_variance(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    """h minimising Var(x - S h); S has shape (scenarios, contracts)."""
    S0 = S - S.mean(axis=0)
    return np.linalg.lstsq(S0, x - x.mean(), rcond=None)[0]


def cvar(loss: np.ndarray, alpha: float = 0.95) -> float:
    """Average loss in the worst (1 - alpha) share of scenarios."""
    k = max(1, int(np.ceil(round((1 - alpha) * len(loss), 9))))
    return float(np.sort(loss)[-k:].mean())


def min_cvar(x: np.ndarray, S: np.ndarray, seller: bool, alpha: float = 0.95) -> np.ndarray:
    """h minimising the 95% cost-at-risk (Rockafellar-Uryasev linear programme)."""
    sign = -1.0 if seller else 1.0                         # a seller is hurt by low prices
    y, Y = sign * (x - x.mean()), sign * (S - S.mean(axis=0))
    n, k = S.shape                                          # variables: h (k), t, u (n)
    c = np.r_[np.zeros(k), 1.0, np.full(n, 1 / ((1 - alpha) * n))]
    A = sparse.hstack([sparse.csr_matrix(np.c_[-Y, -np.ones(n)]), -sparse.identity(n)], format="csr")                  # y - Y h - t <= u
    r = linprog(c, A_ub=A, b_ub=-y, bounds=[(None, None)] * (k + 1) + [(0, None)] * n, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[:k]
