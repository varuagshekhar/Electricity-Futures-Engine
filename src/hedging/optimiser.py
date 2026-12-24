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


def min_variance_capped(x: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Least-variance h for two contracts with 0 <= h_i <= 1 and h_mcx + h_nse <= 1.

    No shorting either exchange and no more futures than physical energy: a mix a treasury desk could
    actually hold. The feasible set is a triangle, so the exact optimum is the unconstrained solution if it
    lies inside, otherwise the best point on one of the three edges.
    """
    S0, x0 = S - S.mean(axis=0), x - x.mean()
    C, b = S0.T @ S0 / len(x), S0.T @ x0 / len(x)
    f = lambda h: h @ C @ h - 2 * b @ h
    cands = [np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    try:
        u = np.linalg.solve(C, b); cands.append(u)
    except np.linalg.LinAlgError:
        pass
    for a, d in ((np.zeros(2), np.array([1.0, 0.0])), (np.zeros(2), np.array([0.0, 1.0])),
                 (np.array([1.0, 0.0]), np.array([-1.0, 1.0]))):               # edges a + t d, t in [0, 1]
        den = d @ C @ d
        if den > 0:
            cands.append(a + np.clip((b - C @ a) @ d / den, 0.0, 1.0) * d)
    ok = [h for h in cands if (h >= -1e-12).all() and h.sum() <= 1 + 1e-12]
    return min(ok, key=f).clip(0.0, 1.0)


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
