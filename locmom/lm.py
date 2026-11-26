"""Levenberg-Marquardt exactly as in section 5.3 of the paper.

Step:            (A + lam D) delta = -q,  A = H^T H, q = H^T r
Predicted gain:  Delta_pred = delta^T (lam D delta - q)
Scaling:         D_aa = max{m_a, 1e-12 max(max_b m_b, 1e-300)}, m_a = max A_aa seen so far
Accept:          finite cost, feasible, kappa = (|r|^2 - |r_new|^2) / Delta_pred > 0
                 lam <- lam * max(1/3, 1 - (2 kappa - 1)^3), nu <- 2
Reject:          lam <- lam * nu, nu <- 2 nu
Stop:            |H delta0|^2 <= 1e-12 max(|r|^2, 1e-300)  (linear model cannot improve)
                 |delta| <= 1e-10 (|x_new| + 1e-10)
                 200 accepted steps, or lam >= 1e20
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass
class LMResult:
    x: np.ndarray
    cost: float
    n_steps: int
    status: str
    history: list = field(default_factory=list)
    path: list = field(default_factory=list)


def levenberg_marquardt(
    x0: np.ndarray,
    residual_and_jac: Callable[[np.ndarray], tuple],
    is_feasible: Callable[[np.ndarray], bool] = lambda x: True,
    max_steps: int = 200,
    lam_init: float = 1e-3,
    lam_max: float = 1e20,
    keep_path: bool = False,
) -> LMResult:
    x = np.asarray(x0, float).copy()
    p = len(x)
    r, H = residual_and_jac(x)
    cost = float(r @ r)
    history, path = [cost], ([x.copy()] if keep_path else [])
    A, q = H.T @ H, H.T @ r
    m_diag = np.diag(A).copy()
    lam, nu, status = lam_init, 2.0, "max_steps"

    for _ in range(max_steps):
        # Largest decrease attainable by the linear model: |H delta0|^2 = q^T A^+ q.
        try:
            c = cho_factor(A, lower=True, check_finite=False)
            lin_dec = float(q @ cho_solve(c, q, check_finite=False))
        except np.linalg.LinAlgError:
            d0, *_ = np.linalg.lstsq(H, -r, rcond=None)
            lin_dec = float(np.sum((H @ d0) ** 2))
        if lin_dec <= 1e-12 * max(cost, 1e-300):
            status = "linear_tol"
            break

        D = np.maximum(m_diag, 1e-12 * max(float(m_diag.max()), 1e-300))
        accepted = False
        while lam < lam_max:
            lhs = A.copy()
            lhs.flat[:: p + 1] += lam * D
            try:
                delta = cho_solve(cho_factor(lhs, lower=True, check_finite=False), -q, check_finite=False)
            except np.linalg.LinAlgError:
                delta, *_ = np.linalg.lstsq(lhs, -q, rcond=None)
            pred = float(delta @ (lam * D * delta - q))
            x_new = x + delta
            if pred > 0 and np.all(np.isfinite(x_new)) and is_feasible(x_new):
                r_new, H_new = residual_and_jac(x_new)
                cost_new = float(r_new @ r_new)
                kappa = (cost - cost_new) / pred
                if np.isfinite(cost_new) and kappa > 0:
                    step = float(np.linalg.norm(delta))
                    x, r, H, cost = x_new, r_new, H_new, cost_new
                    A, q = H.T @ H, H.T @ r
                    m_diag = np.maximum(m_diag, np.diag(A))
                    lam *= max(1.0 / 3.0, 1.0 - (2.0 * kappa - 1.0) ** 3)
                    nu = 2.0
                    history.append(cost)
                    if keep_path:
                        path.append(x.copy())
                    accepted = True
                    if step <= 1e-10 * (float(np.linalg.norm(x)) + 1e-10):
                        return LMResult(x, cost, len(history) - 1, "step_tol", history, path)
                    break
            lam *= nu
            nu *= 2.0
        if not accepted:
            status = "lam_max"
            break

    return LMResult(x, cost, len(history) - 1, status, history, path)
