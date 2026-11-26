"""Core primitives of the method of localized moments.

Notation follows the paper "Восстановление орбиты методом локализованных моментов":

    phi(y; b, s) = exp(-||y - b||^2 / (2 s^2))                       (3)
    Z_j          = (1/n_I) sum_{i in I} phi(Y_i; b_j, s_j)            (4)
    F(m; b, s)   = A(s) exp(-||m - b||^2 / (2 tau(s)^2)),             (5)
                   tau^2 = sigma^2 + s^2,  A = (s^2 / tau^2)^{d/2}

All sums of exponentials are evaluated in log space (LSE, section 5.2).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Default window settings (section 5.1)
# ---------------------------------------------------------------------------

def H_d(u: float, d: int) -> float:
    """H_d(u) = d/2 log(1 + 1/(u^2 + 2u)) + d / ((1+u)(2+u))."""
    return 0.5 * d * np.log1p(1.0 / (u * u + 2.0 * u)) + d / ((1.0 + u) * (2.0 + u))


def width_ratio(d: int) -> float:
    """Return s / sigma = sqrt(u*) where H_d(u*) = 1 (unique root, H_d decreasing)."""
    hi = 1.0
    while H_d(hi, d) > 1.0:
        hi *= 2.0
    u_star = brentq(lambda u: H_d(u, d) - 1.0, 1e-12, hi, xtol=1e-14)
    return float(np.sqrt(u_star))


def default_num_windows(d: int) -> int:
    """J_def(d) = max{ min{ max{12, 4d}, 64 }, 2d + 1 }."""
    return int(max(min(max(12, 4 * d), 64), 2 * d + 1))


# ---------------------------------------------------------------------------
# Sample window means Z_j (eq. 4), streamed in blocks
# ---------------------------------------------------------------------------

def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    np.maximum(d2, 0.0, out=d2)
    return d2


def log_window_means(X: np.ndarray, centers: np.ndarray, widths: np.ndarray,
                     batch: int = 16384) -> np.ndarray:
    """log Z_j = LSE_i(-||Y_i - b_j||^2 / (2 s_j^2)) - log n_I, one pass over X."""
    X = np.asarray(X, float)
    widths = np.broadcast_to(np.asarray(widths, float), (len(centers),))
    inv = 0.5 / widths ** 2
    acc = np.full(len(centers), -np.inf)
    for start in range(0, len(X), batch):
        u = -_sq_dists(X[start:start + batch], centers) * inv[None, :]
        acc = np.logaddexp(acc, logsumexp(u, axis=0))
    return acc - np.log(len(X))


def window_means_and_cov(X: np.ndarray, centers: np.ndarray, widths: np.ndarray,
                         batch: int = 16384):
    """One pass: log Z and the empirical covariance of phi(Y), both scaled by zeta.

    Returns (log_Z, zeta, V_scaled) with V_scaled = e^{-2 zeta} Cov(phi_j(Y), phi_k(Y)),
    zeta = max_j log Z_j.  Used as V_hat for the two-step weight when no exact
    model-based formula is available.
    """
    log_Z = log_window_means(X, centers, widths, batch)
    zeta = float(np.max(log_Z))
    widths = np.broadcast_to(np.asarray(widths, float), (len(centers),))
    inv = 0.5 / widths ** 2
    J = len(centers)
    S = np.zeros((J, J))
    for start in range(0, len(X), batch):
        P = np.exp(-_sq_dists(X[start:start + batch], centers) * inv[None, :] - zeta)
        S += P.T @ P
    n = len(X)
    Zs = np.exp(log_Z - zeta)
    V = S / n - np.outer(Zs, Zs)
    return log_Z, zeta, 0.5 * (V + V.T)


# ---------------------------------------------------------------------------
# Product of two windows (used by the exact two-step covariance)
# ---------------------------------------------------------------------------

def product_windows(centers: np.ndarray, widths: np.ndarray):
    """phi(y; b_j, s_j) phi(y; b_k, s_k) = eta_jk phi(y; b_jk, s_jk).

    s_jk^2 = s_j^2 s_k^2 / (s_j^2 + s_k^2),  b_jk = (s_k^2 b_j + s_j^2 b_k)/(s_j^2 + s_k^2),
    log eta_jk = -||b_j - b_k||^2 / (2 (s_j^2 + s_k^2)).
    Returns (b_jk (J,J,d), s_jk (J,J), log_eta (J,J)).
    """
    s2 = np.asarray(widths, float) ** 2
    ssum = s2[:, None] + s2[None, :]
    s_jk = np.sqrt(s2[:, None] * s2[None, :] / ssum)
    b_jk = (s2[None, :, None] * centers[:, None, :] + s2[:, None, None] * centers[None, :, :]) / ssum[:, :, None]
    log_eta = -_sq_dists(centers, centers) / (2.0 * ssum)
    return b_jk, s_jk, log_eta


# ---------------------------------------------------------------------------
# Weight matrix: B with B^T B = (V + eps I)^{-1}  (section 6.4: eps = 1e-8 tr(V)/J)
# ---------------------------------------------------------------------------

def weight_factor(V: np.ndarray, reg_factor: float = 1e-8, shrink: float = 0.0) -> np.ndarray:
    """Return B such that B^T B = (V_reg)^{-1}.

    V_reg = (1 - shrink) V + shrink diag(V) + eps I, eps = reg_factor * tr(V) / J.
    shrink > 0 is an optional Ledoit-Wolf-style stabiliser for small samples.
    """
    J = len(V)
    V = 0.5 * (V + V.T)
    if shrink > 0:
        V = (1.0 - shrink) * V + shrink * np.diag(np.diag(V))
    eps = max(reg_factor * float(np.trace(V)) / J, 1e-300)
    V_reg = V + eps * np.eye(J)
    try:
        L, _ = cho_factor(V_reg, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(V)
        V_reg = (U * np.maximum(w, eps)) @ U.T
        L, _ = cho_factor(V_reg, lower=True, check_finite=False)
    L = np.tril(L)
    return solve_triangular(L, np.eye(J), lower=True, check_finite=False)
