"""Orbit recovery by localized moments (paper sections 1-6).

Model:  Y_i = G_i theta + sigma xi_i,  G_i ~ Haar on a compact group G subset O(d).
A group is given as nodes g_l (L, d, d) with positive weights w_l summing to 1:
a finite group (w_l = 1/M, eq. 7) or a quadrature rule for a continuous group (eq. 8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, i0e

from .core import (default_num_windows, log_window_means, product_windows,
                   weight_factor, width_ratio)
from .lm import LMResult, levenberg_marquardt


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------

@dataclass
class GroupAction:
    mats: np.ndarray      # (L, d, d), orthogonal
    weights: np.ndarray   # (L,), positive, sum 1

    @property
    def d(self) -> int:
        return self.mats.shape[1]

    def sample(self, n: int, rng) -> np.ndarray:
        """Indices of n Haar-distributed elements (finite group / equal-weight rule)."""
        return rng.choice(len(self.mats), size=n, p=self.weights)


def cyclic_shift_group(d: int) -> GroupAction:
    """{S^0, ..., S^{d-1}}, S x = (x_d, x_1, ..., x_{d-1})  (section 6)."""
    S = np.roll(np.eye(d), 1, axis=0)
    mats = np.stack([np.linalg.matrix_power(S, h) for h in range(d)])
    return GroupAction(mats, np.full(d, 1.0 / d))


def rot2(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def plane_rotation_group(M: int) -> GroupAction:
    """Finite group of M planar rotations, or the N-node trapezoidal rule for SO(2) (eq. 9)."""
    mats = np.stack([rot2(2 * np.pi * h / M) for h in range(M)])
    return GroupAction(mats, np.full(M, 1.0 / M))


def so2_block_action(N: int, freqs, d0: int = 0) -> GroupAction:
    """rho(alpha) = diag(I_{d0}, R(k_1 alpha), ..., R(k_L alpha)), N-node trapezoid."""
    d = d0 + 2 * len(freqs)
    mats = np.zeros((N, d, d))
    for l in range(N):
        a = 2 * np.pi * l / N
        mats[l, :d0, :d0] = np.eye(d0)
        for i, k in enumerate(freqs):
            o = d0 + 2 * i
            mats[l, o:o + 2, o:o + 2] = rot2(k * a)
    return GroupAction(mats, np.full(N, 1.0 / N))


def orbit_distance(x: np.ndarray, theta: np.ndarray, group: GroupAction) -> float:
    """d_G([x], [theta]) = min_g ||x - g theta||  (eq. 2), over the group's nodes."""
    return float(np.min(np.linalg.norm(group.mats @ theta - x[None, :], axis=1)))


def align(x: np.ndarray, theta: np.ndarray, group: GroupAction) -> np.ndarray:
    h = int(np.argmin(np.linalg.norm(group.mats @ x - theta[None, :], axis=1)))
    return group.mats[h] @ x


# ---------------------------------------------------------------------------
# Model means psi_j(x) and their gradients (eqs. 5-8, 12-13, section 5.2)
# ---------------------------------------------------------------------------

def log_A_tau2(widths: np.ndarray, sigma: float, d: int):
    s2 = np.asarray(widths, float) ** 2
    tau2 = s2 + sigma ** 2
    return 0.5 * d * np.log(s2 / tau2), tau2


def log_F(m: np.ndarray, center: np.ndarray, width: float, sigma: float) -> float:
    """log F(m; b, s) for one point and one window (eq. 5)."""
    d = len(m)
    logA, tau2 = log_A_tau2(np.array([width]), sigma, d)
    return float(logA[0] - np.sum((m - center) ** 2) / (2 * tau2[0]))


def orbit_log_psi(x, centers, widths, sigma, group: GroupAction, with_grad=True):
    """log psi_j(x) and grad_x log psi_j(x) for all windows.

    e_jl = log w_l - ||g_l x - b_j||^2 / (2 tau_j^2),  log psi_j = log A_j + LSE_l e_jl,
    grad log psi_j = (1/tau_j^2) sum_l p_jl (g_l^T b_j - x),  p_jl = softmax_l(e_jl).
    """
    d = len(x)
    widths = np.broadcast_to(np.asarray(widths, float), (len(centers),))
    logA, tau2 = log_A_tau2(widths, sigma, d)
    gx = group.mats @ x                                       # (L, d)
    diff = gx[None, :, :] - centers[:, None, :]               # (J, L, d)
    e = np.log(group.weights)[None, :] - (diff ** 2).sum(-1) / (2 * tau2[:, None])
    L = logsumexp(e, axis=1)
    log_psi = logA + L
    if not with_grad:
        return log_psi
    p = np.exp(e - L[:, None])                                # (J, L)
    gtb = np.einsum("lad,jd->jla", group.mats.transpose(0, 2, 1), centers)  # g_l^T b_j
    grad = np.einsum("jl,jla->ja", p, gtb) - x[None, :]
    return log_psi, grad / tau2[:, None]


def plane_rotation_log_psi_exact(r, centers, widths, sigma):
    """Exact SO(2) mean for d = 2 (eq. 10) in log form (section 5.2):
    log psi_j = log A_j - (r - a_j)^2 / (2 tau_j^2) + log(e^{-t} I_0(t)),  t = r a_j / tau_j^2."""
    logA, tau2 = log_A_tau2(widths, sigma, 2)
    a = np.linalg.norm(centers, axis=1)
    t = r * a / tau2
    return logA - (r - a) ** 2 / (2 * tau2) + np.log(i0e(t))


def exact_model_cov_scaled(x, centers, widths, sigma, group, zeta):
    """e^{-2 zeta} V_jk(x),  V_jk = eta_jk psi(x; b_jk, s_jk) - psi_j(x) psi_k(x)   (section 6.4)."""
    J, d = centers.shape
    b_jk, s_jk, log_eta = product_windows(centers, widths)
    log_u = orbit_log_psi(x, b_jk.reshape(-1, d), s_jk.ravel(), sigma, group, with_grad=False).reshape(J, J)
    psi_s = np.exp(orbit_log_psi(x, centers, widths, sigma, group, with_grad=False) - zeta)
    V = np.exp(np.clip(log_eta + log_u - 2 * zeta, -745, 700)) - np.outer(psi_s, psi_s)
    return 0.5 * (V + V.T)


# ---------------------------------------------------------------------------
# Fitting procedure (section 5)
# ---------------------------------------------------------------------------

@dataclass
class OrbitFit:
    x1: np.ndarray
    x2: np.ndarray | None
    step1: LMResult
    step2: LMResult | None
    centers: np.ndarray
    widths: np.ndarray
    log_Z: np.ndarray
    zeta: float
    r_hat: float
    all_starts: list


def default_starts(Y: np.ndarray, sigma: float, K: int, rng) -> tuple[np.ndarray, float]:
    """r_hat^2 = max{ mean ||Y_i||^2 - d sigma^2, 0.01 sigma^2 },  x0 = r_hat v/||v||  (eq. 14)."""
    d = Y.shape[1]
    r_hat = float(np.sqrt(max(np.mean(np.sum(Y ** 2, 1)) - d * sigma ** 2, 0.01 * sigma ** 2)))
    V = rng.normal(size=(K, d))
    return r_hat * V / np.linalg.norm(V, axis=1, keepdims=True), r_hat


def fit_orbit(Y, sigma, group: GroupAction, centers=None, widths=None, n_starts=10,
              two_step=True, reg_factor=1e-8, rng=None, starts=None, keep_path=False) -> OrbitFit:
    rng = np.random.default_rng(rng)
    Y = np.asarray(Y, float)
    n, d = Y.shape

    # 1. Window centers: given, or J_def random observations held out from I.
    if centers is None:
        J = default_num_windows(d)
        if J >= n:
            raise ValueError("J_def(d) >= n: pass centers explicitly")
        idx = rng.choice(n, size=J, replace=False)
        centers = Y[idx]
        Y_I = np.delete(Y, idx, axis=0)
    else:
        centers = np.asarray(centers, float)
        Y_I = Y
    J = len(centers)

    # 2. Widths: given, or s = sigma sqrt(u*) with H_d(u*) = 1.
    if widths is None:
        widths = np.full(J, sigma * width_ratio(d))
    widths = np.broadcast_to(np.asarray(widths, float), (J,)).copy()

    # 3. Sample means once.
    log_Z = log_window_means(Y_I, centers, widths)
    zeta = float(np.max(log_Z))
    Zs = np.exp(log_Z - zeta)

    # 4. Starting points.
    x0s, r_hat = default_starts(Y_I, sigma, n_starts, rng)
    if starts is not None:
        x0s = np.asarray(starts, float)
    _, tau2 = log_A_tau2(widths, sigma, d)
    R_max = 10.0 * (r_hat + float(np.max(np.linalg.norm(centers, axis=1))) + float(np.sqrt(tau2.max())))
    feasible = lambda x: float(np.linalg.norm(x)) <= R_max

    def oracle(B):
        denom = max(float(np.linalg.norm(B @ Zs)), 1e-300)

        def fun(x):
            log_psi, g = orbit_log_psi(x, centers, widths, sigma, group)
            psi_s = np.exp(log_psi - zeta)
            r = B @ (Zs - psi_s) / denom
            H = -(B @ (psi_s[:, None] * g)) / denom
            return r, H
        return fun

    I_J = np.eye(J)
    results = [levenberg_marquardt(x0, oracle(I_J), feasible, keep_path=keep_path) for x0 in x0s]
    best1 = min(results, key=lambda r: r.cost)
    x1 = best1.x

    best2, x2 = None, None
    if two_step:
        V = exact_model_cov_scaled(x1, centers, widths, sigma, group, zeta)
        B2 = weight_factor(V, reg_factor=reg_factor)
        best2 = levenberg_marquardt(x1, oracle(B2), feasible, keep_path=keep_path)
        x2 = best2.x
    return OrbitFit(x1, x2, best1, best2, centers, widths, log_Z, zeta, r_hat, results)
