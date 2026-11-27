"""Data generators, metrics and the method registry shared by benchmark scripts."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import special_ortho_group
from sklearn.metrics import adjusted_rand_score, f1_score

from locmom.baselines import (run_compressive_gmm, run_em, run_em_bic, run_hdbscan, run_hdbscan_em,
                              run_noise_em, run_tclust)
from locmom.pipeline import LocalizedMomentsClustering


def make_mixture(n=5000, k=4, d=2, eps=0.05, overlap_pairs=1, sep=9.0, seed=0):
    """Anisotropic multi-density GMM + eps uniform outliers.

    `overlap_pairs` pairs of components are placed ~2.2 average sds apart, so a density-based
    method tends to merge each pair into one blob. Labels: component index, -1 = outlier.
    """
    rng = np.random.default_rng(seed)
    n_base = k - overlap_pairs
    base = rng.uniform(-sep, sep, size=(n_base, d))
    for _ in range(200):                       # spread base centres apart
        dmin = min(np.linalg.norm(base[i] - base[j]) for i in range(n_base) for j in range(i))
        if n_base < 2 or dmin > sep * 0.8:
            break
        base = rng.uniform(-sep, sep, size=(n_base, d))
    covs, means = [], []
    for i in range(k):
        Q = special_ortho_group.rvs(d, random_state=rng) if d > 1 else np.eye(1)
        sc = rng.uniform(0.4, 1.3, d) * rng.choice([0.6, 1.0, 1.4])
        covs.append(Q @ np.diag(sc ** 2) @ Q.T)
    for i in range(n_base):
        means.append(base[i])
    for p in range(overlap_pairs):
        a = means[p]
        direction = rng.normal(size=d)
        direction /= np.linalg.norm(direction)
        s = np.sqrt(np.trace(covs[p]) / d + np.trace(covs[n_base + p]) / d)
        means.append(a + 2.2 * s * direction)
    means = np.array(means)
    w = rng.dirichlet(np.full(k, 5.0))
    n_in = int(round(n * (1 - eps)))
    comp = rng.choice(k, n_in, p=w)
    chol = np.linalg.cholesky(np.array(covs))
    X_in = means[comp] + np.einsum("nab,nb->na", chol[comp], rng.normal(size=(n_in, d)))
    lo, hi = means.min(0) - 6, means.max(0) + 6
    X_out = rng.uniform(lo, hi, size=(n - n_in, d))
    X = np.vstack([X_in, X_out])
    y = np.concatenate([comp, np.full(n - n_in, -1)])
    perm = rng.permutation(n)
    return X[perm], y[perm], means, np.array(covs)


def matched_mean_error(true_means, est_means):
    """Hungarian-matched mean L2 error over min(k_true, k_est) pairs."""
    C = np.linalg.norm(true_means[:, None] - est_means[None], axis=-1)
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def evaluate(y, lab, true_means, est_means, k_est, seconds):
    inl = y != -1
    return dict(
        ARI_all=adjusted_rand_score(y, lab),
        ARI_in=adjusted_rand_score(y[inl], lab[inl]),
        out_F1=f1_score(y == -1, lab == -1, zero_division=0.0) if np.any(y == -1) else np.nan,
        mean_err=matched_mean_error(true_means, est_means),
        k=k_est, time=seconds)


def run_locmom(X, k, seed=0, em_polish=False, **kw):
    m = LocalizedMomentsClustering(em_polish=em_polish, random_state=seed, **kw).fit(X)
    return m.predict(X), m.means_, m.n_components_


METHODS = {
    "EM (oracle k)": run_em,
    "EM+BIC (auto k<=12)": run_em_bic,
    "NoiseEM (oracle k)": run_noise_em,
    "TCLUST a=.1 (oracle k)": lambda X, k, seed=0: run_tclust(X, k, seed, alpha=0.1),
    "CompressiveGMM/pycle (oracle k)": run_compressive_gmm,
    "HDBSCAN": run_hdbscan,
    "HDBSCAN+EM (oracle k)": run_hdbscan_em,
    "LocMom (auto k)": run_locmom,
    "LocMom (auto k<=12)": lambda X, k, seed=0: run_locmom(X, k, seed, max_components=12),
    "LocMom (oracle k)": lambda X, k, seed=0: run_locmom(X, k, seed, n_components=k),
    "LocMom+EM (auto k)": lambda X, k, seed=0: run_locmom(X, k, seed, em_polish=True),
    "LocMom+EM (auto k<=12)": lambda X, k, seed=0: run_locmom(X, k, seed, em_polish=True, max_components=12),
    "LocMom+EM (oracle k)": lambda X, k, seed=0: run_locmom(X, k, seed, em_polish=True, n_components=k),
}
# "LocMom+global" (global_refine=True) is a documented negative result and no longer run by default.


def timed(fn, X, k, seed):
    t0 = time.perf_counter()
    lab, means, k_est = fn(X, k, seed=seed)
    return lab, means, k_est, time.perf_counter() - t0
