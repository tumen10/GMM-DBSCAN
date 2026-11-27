"""Baselines: EM, EM + uniform noise component, HDBSCAN -> EM, TCLUST (trimmed, Python re-implementation)."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture


def bounding_box(X, pad=0.1):
    lo, hi = X.min(0), X.max(0)
    r = np.maximum(hi - lo, 1e-9)
    return lo - pad * r, hi + pad * r


def gaussian_logpdf(X, mean, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(d))
    z = np.linalg.solve(L, (X - mean).T)
    return -0.5 * (z * z).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


# ---------------------------------------------------------------------------
# EM with a uniform background component (Banfield-Raftery / mclust "noise" style)
# ---------------------------------------------------------------------------

class NoiseEM:
    def __init__(self, n_components, n_init=5, max_iter=300, tol=1e-6, reg_covar=1e-6,
                 noise_init=0.05, random_state=0):
        self.k = n_components
        self.n_init, self.max_iter, self.tol = n_init, max_iter, tol
        self.reg_covar, self.noise_init = reg_covar, noise_init
        self.random_state = random_state

    def _run(self, X, w, mu, C, pi0, log_u):
        n, d = X.shape
        prev = -np.inf
        for it in range(1, self.max_iter + 1):
            lj = np.column_stack([np.log(np.maximum(w, 1e-300)) + np.stack(
                [gaussian_logpdf(X, mu[m], C[m]) for m in range(self.k)], 1),
                np.full(n, np.log(max(pi0, 1e-300)) + log_u)])
            ll = logsumexp(lj, axis=1)
            R = np.exp(lj - ll[:, None])
            Nk = R.sum(0) + 1e-12
            w, pi0 = Nk[:-1] / n, Nk[-1] / n
            mu = (R[:, :-1].T @ X) / Nk[:-1, None]
            for m in range(self.k):
                D = X - mu[m]
                C[m] = (R[:, m, None] * D).T @ D / Nk[m] + self.reg_covar * np.eye(d)
            cur = float(ll.mean())
            if cur - prev < self.tol * max(1.0, abs(cur)):
                break
            prev = cur
        return w, mu, C, pi0, cur, it

    def fit(self, X, init=None):
        X = np.asarray(X, float)
        n, d = X.shape
        lo, hi = bounding_box(X)
        self.box_ = (lo, hi)
        log_u = -np.sum(np.log(hi - lo))
        rng = np.random.default_rng(self.random_state)
        inits = []
        if init is not None:
            w, mu, C, pi0 = init
            inits.append((np.array(w, float), np.array(mu, float), np.array(C, float), float(pi0)))
        else:
            for _ in range(self.n_init):
                km = KMeans(self.k, n_init=1, random_state=int(rng.integers(1 << 31))).fit(X)
                C = np.stack([np.cov(X[km.labels_ == m].T).reshape(d, d) + self.reg_covar * np.eye(d)
                              if np.sum(km.labels_ == m) > d else np.eye(d) for m in range(self.k)])
                w = np.bincount(km.labels_, minlength=self.k) / n
                inits.append(((1 - self.noise_init) * w, km.cluster_centers_.copy(), C, self.noise_init))
        best = None
        for w, mu, C, pi0 in inits:
            out = self._run(X, w.copy(), mu.copy(), C.copy(), pi0, log_u)
            if best is None or out[4] > best[4]:
                best = out
        self.weights_, self.means_, self.covariances_, self.noise_weight_, self.loglik_, self.n_iter_ = best
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        lj = np.column_stack([np.log(np.maximum(self.weights_, 1e-300)) + np.stack(
            [gaussian_logpdf(X, self.means_[m], self.covariances_[m]) for m in range(self.k)], 1),
            np.full(len(X), np.log(max(self.noise_weight_, 1e-300)) - np.sum(np.log(self.box_[1] - self.box_[0])))])
        lab = np.argmax(lj, 1)
        lab[lab == self.k] = -1
        return lab


# ---------------------------------------------------------------------------
# TCLUST (Garcia-Escudero et al. 2008), simplified re-implementation:
# trimmed classification likelihood, concentration steps, eigenvalue-ratio constraint by clipping.
# The R package `tclust` uses an exact constrained optimum; this is an approximation of it.
# ---------------------------------------------------------------------------

class TCLUST:
    def __init__(self, n_components, alpha=0.05, restr_fact=12.0, n_init=20, max_iter=50, random_state=0):
        self.k, self.alpha, self.c = n_components, alpha, restr_fact
        self.n_init, self.max_iter, self.random_state = n_init, max_iter, random_state

    def _constrain(self, C):
        ev, U = np.linalg.eigh(C)
        top = ev.max()
        ev = np.clip(ev, top / self.c, None)
        return np.einsum("kab,kb,kcb->kac", U, ev, U)

    def fit(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        h = int(np.floor(n * (1 - self.alpha)))
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            idx = rng.choice(n, self.k * (d + 1), replace=False).reshape(self.k, d + 1)
            mu = X[idx].mean(1)
            C = self._constrain(np.stack([np.cov(X[i].T).reshape(d, d) + 1e-3 * np.eye(d) for i in idx]))
            w = np.full(self.k, 1.0 / self.k)
            for _ in range(self.max_iter):
                D = np.stack([np.log(w[m]) + gaussian_logpdf(X, mu[m], C[m]) for m in range(self.k)], 1)
                lab = D.argmax(1)
                best_d = D.max(1)
                keep = np.argsort(-best_d)[:h]
                lab_t = np.full(n, -1)
                lab_t[keep] = lab[keep]
                new_mu, new_C, new_w = mu.copy(), C.copy(), w.copy()
                for m in range(self.k):
                    P = X[lab_t == m]
                    if len(P) > d:
                        new_mu[m], new_C[m], new_w[m] = P.mean(0), np.cov(P.T).reshape(d, d), len(P) / h
                new_C = self._constrain(new_C + 1e-9 * np.eye(d))
                if np.allclose(new_mu, mu) and np.allclose(new_C, C):
                    break
                mu, C, w = new_mu, new_C, new_w
            obj = float(best_d[keep].sum())
            if best is None or obj > best[0]:
                best = (obj, mu, C, w, lab_t)
        _, self.means_, self.covariances_, self.weights_, self.labels_ = best
        return self


# ---------------------------------------------------------------------------
# Uniform runner interface: each returns (labels with -1 = outlier, means, k_used)
# ---------------------------------------------------------------------------

def run_em(X, k, seed=0):
    gm = GaussianMixture(k, covariance_type="full", n_init=10, random_state=seed).fit(X)
    return gm.predict(X), gm.means_, k


def run_em_bic(X, k=None, seed=0, k_max=12, n_init=5):
    """EM (full covariance) with k in 1..k_max chosen by BIC; the true k is not used.
    Stops after two consecutive k without a BIC improvement."""
    best, best_bic, last = None, np.inf, 0
    for kk in range(1, k_max + 1):
        if kk - last > 2:
            break
        gm = GaussianMixture(kk, covariance_type="full", n_init=n_init, random_state=seed).fit(X)
        b = gm.bic(X)
        if b < best_bic:
            best, best_bic, last = gm, b, kk
    return best.predict(X), best.means_, best.n_components


def run_noise_em(X, k, seed=0):
    m = NoiseEM(k, n_init=5, random_state=seed).fit(X)
    return m.predict(X), m.means_, k


def run_hdbscan(X, k=None, seed=0, min_cluster_size=None):
    mcs = min_cluster_size or max(10, int(0.02 * min(len(X), 3000)))
    lab = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(X)
    ids = [b for b in np.unique(lab) if b != -1]
    means = np.array([X[lab == b].mean(0) for b in ids]) if ids else X.mean(0, keepdims=True)
    return lab, means, len(ids)


def run_hdbscan_em(X, k, seed=0, min_cluster_size=None):
    lab, _, _ = run_hdbscan(X, seed=seed, min_cluster_size=min_cluster_size)
    clean = lab != -1
    if clean.sum() < 2 * k:
        clean[:] = True
    gm = GaussianMixture(k, covariance_type="full", n_init=10, random_state=seed).fit(X[clean])
    out = np.full(len(X), -1)
    out[clean] = gm.predict(X[clean])
    return out, gm.means_, k


def run_tclust(X, k, seed=0, alpha=0.05):
    m = TCLUST(k, alpha=alpha, random_state=seed).fit(X)
    return m.labels_, m.means_, k


# ---------------------------------------------------------------------------
# Compressive GMM (Keriven et al. 2016, CL-OMPR) via the `pycle` toolbox
# ---------------------------------------------------------------------------

def run_compressive_gmm(X, k, seed=0, m_factor=10, n_rep=3):
    """Random-Fourier sketch of size m = m_factor * k * 2d, decoded by CL-OMPR (diagonal covariances).

    Data are standardised first (pycle assumes roughly unit-scale data); means are mapped back.
    Labels come from the fitted GMM posterior; there is no outlier class.
    """
    import pycle.sketching as sk
    from pycle.compressive_learning import CLOMP_dGMM

    np.random.seed(seed)                     # pycle draws with the global numpy RNG
    mu0, sd0 = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mu0) / sd0
    n, d = Xs.shape
    m = m_factor * k * 2 * d
    Sigma = sk.estimate_Sigma(Xs, m0=min(m, 500), n0=min(n, 5000), verbose=0)
    Phi = sk.SimpleFeatureMap("ComplexExponential", sk.drawFrequencies("AR", d, m, Sigma))
    z = sk.computeSketch(Xs, Phi)
    bounds = np.array([Xs.min(0), Xs.max(0)])
    solver = CLOMP_dGMM(Phi, k, bounds, z)
    solver.fit_several_times(n_rep)
    w, mus, Sig = solver.get_GMM()
    lp = np.stack([np.log(max(w[j], 1e-300)) + gaussian_logpdf(Xs, mus[j], Sig[j] + 1e-9 * np.eye(d))
                   for j in range(len(w))], 1)
    return lp.argmax(1), mus * sd0 + mu0, len(w)
