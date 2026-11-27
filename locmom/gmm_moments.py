"""Localized-moments fit of a Gaussian mixture (+ optional uniform background).

The orbit model of the paper is a GMM with tied centres g_h x, equal weights and covariance
sigma^2 I. Here the centres, weights and (diagonal, in a local whitened frame) covariances are
free, and an optional uniform background component absorbs outliers:

    psi_j(Theta) = (1 - eps) sum_m w_m F(mu_m, diag(v_m); b_j, s_j) + eps c_j
    F(mu, diag(v); b, s) = prod_a sqrt(s^2 / (s^2 + v_a)) exp(-(b_a - mu_a)^2 / (2 (s^2 + v_a)))
    c_j = (1/Vol) int_box phi(y; b_j, s_j) dy          (exact, via normal CDFs)

Parameters: Theta = (alpha_{1..k-1}, mu (k x d), rho (k x d | k), beta),
w = softmax(0, alpha), v = exp(2 rho), eps = sigmoid(beta).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logsumexp, ndtr
from sklearn.cluster import KMeans

from .core import window_means_and_cov, weight_factor, width_ratio
from .lm import levenberg_marquardt


# ---------------------------------------------------------------------------
# Parameter packing
# ---------------------------------------------------------------------------

@dataclass
class Spec:
    k: int
    d: int
    cov: str = "full"          # "full" | "diag" | "spherical"
    background: bool = True

    @property
    def n_tri(self):
        return self.d * (self.d + 1) // 2

    @property
    def n_rho(self):
        return {"diag": self.k * self.d, "spherical": self.k, "full": self.k * self.n_tri}[self.cov]

    @property
    def p(self):
        return (self.k - 1) + self.k * self.d + self.n_rho + int(self.background)

    def pack(self, w, mu, var, eps=0.02):
        w = np.clip(np.asarray(w, float), 1e-8, None)
        w = w / w.sum()
        alpha = np.log(w[1:] / w[0])
        var = np.asarray(var, float)
        if var.ndim == 3:                       # full matrices given
            mats = var
            var = np.einsum("kaa->ka", var)
        else:
            mats = np.stack([np.diag(v) for v in var])
        if self.cov == "full":
            rho = np.stack([chol_to_params(np.linalg.cholesky(m + 1e-9 * np.eye(self.d))) for m in mats])
        elif self.cov == "diag":
            rho = 0.5 * np.log(np.clip(var, 1e-12, None))
        else:
            rho = 0.5 * np.log(np.clip(var.mean(1), 1e-12, None))
        parts = [alpha, np.asarray(mu, float).ravel(), rho.ravel()]
        if self.background:
            e = float(np.clip(eps, 1e-6, 0.9))
            parts.append([np.log(e / (1 - e))])
        return np.concatenate(parts)

    def unpack(self, th):
        k, d = self.k, self.d
        alpha = np.concatenate([[0.0], th[:k - 1]])
        log_w = alpha - logsumexp(alpha)
        o = k - 1
        mu = th[o:o + k * d].reshape(k, d)
        o += k * d
        rho = th[o:o + self.n_rho].reshape(k, -1)
        o += self.n_rho
        beta = th[o] if self.background else -np.inf
        return log_w, mu, rho, beta


def chol_to_params(L):
    """Lower-triangular L -> tril entries with log on the diagonal."""
    d = len(L)
    r, c = np.tril_indices(d)
    vals = L[r, c].copy()
    diag = r == c
    vals[diag] = np.log(np.clip(vals[diag], 1e-12, None))
    return vals


def params_to_chol(rho, d):
    """(k, d(d+1)/2) -> (k, d, d) lower-triangular with positive diagonal."""
    r, c = np.tril_indices(d)
    k = len(rho)
    L = np.zeros((k, d, d))
    vals = rho.copy()
    diag = r == c
    vals[:, diag] = np.exp(vals[:, diag])
    L[:, r, c] = vals
    return L


def local_covariances(spec, rho):
    d = spec.d
    if spec.cov == "full":
        L = params_to_chol(rho, d)
        return L @ L.transpose(0, 2, 1)
    v = np.broadcast_to(np.exp(2 * rho), (spec.k, d))
    return np.stack([np.diag(x) for x in v])


# ---------------------------------------------------------------------------
# Model means and analytic Jacobian
# ---------------------------------------------------------------------------

def background_log_c(centers, widths, lo, hi):
    """log c_j = log( (1/Vol) int_box phi(y; b_j, s_j) dy )."""
    s = widths[:, None]
    log_mass = np.log(np.clip(ndtr((hi - centers) / s) - ndtr((lo - centers) / s), 1e-300, None)).sum(1)
    d = centers.shape[1]
    return 0.5 * d * np.log(2 * np.pi) + d * np.log(widths) + log_mass - np.sum(np.log(hi - lo))


def psi_and_jac(th, spec: Spec, centers, widths, zeta, log_c=None, jac=True):
    """Scaled model means psi~ = e^{-zeta} psi (J,) and d psi~ / d Theta (J, p)."""
    log_w, mu, rho, beta = spec.unpack(th)
    k, d = spec.k, spec.d
    if spec.cov == "full":
        return _psi_and_jac_full(log_w, mu, rho, beta, spec, centers, widths, zeta, log_c, jac)
    v = np.exp(2 * rho)                                     # (k, d) or (k, 1)
    s2 = (widths ** 2)[:, None, None]                       # (J, 1, 1)
    tau2 = s2 + v[None]                                     # (J, k, d|1)
    diff = centers[:, None, :] - mu[None]                   # (J, k, d)
    if spec.cov == "diag":
        logF = 0.5 * np.log(s2 / tau2).sum(-1) - (diff ** 2 / (2 * tau2)).sum(-1)
    else:
        logF = 0.5 * d * np.log(s2[..., 0] / tau2[..., 0]) - (diff ** 2).sum(-1) / (2 * tau2[..., 0])
    if spec.background:
        eps = expit(beta)
        log1m = -np.logaddexp(0.0, beta)
    else:
        eps, log1m = 0.0, 0.0
    C = np.exp(np.clip(log1m + log_w[None, :] + logF - zeta, -745, 700))   # (J, k)
    psi_g = C.sum(1)
    cs = np.exp(np.clip(log_c - zeta, -745, 700)) if spec.background else 0.0
    psi = psi_g + eps * cs
    if not jac:
        return psi, None

    w = np.exp(log_w)
    d_alpha = C[:, 1:] - psi_g[:, None] * w[None, 1:]
    d_mu = (C[:, :, None] * diff / tau2).reshape(len(centers), k * d)
    rho_term = v[None] * (diff ** 2 - tau2) / tau2 ** 2 if spec.cov == "diag" else \
        v[None, :, 0] * ((diff ** 2).sum(-1) - d * tau2[..., 0]) / tau2[..., 0] ** 2
    d_rho = (C[:, :, None] * rho_term).reshape(len(centers), -1) if spec.cov == "diag" else C * rho_term
    cols = [d_alpha, d_mu, d_rho]
    if spec.background:
        cols.append((eps * (1 - eps) * cs - eps * psi_g)[:, None])
    return psi, np.hstack(cols)


def _psi_and_jac_full(log_w, mu, rho, beta, spec, centers, widths, zeta, log_c, jac):
    """Full covariances Sigma_m = L_m L_m^T:
    log F = d log s - 1/2 logdet(M) - 1/2 r^T M^{-1} r,  M = Sigma + s^2 I,  r = b - mu
    d logF/d mu = z = M^{-1} r,   d logF/d Sigma = G = (z z^T - M^{-1}) / 2,   d logF/d L = 2 G L."""
    k, d = spec.k, spec.d
    J = len(centers)
    L = params_to_chol(rho, d)                               # (k, d, d)
    Sig = L @ L.transpose(0, 2, 1)
    M = Sig[None] + (widths ** 2)[:, None, None, None] * np.eye(d)   # (J, k, d, d)
    Minv = np.linalg.inv(M)
    sign, logdet = np.linalg.slogdet(M)
    r = centers[:, None, :] - mu[None]                       # (J, k, d)
    z = np.einsum("jkab,jkb->jka", Minv, r)
    logF = d * np.log(widths)[:, None] - 0.5 * logdet - 0.5 * np.einsum("jka,jka->jk", r, z)
    if spec.background:
        eps, log1m = expit(beta), -np.logaddexp(0.0, beta)
    else:
        eps, log1m = 0.0, 0.0
    C = np.exp(np.clip(log1m + log_w[None, :] + logF - zeta, -745, 700))
    psi_g = C.sum(1)
    cs = np.exp(np.clip(log_c - zeta, -745, 700)) if spec.background else 0.0
    psi = psi_g + eps * cs
    if not jac:
        return psi, None
    w = np.exp(log_w)
    d_alpha = C[:, 1:] - psi_g[:, None] * w[None, 1:]
    d_mu = (C[:, :, None] * z).reshape(J, k * d)
    G = 0.5 * (z[..., :, None] * z[..., None, :] - Minv)
    dL = 2.0 * G @ L[None]                                   # (J, k, d, d)
    rr, cc = np.tril_indices(d)
    dvals = dL[..., rr, cc]                                  # (J, k, T)
    diag = rr == cc
    dvals[..., diag] *= L[:, rr[diag], cc[diag]][None]
    d_rho = (C[:, :, None] * dvals).reshape(J, -1)
    cols = [d_alpha, d_mu, d_rho]
    if spec.background:
        cols.append((eps * (1 - eps) * cs - eps * psi_g)[:, None])
    return psi, np.hstack(cols)


# ---------------------------------------------------------------------------
# Window placement in a local whitened frame
# ---------------------------------------------------------------------------

@dataclass
class LocalFrame:
    mean: np.ndarray
    Q: np.ndarray        # columns: principal axes
    scale: np.ndarray    # per-axis robust std

    def to_local(self, X):
        return ((X - self.mean) @ self.Q) / self.scale

    def mean_to_global(self, mu):
        return mu * self.scale @ self.Q.T + self.mean

    def cov_to_global(self, covs):
        Qs = self.Q * self.scale
        return Qs[None] @ covs @ Qs.T[None]


def make_frame(X_design: np.ndarray, whiten: bool = True) -> LocalFrame:
    mean = np.median(X_design, axis=0)
    if len(X_design) > X_design.shape[1] + 1:
        _, _, Vt = np.linalg.svd(X_design - X_design.mean(0), full_matrices=False)
        Q = Vt.T
    else:
        Q = np.eye(X_design.shape[1])
    Y = (X_design - mean) @ Q
    if whiten:
        mad = np.median(np.abs(Y - np.median(Y, 0)), 0) / 0.6745
        scale = np.maximum(mad, 1e-3 * max(float(mad.max()), 1e-12))
    else:
        scale = np.ones(X_design.shape[1])
    return LocalFrame(mean, Q, scale)


def density_core_mask(X, n_neighbors=5, factor=2.0):
    """Points whose k-NN distance is at most `factor` x the median k-NN distance."""
    from sklearn.neighbors import NearestNeighbors
    if len(X) <= n_neighbors + 1:
        return np.ones(len(X), bool)
    dist = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X).kneighbors(X)[0][:, -1]
    mask = dist <= factor * np.median(dist)
    return mask if mask.sum() > X.shape[1] + 2 else np.ones(len(X), bool)


def kmeanspp_indices(X, m, rng):
    m = min(m, len(X))
    idx = [int(rng.integers(len(X)))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, m):
        tot = d2.sum()
        j = int(rng.choice(len(X), p=d2 / tot)) if tot > 1e-12 else int(rng.integers(len(X)))
        idx.append(j)
        d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
    return np.array(idx)


# ---------------------------------------------------------------------------
# Fit one blob
# ---------------------------------------------------------------------------

@dataclass
class BlobFit:
    k: int
    weights: np.ndarray          # (k,) component weights, sum to 1 - eps
    eps: float                   # background fraction inside the blob
    means: np.ndarray            # (k, d) global frame
    covs: np.ndarray             # (k, d, d) global frame
    j_stat: float
    mmsc_bic: float
    candidates: list = field(default_factory=list)
    n_I: int = 0
    J: int = 0
    window_centers: np.ndarray = None    # (J, d) global frame
    window_widths: np.ndarray = None     # (J,) approximate isotropic widths in global units
    cov: str = "full"                    # covariance structure of the selected candidate
    fits: dict = field(default_factory=dict)   # k -> best candidate with that k (all params, global)


def fit_blob(X_design, X_I, max_k=3, cov="full", background=True, scales=(0.5, 1.0),
             n_centers=None, n_starts=6, reg_factor=1e-8, shrink=None, whiten=True,
             box=None, rng=None, select="mmsc_bic", min_k=1, init=None, sd_floor="auto",
             diag_fallback=False, early_stop=None) -> BlobFit:
    """Two-step localized-moments GMM on one blob, k chosen by Andrews-Lu MMSC-BIC.

    `cov` is "full" | "diag" | "spherical" or "auto" (= full and diag, chosen per k by MMSC-BIC:
    the same sketch, different parameter counts). With "full" and `diag_fallback`, a k >= 2 whose
    full-covariance model has too many parameters for the windows/data (J < p + 4 or n_I < 2p) is
    fitted with "diag" instead (used when a fixed total number of components must be reached).
    `diag_fallback="large"` enables this only when n_I >= 10 x the size of a full k=1 model.
    `early_stop=m`: stop increasing k after m consecutive k without a better criterion value. Every candidate k keeps its fitted parameters in
    `BlobFit.fits`, so a caller can pick a different k (e.g. to meet a total number of components).
    `init`: optional list of extra starts (weights, means, covs) in the global frame.
    `sd_floor`: component standard deviations (local whitened frame) are kept >= sd_floor x the
    smallest window width ("auto" = min(0.25, 0.02 d)). Structure much finer than the windows is
    weakly identified by the sketch, and without a floor fits in d ~ 10 collapse onto spikes at
    window centres; in low d the floor only costs accuracy, hence the scaling with d.
    """
    rng = np.random.default_rng(rng)
    d = X_design.shape[1]
    # Core design points: k-NN distance not much above the median. Outliers attached to the blob
    # must not drive the local frame or attract window centres (k-means++ favours far points).
    core = density_core_mask(X_design)
    frame = make_frame(X_design[core], whiten)
    Xd, Xi = frame.to_local(X_design), frame.to_local(X_I)
    Xd_core = Xd[core]
    n_I = len(Xi)

    cov_types = ("full", "diag") if cov == "auto" else (cov,)
    # Windows: k-means++ spread over the design points, several widths per centre. Enough windows
    # for the largest model the data can support (n_I >= 2p), not more.
    # Window count: ~20 d centres (capped at n_I / 10 so each window is well populated and V_hat
    # is estimable), but never fewer than a k <= 3 model needs. More windows than that mainly add
    # noise; fewer lose resolution (d=5 benchmark: 35 -> 100 centres per scale, ARI 0.86 -> 0.92).
    p_need = min(max(Spec(min(max_k, 3), d, c, background).p for c in cov_types), max(n_I // 2, 1))
    if n_centers is None:
        n_centers = max(min(20 * d, n_I // 10), int(np.ceil((p_need + 8) / len(scales))), 2 * d + 1)
    base = Xd_core[kmeanspp_indices(Xd_core, n_centers, rng)]
    s0 = width_ratio(d)          # whitened frame: unit spread per axis
    centers = np.vstack([base] * len(scales))
    widths = np.concatenate([np.full(len(base), s0 * m) for m in scales])
    J = len(centers)

    if box is None:
        lo = np.minimum(Xd.min(0), Xi.min(0))
        hi = np.maximum(Xd.max(0), Xi.max(0))
        pad = 0.05 * (hi - lo) + 1e-6
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = (frame.to_local(box[0]), frame.to_local(box[1]))
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    log_c = background_log_c(centers, widths, lo, hi) if background else None

    log_Z, zeta, V = window_means_and_cov(Xi, centers, widths)
    Zs = np.exp(log_Z - zeta)
    if shrink is None:
        shrink = min(1.0, J / max(n_I, 1))
    B2 = weight_factor(V, reg_factor=reg_factor, shrink=shrink)

    R_max = 10.0 * (1.0 + float(np.max(np.linalg.norm(centers, axis=1))))
    if sd_floor == "auto":
        sd_floor = min(0.25, 0.02 * d)
    rho_lo, rho_hi = np.log(max(0.01, sd_floor * float(widths.min()))), np.log(10.0)

    cands = []
    def fits_data(sp):
        return J >= sp.p + 4 and n_I >= 2 * sp.p

    # Fallback only for blobs large enough for a full-covariance k=1 fit and only for k >= 2:
    # on small blobs a misspecified diagonal fit is worse than the sample-covariance fallback.
    p_full1 = Spec(1, d, "full", background).p
    use_fb = diag_fallback is True or (diag_fallback == "large" and n_I >= 10 * p_full1)
    fallback = {"full": "diag"} if use_fb and fits_data(Spec(1, d, "full", background)) else {}

    plan = []
    for k in range(min_k, max_k + 1):
        for c in cov_types:
            if fits_data(Spec(k, d, c, background)):
                plan.append((k, c))
            elif cov != "auto" and k >= 2 and c in fallback and fits_data(Spec(k, d, fallback[c], background)):
                plan.append((k, fallback[c]))
    best_val, last_improved, prev_cv = np.inf, min_k, None
    for k, cv in plan:
        if prev_cv is not None and cv != prev_cv:
            last_improved = k - 1        # criterion jumps when the covariance model switches
        prev_cv = cv
        if early_stop is not None and k - last_improved > early_stop:
            break
        spec = Spec(k, d, cv, background)

        def feasible(th, spec=spec):
            _, mu, rho, beta = spec.unpack(th)
            if spec.k > 1 and np.any(np.abs(th[:spec.k - 1]) > 8):
                return False
            if np.any(np.linalg.norm(mu, axis=1) > R_max):
                return False
            if spec.cov == "full":
                ev = np.linalg.eigvalsh(local_covariances(spec, rho))
                if np.any(ev < np.exp(2 * rho_lo)) or np.any(ev > np.exp(2 * rho_hi)):
                    return False
            elif np.any(rho < rho_lo) or np.any(rho > rho_hi):
                return False
            return not (spec.background and not (-12 < beta < 3))

        def oracle(B, spec=spec):
            denom = max(float(np.linalg.norm(B @ Zs)), 1e-300)

            def fun(th):
                psi, Jac = psi_and_jac(th, spec, centers, widths, zeta, log_c)
                return B @ (Zs - psi) / denom, -(B @ Jac) / denom
            return fun

        v_lo, v_hi = np.exp(2 * rho_lo) * 1.05, np.exp(2 * rho_hi) * 0.95

        def project(var):
            """Clip start covariances into the feasible eigenvalue range."""
            var = np.asarray(var, float)
            if var.ndim == 2:
                var = np.stack([np.diag(v) for v in var])
            ev, U = np.linalg.eigh(0.5 * (var + var.transpose(0, 2, 1)))
            return np.einsum("kab,kb,kcb->kac", U, np.clip(ev, v_lo, v_hi), U)

        starts = []
        km = KMeans(k, n_init=3, random_state=int(rng.integers(1 << 31))).fit(Xd_core)
        var0 = np.array([np.cov(Xd_core[km.labels_ == m].T).reshape(d, d) + 1e-3 * np.eye(d)
                         if np.sum(km.labels_ == m) > d + 1 else np.eye(d) for m in range(k)])
        starts.append(spec.pack(np.bincount(km.labels_, minlength=k) + 1.0, km.cluster_centers_, project(var0)))
        for _ in range(n_starts - 1):
            mu0 = Xd_core[kmeanspp_indices(Xd_core, k, rng)] + 0.05 * rng.normal(size=(k, d))
            var0 = np.full((k, d), rng.uniform(0.15, 1.0)) / k ** (2.0 / d)
            starts.append(spec.pack(np.ones(k), mu0, project(var0)))
        A = (frame.Q / frame.scale).T
        for w0, m0, c0 in (init or []):
            if len(w0) == k:
                starts.append(spec.pack(w0, (np.asarray(m0) - frame.mean) @ A.T,
                                        project(A[None] @ np.asarray(c0) @ A.T[None])))
        starts = [s for s in starts if feasible(s)]
        if not starts:
            continue

        o1 = oracle(np.eye(J))
        runs = [levenberg_marquardt(s, o1, feasible) for s in starts]
        best1 = min(runs, key=lambda r: r.cost)
        res2 = levenberg_marquardt(best1.x, oracle(B2), feasible)

        psi2, _ = psi_and_jac(res2.x, spec, centers, widths, zeta, log_c, jac=False)
        j_stat = float(n_I * np.sum((B2 @ (Zs - psi2)) ** 2))
        cands.append(dict(k=k, cov=cv, spec=spec, theta=res2.x, theta1=best1.x, j_stat=j_stat,
                          costs1=[r.cost for r in runs],
                          mmsc_bic=j_stat - (J - spec.p) * np.log(n_I),
                          steps=(best1.n_steps, res2.n_steps)))
        if cands[-1][select] < best_val:
            best_val, last_improved = cands[-1][select], k

    if not cands:
        raise ValueError("blob too small for any k")

    def to_global(c):
        sp = c["spec"]
        log_w, mu, rho, beta = sp.unpack(c["theta"])
        eps = float(expit(beta)) if background else 0.0
        return dict(k=sp.k, cov=c["cov"], weights=(1 - eps) * np.exp(log_w), eps=eps,
                    means=frame.mean_to_global(mu), covs=frame.cov_to_global(local_covariances(sp, rho)),
                    j_stat=c["j_stat"], mmsc_bic=c["mmsc_bic"])

    fits = {}
    for c in cands:
        if c["k"] not in fits or c[select] < fits[c["k"]][select]:
            fits[c["k"]] = c
    fits = {k: to_global(c) for k, c in sorted(fits.items())}
    best = min(fits.values(), key=lambda f: f[select])
    return BlobFit(k=best["k"], weights=best["weights"], eps=best["eps"], means=best["means"],
                   covs=best["covs"], j_stat=best["j_stat"], mmsc_bic=best["mmsc_bic"],
                   candidates=[{kk: c[kk] for kk in ("k", "cov", "j_stat", "mmsc_bic", "steps", "costs1")}
                               for c in cands],
                   n_I=n_I, J=J, window_centers=frame.mean_to_global(centers),
                   window_widths=widths * float(np.exp(np.mean(np.log(frame.scale)))),
                   cov=best["cov"], fits=fits)


# ---------------------------------------------------------------------------
# Global joint refinement (all components, one sketch over all data)
# ---------------------------------------------------------------------------

@dataclass
class GlobalFit:
    weights: np.ndarray
    eps: float
    means: np.ndarray
    covs: np.ndarray
    j_stat: float
    J: int
    p: int
    steps: tuple


class GlobalSketch:
    """One sketch of all data on a global set of windows; fits any K-component model to it."""

    def __init__(self, X, centers_g, widths_g, background=True, v_sample=50_000, reg_factor=1e-8, rng=None):
        from .core import log_window_means, _sq_dists
        rng = np.random.default_rng(rng)
        X = np.asarray(X, float)
        self.n, self.d = X.shape
        S = X if self.n <= v_sample else X[rng.choice(self.n, v_sample, replace=False)]
        S0 = S[:5000]
        self.frame = make_frame(S0[density_core_mask(S0)], True)
        Xl = self.frame.to_local(X)
        self.centers = self.frame.to_local(centers_g)
        self.widths = np.asarray(widths_g, float) / float(np.exp(np.mean(np.log(self.frame.scale))))
        lo, hi = Xl.min(0), Xl.max(0)
        pad = 0.05 * (hi - lo) + 1e-6
        self.background = background
        self.log_c = background_log_c(self.centers, self.widths, lo - pad, hi + pad) if background else None
        log_Z = log_window_means(Xl, self.centers, self.widths)
        self.zeta = float(np.max(log_Z))
        self.Zs = np.exp(log_Z - self.zeta)
        Sl = self.frame.to_local(S)
        P = np.exp(-_sq_dists(Sl, self.centers) / (2 * self.widths[None] ** 2) - self.zeta)
        V = P.T @ P / len(Sl) - np.outer(P.mean(0), P.mean(0))
        self.B2 = weight_factor(0.5 * (V + V.T), reg_factor=reg_factor,
                                shrink=min(1.0, len(self.centers) / len(Sl)))
        self.J = len(self.centers)
        self.R_max = 10.0 * (1.0 + float(np.max(np.linalg.norm(self.centers, axis=1))))

    def _oracle(self, spec, B):
        denom = max(float(np.linalg.norm(B @ self.Zs)), 1e-300)

        def fun(th):
            psi, Jac = psi_and_jac(th, spec, self.centers, self.widths, self.zeta, self.log_c)
            return B @ (self.Zs - psi) / denom, -(B @ Jac) / denom
        return fun

    def _feasible(self, spec, ev_min=1e-8):
        def ok(th):
            _, mu, rho, beta = spec.unpack(th)
            if spec.k > 1 and np.any(np.abs(th[:spec.k - 1]) > 12):
                return False
            if np.any(np.linalg.norm(mu, axis=1) > self.R_max):
                return False
            ev = np.linalg.eigvalsh(local_covariances(spec, rho))
            if np.any(ev < ev_min) or np.any(ev > 1e4):
                return False
            return not (spec.background and not (-14 < beta < 3))
        return ok

    def fit(self, w0, mu0, cov0, eps0, identity_stage=False, ev_floor=0.1) -> GlobalFit:
        """Two-step fit from a warm start. Eigenvalues are kept >= ev_floor x the smallest initial
        eigenvalue (local frame): scales well below the window width are weakly identified."""
        K = len(w0)
        spec = Spec(K, self.d, "full", self.background)
        fr = self.frame
        A = (fr.Q / fr.scale).T                       # x_local = A (x - mean)
        mu_l = (np.asarray(mu0) - fr.mean) @ A.T
        cov_l = A[None] @ np.asarray(cov0) @ A.T[None]
        th0 = spec.pack(np.asarray(w0) / max(1e-12, 1 - eps0), mu_l, cov_l, eps=max(eps0, 1e-3))
        ev0 = float(np.linalg.eigvalsh(0.5 * (cov_l + cov_l.transpose(0, 2, 1))).min())
        feasible = self._feasible(spec, ev_min=max(1e-8, ev_floor * ev0))
        if not feasible(th0):
            raise ValueError("initial point infeasible")
        steps1 = 0
        if identity_stage:
            r1 = levenberg_marquardt(th0, self._oracle(spec, np.eye(self.J)), feasible)
            th0, steps1 = r1.x, r1.n_steps
        r2 = levenberg_marquardt(th0, self._oracle(spec, self.B2), feasible)
        psi2, _ = psi_and_jac(r2.x, spec, self.centers, self.widths, self.zeta, self.log_c, jac=False)
        j_stat = float(self.n * np.sum((self.B2 @ (self.Zs - psi2)) ** 2))
        log_w, mu, rho, beta = spec.unpack(r2.x)
        eps = float(expit(beta)) if self.background else 0.0
        return GlobalFit(weights=(1 - eps) * np.exp(log_w), eps=eps, means=fr.mean_to_global(mu),
                         covs=fr.cov_to_global(local_covariances(spec, rho)), j_stat=j_stat, J=self.J,
                         p=spec.p, steps=(steps1, r2.n_steps))

    def mmsc_bic(self, fit: GlobalFit) -> float:
        return fit.j_stat - (self.J - fit.p) * np.log(self.n)

    def backward_select(self, fit: GlobalFit, min_k=1, log=None):
        """Greedy removal of components while MMSC-BIC decreases (warm-started W2 refits)."""
        cur, cur_b = fit, self.mmsc_bic(fit)
        while len(cur.weights) > min_k:
            best, best_b = None, np.inf
            for m in range(len(cur.weights)):
                keep = np.arange(len(cur.weights)) != m
                try:
                    f = self.fit(cur.weights[keep], cur.means[keep], cur.covs[keep],
                                 min(0.5, cur.eps + cur.weights[m]))
                except (ValueError, np.linalg.LinAlgError):
                    continue
                b = self.mmsc_bic(f)
                if b < best_b:
                    best, best_b = f, b
            if log is not None:
                log.append((len(cur.weights), cur_b, best_b))
            if best is None or best_b >= cur_b:
                break
            cur, cur_b = best, best_b
        return cur


def refine_global(X, centers_g, widths_g, w0, mu0, cov0, eps0, background=True, select=True,
                  rng=None) -> GlobalFit:
    sk = GlobalSketch(X, centers_g, widths_g, background=background, rng=rng)
    fit = sk.fit(w0, mu0, cov0, eps0)
    return sk.backward_select(fit) if select else fit
