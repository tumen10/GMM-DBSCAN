"""HDBSCAN -> per-blob two-step localized moments (+ uniform background) -> optional EM polish.

Stage 1  Density partition. HDBSCAN on a subsample of at most `hdbscan_cap` points; the rest
         are attached to the label of their nearest subsample point if they lie within that
         point's core distance, otherwise marked as noise. Cost O(cap log cap + n log cap).
Stage 2  Per blob: held-out design split (window centres, local frame, starts) and a single
         streaming pass over the remaining points to get Z and V_hat; k chosen by MMSC-BIC.
Stage 3  Optional: EM with a uniform noise component, warm-started from stage 2.

The final model is a mixture of Gaussians plus one uniform component on the data's bounding box,
so predictions, outlier flags and log-likelihoods are all available.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import HDBSCAN
from sklearn.neighbors import NearestNeighbors

from .baselines import NoiseEM, gaussian_logpdf, bounding_box
from .gmm_moments import fit_blob


class LocalizedMomentsClustering:
    def __init__(self, min_cluster_size=None, max_k_per_blob=3, cov="full", background=True,
                 hdbscan_cap=3000, n_starts=6, scales=(0.5, 1.0), em_polish=False,
                 select="mmsc_bic", attach_noise=True, global_refine=False, n_components=None,
                 max_components=None, random_state=0):
        """n_components: if given, the total number of Gaussian components is fixed and allocated
        across HDBSCAN blobs by minimising the summed per-blob MMSC-BIC (dynamic programming);
        otherwise every blob chooses its own k in 1..max_k_per_blob.
        max_components: if given (and n_components is not), the per-blob cap is replaced by a cap on
        the total, sum k <= max_components, again allocated by dynamic programming; large blobs may
        then use diagonal covariances for k beyond what a full-covariance moment fit supports."""
        self.n_components = n_components
        self.max_components = max_components
        self.min_cluster_size = min_cluster_size
        self.max_k_per_blob = max_k_per_blob
        self.cov = cov
        self.background = background
        self.hdbscan_cap = hdbscan_cap
        self.n_starts = n_starts
        self.scales = scales
        self.em_polish = em_polish
        self.select = select
        self.attach_noise = attach_noise
        self.global_refine = global_refine
        self.random_state = random_state

    # -- stage 1 -----------------------------------------------------------
    def _partition(self, X, rng):
        n = len(X)
        S = np.arange(n) if n <= self.hdbscan_cap else rng.choice(n, self.hdbscan_cap, replace=False)
        mcs = self.min_cluster_size or max(10, int(0.02 * len(S)))
        lab_S = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(X[S])
        if len(S) == n:
            return lab_S
        labels = np.full(n, -1)
        labels[S] = lab_S
        nn = NearestNeighbors(n_neighbors=min(mcs, len(S) - 1) + 1).fit(X[S])
        core = nn.kneighbors(X[S])[0][:, -1]
        rest = np.setdiff1d(np.arange(n), S)
        dist, idx = nn.kneighbors(X[rest], n_neighbors=1)
        near = idx[:, 0]
        ok = dist[:, 0] <= core[near]
        labels[rest] = np.where(ok, lab_S[near], -1)
        return labels

    def fit(self, X):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        n, d = X.shape
        t0 = time.perf_counter()
        labels = self._partition(X, rng)
        t_part = time.perf_counter() - t0

        blobs = [b for b in np.unique(labels) if b != -1]
        if not blobs:
            labels[:] = 0
            blobs = [0]
        self.partition_labels_ = labels.copy()
        if self.attach_noise and np.any(labels == -1):
            # HDBSCAN is used only to partition space; whether a point is an outlier is decided
            # by each blob's uniform background term. Attach noise to the nearest clustered point.
            clustered = np.flatnonzero(labels != -1)
            ref = clustered if len(clustered) <= 20000 else rng.choice(clustered, 20000, replace=False)
            nn = NearestNeighbors(n_neighbors=1).fit(X[ref])
            noise = np.flatnonzero(labels == -1)
            labels[noise] = labels[ref[nn.kneighbors(X[noise])[1][:, 0]]]
        noise_mass = float(np.mean(labels == -1))
        self.blob_reports_ = []
        win_c, win_s = [], []
        K, Kmax = self.n_components, self.max_components
        if K is not None:
            max_k, fb, stop = max(1, K - len(blobs) + 1), True, None
        elif Kmax is not None:
            max_k, fb, stop = max(1, Kmax - len(blobs) + 1), "large", None
        else:
            max_k, fb, stop = self.max_k_per_blob, False, None
        t1 = time.perf_counter()
        options = []                     # per blob: {k: (weights, means, covs, eps, bic)}
        shares = []
        for b in blobs:
            Xb = X[labels == b]
            share = len(Xb) / n
            shares.append(share)
            perm = rng.permutation(len(Xb))
            n_design = int(np.clip(len(Xb) // 4, min(30, len(Xb) // 2), 500))
            try:
                fit = fit_blob(Xb[perm[:n_design]], Xb[perm[n_design:]], max_k=max_k,
                               cov=self.cov, background=self.background, scales=self.scales,
                               n_starts=self.n_starts, rng=int(rng.integers(1 << 31)), select=self.select,
                               diag_fallback=fb, early_stop=stop)
                options.append({k: (f["weights"], f["means"], f["covs"], f["eps"], f[self.select])
                                for k, f in fit.fits.items()})
                win_c.append(fit.window_centers)
                win_s.append(fit.window_widths)
                self.blob_reports_.append(dict(blob=int(b), n=len(Xb), k=fit.k, eps=fit.eps, cov=fit.cov,
                                               candidates=fit.candidates, J=fit.J))
            except ValueError:   # blob too small for the moment fit: one Gaussian
                options.append({1: (np.array([1.0]), Xb.mean(0, keepdims=True),
                                    (np.cov(Xb.T).reshape(d, d) + 1e-6 * np.eye(d))[None], 0.0, 0.0)})
                self.blob_reports_.append(dict(blob=int(b), n=len(Xb), k=1, eps=0.0, fallback=True))
        chosen = self._allocate(options, K, Kmax)
        w, mus, covs = [], [], []
        for share, opt, k, rep in zip(shares, options, chosen, self.blob_reports_):
            wk, mk, ck, ek, _ = opt[k]
            w.append(share * wk)
            mus.append(mk)
            covs.append(ck)
            noise_mass += share * ek
            rep["k_used"] = k
        t_mom = time.perf_counter() - t1

        self.weights_ = np.concatenate(w)
        self.means_ = np.vstack(mus)
        self.covariances_ = np.concatenate(covs)
        self.noise_weight_ = noise_mass
        self.box_ = bounding_box(X)
        self.n_blobs_ = len(blobs)
        tot = self.weights_.sum() + self.noise_weight_
        self.weights_ /= tot
        self.noise_weight_ /= tot

        t_glob = 0.0
        self.global_fit_ = None
        if self.global_refine and win_c:
            t3 = time.perf_counter()
            from .gmm_moments import refine_global
            wc, ws = np.vstack(win_c), np.concatenate(win_s)
            noise_idx = np.flatnonzero(self.partition_labels_ == -1)
            if len(noise_idx):
                # windows where the outliers are, so the background level is identifiable
                m_bg = min(len(noise_idx), max(4, len(wc) // 8))
                wc = np.vstack([wc, X[rng.choice(noise_idx, m_bg, replace=False)]])
                ws = np.concatenate([ws, np.full(m_bg, 2.0 * np.median(ws))])
            try:
                g = refine_global(X, wc, ws, self.weights_,
                                  self.means_, self.covariances_, self.noise_weight_,
                                  background=self.background, rng=int(rng.integers(1 << 31)))
                self.weights_, self.means_, self.covariances_, self.noise_weight_ = \
                    g.weights, g.means, g.covs, g.eps
                self.global_fit_ = g
            except (ValueError, np.linalg.LinAlgError) as e:
                self.global_error_ = repr(e)
            t_glob = time.perf_counter() - t3

        t_em = 0.0
        if self.em_polish:
            t2 = time.perf_counter()
            em = NoiseEM(len(self.weights_), random_state=self.random_state).fit(
                X, init=(self.weights_, self.means_, self.covariances_, self.noise_weight_))
            self.weights_, self.means_, self.covariances_, self.noise_weight_ = \
                em.weights_, em.means_, em.covariances_, em.noise_weight_
            self.em_iters_ = em.n_iter_
            t_em = time.perf_counter() - t2
        self.n_components_ = len(self.weights_)
        self.timings_ = dict(partition=t_part, moments=t_mom, global_refine=t_glob, em=t_em,
                             total=t_part + t_mom + t_glob + t_em)
        return self

    @staticmethod
    def _allocate(options, K, Kmax=None):
        """Per-blob k minimising the summed criterion, s.t. sum k = K (if K) or sum k <= Kmax."""
        own = [min(o, key=lambda k: o[k][-1]) for o in options]
        if K is None and (Kmax is None or sum(own) <= Kmax):
            return own
        if K is None:
            K, exact = Kmax, False
        else:
            exact = True
        if K <= len(options):
            return [1 if 1 in o else min(o) for o in options]
        best = {0: (0.0, [])}                     # total k -> (cost, choice list)
        for o in options:
            nxt = {}
            for tot, (c, ch) in best.items():
                for k, v in o.items():
                    t, cc = tot + k, c + v[-1]
                    if t <= K and (t not in nxt or cc < nxt[t][0]):
                        nxt[t] = (cc, ch + [k])
            best = nxt
        if not exact:
            return min(best.values(), key=lambda v: v[0])[1]
        return best[K][1] if K in best else best[max(best)][1]

    def _log_joint(self, X):
        lp = np.stack([np.log(max(wm, 1e-300)) + gaussian_logpdf(X, m, C)
                       for wm, m, C in zip(self.weights_, self.means_, self.covariances_)], axis=1)
        lo, hi = self.box_
        ln = np.log(max(self.noise_weight_, 1e-300)) - np.sum(np.log(hi - lo))
        return np.hstack([lp, np.full((len(X), 1), ln)])

    def predict_proba(self, X):
        lj = self._log_joint(np.asarray(X, float))
        return np.exp(lj - logsumexp(lj, axis=1, keepdims=True))

    def predict(self, X):
        """Component index, or -1 when the uniform background is the most probable source."""
        lab = np.argmax(self._log_joint(np.asarray(X, float)), axis=1)
        lab[lab == self.n_components_] = -1
        return lab

    def score_samples(self, X):
        return logsumexp(self._log_joint(np.asarray(X, float)), axis=1)
