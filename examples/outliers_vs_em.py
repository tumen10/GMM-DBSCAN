"""Same data, three fits: EM given the true k, EM with BIC, and localized moments (k found)."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.mixture import GaussianMixture

from locmom import LocalizedMomentsClustering

rng = np.random.default_rng(1)
X_in, y_in = make_blobs(n_samples=9_000, centers=4, cluster_std=0.8, center_box=(-8, 8), random_state=3)
X_out = rng.uniform(-14, 14, size=(1_000, 2))                                     # 10 % outliers
X, y = np.vstack([X_in, X_out]), np.concatenate([y_in, np.full(len(X_out), -1)])
inl = y != -1


def report(name, lab):
    f1 = f1_score(y == -1, lab == -1, zero_division=0.0)
    print(f"{name:28s} ARI(inliers) {adjusted_rand_score(y[inl], lab[inl]):.3f}   outlier F1 {f1:.3f}")


report("EM, true k = 4", GaussianMixture(4, n_init=5, random_state=0).fit(X).predict(X))
bic = [GaussianMixture(k, n_init=3, random_state=0).fit(X) for k in range(1, 9)]
best = min(bic, key=lambda g: g.bic(X))
report(f"EM + BIC (picked k = {best.n_components})", best.predict(X))
m = LocalizedMomentsClustering().fit(X)
report(f"LocMom (found k = {m.n_components_})", m.predict(X))
