"""Fit a robust Gaussian mixture without telling it k, and flag outliers."""

import numpy as np
from sklearn.datasets import make_blobs

from locmom import LocalizedMomentsClustering

rng = np.random.default_rng(0)
X, y = make_blobs(n_samples=20_000, centers=4, cluster_std=1.0, random_state=1)
X = np.vstack([X, rng.uniform(X.min(0) - 5, X.max(0) + 5, size=(2_000, 2))])   # 10 % outliers

model = LocalizedMomentsClustering().fit(X)
labels = model.predict(X)                       # -1 = outlier (the uniform background is most likely)

print(f"components found : {model.n_components_}")
print(f"outlier share    : {model.noise_weight_:.3f}  (true 0.091)")
print(f"flagged outliers : {np.sum(labels == -1)} of {len(X)}")
print("means:\n", np.round(model.means_, 2))
print("timings (s):", {k: round(v, 2) for k, v in model.timings_.items()})
