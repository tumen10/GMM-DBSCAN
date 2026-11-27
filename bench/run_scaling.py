"""Wall time and accuracy versus n (d = 4, k = 4, 5% outliers).

Usage:  PYTHONPATH=. python bench/run_scaling.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from bench.common import evaluate, make_mixture, timed
from locmom.baselines import run_compressive_gmm, run_em_bic, run_hdbscan_em, run_noise_em
from bench.common import run_locmom
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")


def run_em3(X, k, seed=0):
    gm = GaussianMixture(k, n_init=3, random_state=seed).fit(X)
    return gm.predict(X), gm.means_, k


METHODS = {
    "EM n_init=3 (oracle k)": (run_em3, 10**7),
    "NoiseEM (oracle k)": (run_noise_em, 3 * 10**5),
    "HDBSCAN+EM (oracle k)": (run_hdbscan_em, 10**5),
    "CompressiveGMM (oracle k)": (run_compressive_gmm, 10**7),
    "LocMom (auto k)": (run_locmom, 10**7),
    "LocMom (auto k<=12)": (lambda X, k, seed=0: run_locmom(X, k, seed, max_components=12), 10**7),
    "EM+BIC (auto k<=12)": (lambda X, k, seed=0: run_em_bic(X, k, seed, n_init=3), 10**6),
}

if __name__ == "__main__":
    rows = []
    for n in (10_000, 100_000, 1_000_000):
        X, y, mu, _ = make_mixture(n=n, k=4, d=4, eps=0.05, overlap_pairs=1, seed=0)
        for name, (fn, n_max) in METHODS.items():
            if n > n_max:
                continue
            lab, means, k_est, sec = timed(fn, X, 4, 0)
            rows.append(dict(n=n, method=name, **evaluate(y, lab, mu, means, k_est, sec)))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/scaling.csv", index=False)
    print(df.pivot(index="method", columns="n", values=["time", "ARI_in", "mean_err"]).round(3).to_string())
