"""Real data bundled with scikit-learn (no download): Iris, Wine, Breast cancer, Digits (PCA-10).

Features standardised; Wine/Breast/Digits reduced to the top principal components so that
full-covariance moment fits stay well-posed at these small n.
Usage:  PYTHONPATH=. python bench/run_real.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from bench.common import METHODS, timed

warnings.filterwarnings("ignore")

DATA = {
    "iris": (load_iris, None),
    "wine": (load_wine, 4),
    "breast_cancer": (load_breast_cancer, 4),
    "digits": (load_digits, 10),
}

if __name__ == "__main__":
    rows = []
    for name, (loader, n_pc) in DATA.items():
        ds = loader()
        X = StandardScaler().fit_transform(ds.data)
        if n_pc:
            X = PCA(n_pc, random_state=0).fit_transform(X)
        y = ds.target
        k = len(np.unique(y))
        for mname, fn in METHODS.items():
            for seed in range(3):
                try:
                    lab, means, k_est, sec = timed(fn, X, k, seed)
                    rows.append(dict(data=name, method=mname, seed=seed, k=k_est, time=sec,
                                     ARI=adjusted_rand_score(y, lab), NMI=normalized_mutual_info_score(y, lab),
                                     frac_outlier=float(np.mean(lab == -1))))
                except Exception as e:
                    rows.append(dict(data=name, method=mname, seed=seed, error=repr(e)))
                    print(f"{name} {mname} failed: {e!r}")
        print("done", name, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/real.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["data", "method"], sort=False)[["ARI", "NMI", "k", "frac_outlier", "time"]]
          .mean().round(3).to_string())
