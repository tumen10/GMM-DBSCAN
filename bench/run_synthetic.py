"""Synthetic benchmark: overlapping anisotropic multi-density GMMs with uniform outliers.

Usage:  PYTHONPATH=. python bench/run_synthetic.py [n_seeds]
Writes results/synthetic.csv and prints mean metrics per scenario and method.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

from bench.common import METHODS, evaluate, make_mixture, timed

warnings.filterwarnings("ignore")

SCENARIOS = {
    "d2_k4_eps0":   dict(n=5000, k=4, d=2, eps=0.00, overlap_pairs=1),
    "d2_k4_eps5":   dict(n=5000, k=4, d=2, eps=0.05, overlap_pairs=1),
    "d2_k4_eps15":  dict(n=5000, k=4, d=2, eps=0.15, overlap_pairs=1),
    "d5_k5_eps5":   dict(n=10000, k=5, d=5, eps=0.05, overlap_pairs=2),
}

if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    rows = []
    for name, cfg in SCENARIOS.items():
        if only and name not in only:
            continue
        for seed in range(n_seeds):
            X, y, mu, _ = make_mixture(seed=seed, **cfg)
            for mname, fn in METHODS.items():
                try:
                    lab, means, k_est, sec = timed(fn, X, cfg["k"], seed)
                    rows.append(dict(scenario=name, seed=seed, method=mname,
                                     **evaluate(y, lab, mu, means, k_est, sec)))
                except Exception as e:  # keep the benchmark running, record the failure
                    rows.append(dict(scenario=name, seed=seed, method=mname, error=repr(e)))
                    print(f"[{name} s{seed}] {mname} failed: {e!r}")
            print(f"done {name} seed {seed}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/synthetic.csv", index=False)
    cols = ["ARI_all", "ARI_in", "out_F1", "mean_err", "k", "time"]
    pd.set_option("display.width", 200)
    print(df.groupby(["scenario", "method"], sort=False)[cols].mean().round(3).to_string())
