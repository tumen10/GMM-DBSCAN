"""Section 6: cyclic shifts of length 4, theta = (3,1,0,0), sigma = 0.5, n = 2000, J = 9, s = 1.

The paper reports one sample: d([x1],[theta]) = 0.08222 (W = I) -> 0.03520 (W = W2).
A single draw depends on the RNG, so we repeat over many seeds and report the distribution.
"""

import sys
import time

import numpy as np

from locmom.orbit import cyclic_shift_group, fit_orbit, orbit_distance


from tests.test_orbit_paper import SEC6_CENTERS, THETA  # noqa: E402

SIGMA, N = 0.5, 2000


def one_run(seed):
    rng = np.random.default_rng(seed)
    G = cyclic_shift_group(4)
    H = G.sample(N, rng)
    Y = (G.mats[H] @ THETA) + SIGMA * rng.normal(size=(N, 4))
    fit = fit_orbit(Y, SIGMA, G, centers=SEC6_CENTERS, widths=np.ones(9), n_starts=10, rng=seed)
    return (orbit_distance(fit.x1, THETA, G), orbit_distance(fit.x2, THETA, G),
            fit.step1.n_steps, fit.step2.n_steps)


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
    t0 = time.perf_counter()
    res = np.array([one_run(s) for s in seeds])
    d1, d2 = res[:, 0], res[:, 1]
    print(f"runs={len(res)}  time={time.perf_counter() - t0:.1f}s")
    print(f"W=I : mean={d1.mean():.4f} median={np.median(d1):.4f} RMSE={np.sqrt((d1**2).mean()):.4f}")
    print(f"W=W2: mean={d2.mean():.4f} median={np.median(d2):.4f} RMSE={np.sqrt((d2**2).mean()):.4f}")
    print(f"two-step better in {np.mean(d2 < d1) * 100:.0f}% of runs; "
          f"mean steps: stage1={res[:, 2].mean():.1f}, stage2={res[:, 3].mean():.1f}")
    print(f"failed (distance > 1): stage1={np.sum(d1 > 1)}, stage2={np.sum(d2 > 1)}")
