# Results (v2, 2026-11-27)

All numbers are means over seeds; raw rows in [`results/`](../results) (earlier runs: `*_v1.csv`, `synthetic_v2.csv`). Figures: [`assets/`](../assets), drawn by `scripts/make_figures.py`.
"oracle k" = method is given the true number of components; "auto k" = chooses k itself.
ARI_in = ARI on true inliers; out_F1 = F1 of the outlier flag.

## What changed since v1

| change | why | effect |
|---|---|---|
| Window count ≈ 20·d centres per scale (capped at n_I/10, never fewer than a k ≤ 3 model needs); was "just enough for the largest model" | the d=5 fits were resolution-starved (J ≈ 70) | d=5 ARI **0.862 → 0.920** standalone, 0.903 → **0.929** with EM |
| Component-sd floor `sd_floor = min(0.25, 0.02 d)` × smallest window width; starts projected into the feasible range | in d=10 the sketch is matched best by collapsed "spikes" at window centres (moment cost of the EM solution was ~300× worse than the spike solution) | Digits stops collapsing into the background |
| `n_components=K` (oracle mode) and `max_components` (total cap), allocated across HDBSCAN blobs by dynamic programming on summed MMSC-BIC | v1 compared auto-k LocMom against oracle-k baselines, and a per-blob cap of 3 cannot reach K=10 from 2 blobs | fair comparisons in both directions; Digits reachable |
| Full → diagonal covariance fallback for k ≥ 2 when the full model has too many parameters (oracle mode; with `max_components` only for blobs with n_I ≥ 10× a full k=1 model) | d=10, K=10 full = 659 parameters from 1797 points | needed for Digits; disabled on small blobs, where it hurt (Iris 0.54 → 0.15 when always on) |
| New baseline **EM+BIC** (full covariance, k ∈ 1..12 by BIC) | auto-k counterpart for LocMom | shows the Iris "failure" was mostly the oracle/auto mismatch |

## 1. Paper reproduction (unchanged)

- Every deterministic number in the paper matches to the printed precision (`tests/test_orbit_paper.py`):
  Table 2, ψ₁(θ)=0.076006, V₁₁=0.023673, ψ₂(θ)=0.069700 vs ψ₂(x')=0.086260, the circle quadrature
  (0.03944 / 0.07840 / exact 0.07891 / N=16 error 3.4e-7), the §4.2 gradients and determinant 0.00321,
  width rule s/σ = 0.76, 1.11, 2.37 for d = 2, 4, 32.
- §6 fit over 200 random samples (`scripts/reproduce_section6.py`):
  W=I mean orbit error **0.084**, two-step W₂ **0.041** (paper's single sample: 0.0822 → 0.0352);
  two-step better in 91 % of samples; mean LM steps 13 then 4 (paper Fig. 7: 14 then 4).

## 2. Synthetic: overlapping anisotropic multi-density GMM + uniform outliers (5 seeds)

ARI_all (out_F1 in brackets where there are outliers):

| scenario | EM+BIC (auto) | best oracle-k baseline | **LocMom (auto)** | **LocMom+EM (auto)** |
|---|---|---|---|---|
| d=2, k=4, 0 % | 0.967 | NoiseEM 0.972 | 0.971 | **0.972** |
| d=2, k=4, 5 % | 0.947 (0.00) | NoiseEM 0.951 (0.832) | **0.951 (0.843)** | 0.950 (0.832) |
| d=2, k=4, 15 % | 0.879 (0.00) | TCLUST 0.882 (0.796) | **0.905 (0.860)** | **0.907 (0.862)** |
| d=5, k=5, 5 % | 0.926 (0.00) | HDBSCAN+EM 0.903 (0.878) | 0.920 (**0.989**) | **0.929 (0.992)** |

LocMom picks the true k in every scenario. EM+BIC fits extra components to the outliers (k = 5.2 / 7.4 / 6.0
instead of 4 / 4 / 5) and flags none. LocMom's oracle-k and auto-k ≤ 12 modes give the same numbers here
(the auto ≤ 12 mode is 6–7× slower because it fits every k up to the cap).

## 3. Scaling (d=4, k=4, 5 % outliers, one seed)

| n | EM n_init=3 (oracle) | EM+BIC (auto) | Compressive GMM (oracle) | **LocMom (auto)** |
|---|---|---|---|---|
| 10⁴ | 0.1 s, ARI_in 0.80 | 0.7 s, 0.95 | 2.2 s, 0.95 | 3.7 s, 0.95 |
| 10⁵ | 1.3 s, 0.81 | 9.2 s, 0.95 | 2.4 s, 0.94 | 4.4 s, 0.95 |
| 10⁶ | 21.5 s, 0.81 | 117 s, 0.95 | 11.8 s, 0.94 | **10.9 s, 0.95** |

Mean-parameter error at n=10⁶: LocMom **0.004** (v1: 0.0075), EM+BIC 0.049, compressive 0.053, EM 2.80.
The larger window count costs time (v1: 6.8 s at 10⁶) and buys a 2× smaller parameter error.
LocMom is the only method here that is accurate, finds k and flags outliers (out_F1 0.98 at 10⁶).

## 4. Real data (sklearn-bundled, 3 seeds)

| data | EM (oracle) | **EM+BIC (auto)** | LocMom (auto) | LocMom+EM (auto) | LocMom (oracle) | LocMom+EM (oracle) |
|---|---|---|---|---|---|---|
| Iris | 0.904 | 0.568 (k=2) | 0.558 (k=2) | 0.568 | 0.556 | 0.671 |
| Wine (PCA-4) | 0.863 | 0.863 | 0.764 | 0.814 | 0.647 | 0.706 |
| Breast cancer (PCA-4) | 0.627 | 0.627 | 0.604 | 0.551 | 0.625 | 0.551 |
| Digits (PCA-10) | 0.535 | 0.576 (k=12) | 0.146 | 0.221 | 0.258 | **0.521** |

(v1: Digits LocMom 0.001 for every variant.)

Reading:
- **Iris is not a LocMom-specific failure.** EM with BIC also chooses k=2 (setosa vs the rest) and scores the same
  0.568. With the true k given, LocMom+EM reaches 0.671, still far from EM's 0.904.
- **Small n is a real, intrinsic limit.** On the 100-point versicolor+virginica blob, the W=I moment objective
  reached from an EM start and from random starts differs by < 0.1 %, while the labellings are completely
  different (moment-fit ARI 0.07–0.28 vs EM 0.81). The window sketch of ~70 points does not contain enough
  information to separate the two species; this is not an optimiser problem. Use `em_polish=True` below a few
  thousand points.
- **Digits (d=10)** now works only when k is given: LocMom+EM (oracle) 0.521 vs EM 0.535. Auto-k is still
  unreliable there (K = 3–10 across seeds): MMSC-BIC is non-monotone in k in d=10 (one LM run lands far off, and
  the criterion jumps where the model switches from full to diagonal covariance).
- Wine: the moment fit is 0.05–0.10 behind EM; the EM polish closes half the gap.

## 5. Ablations / negative results

- **Window count (d=5, 5 seeds):** 35 / 60 / 100 / 110 centres per scale → ARI 0.86 / 0.91 / 0.92 / 0.92.
- **sd floor (d=5):** floors 0 – 0.1 give 0.920; 0.125 and 0.25 give 0.894 (one seed drops 0.93 → 0.80).
  Digits needs ≈ 0.2–0.25 (0 → 0.09, 0.1 → 0.40, 0.25 → 0.46, oracle k, no polish). Hence `min(0.25, 0.02 d)`.
- **`cov="auto"` (full vs diagonal chosen by MMSC-BIC):** hurts (Iris 0.54 → 0.31, Wine 0.77 → 0.45) — the
  criterion prefers the smaller, misspecified diagonal model. Kept as an option, off by default.
- **Early stopping of the k search** is unsafe in d=10 for the same non-monotonicity; off by default.
- **Attaching HDBSCAN noise to the nearest blob** (v2 of the first run) raised standalone ARI from
  0.949/0.934/0.890/0.772 to 0.971/0.951/0.906/0.862 on the four synthetic scenarios.
- **`global_refine=True`** (joint moment refit + backward selection) hurts on average (d=5: 0.606; Iris/Wine collapse
  to k=1). Kept as an experimental option, no longer run by default.

## Known limitation: heavily overlapping clusters

When HDBSCAN labels more than about a third of the points as noise (clusters that overlap so much
that the density has no clear cores), the noise points are attached to the nearest blob and a single
true cluster can end up split across two blobs, each of which then fits its own component — k is
over-estimated. `make_blobs` with 4 centres + 10 % outliers, 5 seeds each:

| cluster sd | k found | ARI on inliers | HDBSCAN noise share |
|---|---|---|---|
| 0.6 | 4, 4, 4, 4, 4 | 0.99 – 1.00 | 0.08 – 0.17 |
| 1.0 | **6**, 4, 4, 4, 4 | 0.77 – 1.00 | **0.37**, 0.07 – 0.11 |
| 1.5 | **6**, 4, 4, 4, 4 | 0.34 – 0.96 | **0.57**, 0.10 – 0.28 |

Both failures are the runs with the largest noise share. A merge step across blob boundaries (or a
partition that does not leave half the data unassigned) is the natural fix; the joint global refit
tried so far (`global_refine=True`) did not solve it.

## Caveats

Synthetic generator and benchmark are ours; 5 seeds synthetic, 3 seeds real, 1 seed scaling. HDBSCAN
`min_cluster_size` at the default 2 % of the subsample for all methods. TCLUST is a simplified Python
re-implementation (R not installed). The window-count rule and the sd floor were tuned on the d=5 synthetic
scenario and on Digits, which are also reported here; an independent dataset (e.g. clustbench) is the next check.
