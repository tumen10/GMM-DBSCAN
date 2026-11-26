# Results (2026-11-26, first full run)

All numbers are means over seeds; raw rows in `results/*.csv`. "oracle k" = method is given the true
number of components; LocMom chooses k itself. ARI_in = ARI on true inliers; out_F1 = F1 of the outlier flag.

## 1. Paper reproduction

- Every deterministic number in the paper matches to the printed precision (`tests/test_orbit_paper.py`):
  Table 2, ψ₁(θ)=0.076006, V₁₁=0.023673, ψ₂(θ)=0.069700 vs ψ₂(x')=0.086260, the circle quadrature
  (0.03944 / 0.07840 / exact 0.07891 / N=16 error 3.4e-7), the §4.2 gradients and determinant 0.00321,
  width rule s/σ = 0.76, 1.11, 2.37 for d = 2, 4, 32.
- §6 fit over 200 random samples (`scripts/reproduce_section6.py`):
  W=I mean orbit error **0.084**, two-step W₂ **0.041** (paper's single sample: 0.0822 → 0.0352);
  two-step better in 91 % of samples; mean LM steps 13 then 4 (paper Fig. 7: 14 then 4).

## 2. Synthetic: overlapping anisotropic multi-density GMM + uniform outliers (5 seeds)

| scenario | best baseline (oracle k) | LocMom (auto k) | LocMom+EM (auto k) |
|---|---|---|---|
| d=2, k=4, 0 % outliers | NoiseEM ARI 0.972 | **0.971** | **0.972** |
| d=2, k=4, 5 % | NoiseEM ARI 0.951, out_F1 0.832 | **0.951**, out_F1 **0.838** | 0.951 |
| d=2, k=4, 15 % | TCLUST ARI 0.882, out_F1 0.796 | **0.906**, out_F1 **0.862** | **0.907** |
| d=5, k=5, 5 % | HDBSCAN+EM ARI 0.903, out_F1 0.878 | 0.862, out_F1 **0.986** | **0.903**, out_F1 **0.992** |

Plain EM collapses with outliers (ARI 0.72 at 15 %); compressive GMM (pycle CL-OMPR) has no outlier
model (out_F1 0) and degrades at d=5 (ARI 0.64).

## 3. Scaling (d=4, k=4, 5 % outliers, one seed)

| n | EM n_init=3 | NoiseEM | HDBSCAN+EM | Compressive GMM | **LocMom (auto k)** |
|---|---|---|---|---|---|
| 10⁴ | 0.1 s, ARI 0.80 | 0.5 s, 0.95 | 0.7 s, 0.95 | 2.2 s, 0.95 | 2.9 s, 0.94 |
| 10⁵ | 1.2 s, 0.81 | 4.6 s, 0.95 | 41.7 s, 0.95 | 2.4 s, 0.94 | 3.4 s, **0.95** |
| 10⁶ | 21.2 s, 0.81 | (skipped) | (skipped) | 10.7 s, 0.94 | **6.8 s, 0.95** |

Mean-parameter error at n=10⁶: LocMom **0.0075**, compressive 0.053, EM 2.80. This is the regime the
method is built for: large n, outliers, unknown k.

## 4. Real data (sklearn-bundled, 3 seeds) — weak spot

| data | EM (oracle k) | HDBSCAN+EM (oracle k) | LocMom (auto k) | LocMom+EM |
|---|---|---|---|---|
| Iris | 0.904 | 0.886 | 0.569 (k=2) | 0.568 |
| Wine (PCA-4) | 0.863 | 0.371 | 0.764 | 0.814 |
| Breast cancer (PCA-4) | 0.627 | 0.301 | 0.614 | 0.553 |
| Digits (PCA-10) | 0.535 | 0.227 | 0.001 (fails) | 0.001 |

Diagnosis:
- **Iris**: HDBSCAN merges versicolor+virginica into one blob and MMSC-BIC keeps k=1 there
  (n_I ≈ 70, 20 parameters per full-cov component in d=4 → split penalty too large at small n).
- **Digits, d=10**: one Gaussian window per centre is too blunt in 10-D and HDBSCAN finds 2 blobs + 42 % noise.
  Every density/sketch method fails here (compressive GMM ARI 0.03).

## 5. Ablations / negative results

- Attaching HDBSCAN noise to the nearest blob and letting the background term decide (v2) raised
  standalone LocMom ARI from 0.949/0.934/0.890/0.772 (v1) to 0.971/0.951/0.906/0.862 on the four scenarios.
- `global_refine=True` (joint moment refit of all components + backward selection): helps in single
  2-D cases but **hurts** on average (d=5: 0.606; Iris/Wine collapse to k=1). Kept as an experimental option,
  off by default. Global isotropic windows are weaker than per-blob whitened ones.
- Caveats: synthetic generator and benchmark are ours; 5 seeds; HDBSCAN `min_cluster_size` at default 2 % of
  the subsample for all methods; TCLUST is a simplified re-implementation (not the R package).
