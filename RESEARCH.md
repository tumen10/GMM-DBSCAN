# DBSCAN + GMM + Localized Moments — Research Notes

_Compiled 2026-11-26 from: the Gemini conversation PDF, "Восстановление орбиты методом локализованных моментов" (Tumen), and an arXiv/GitHub search._

---

## 1. What your method actually is (one-line reframing)

Your statistic is
Z_j = (1/n) Σ_i exp(-‖Y_i − b_j‖² / 2s_j²),
which is (up to the constant (2π s_j²)^{d/2}) **a Gaussian kernel density estimate evaluated at the landmark b_j**.
Your model mean ψ_j(θ) = (model density ∗ N(0, s_j² I))(b_j) × const, i.e. the model's density
smoothed by the window and evaluated at the same landmark.

So the method = **fit the mixture so that its smoothed density matches the KDE at J landmark points,
with Hansen-optimal (2-step GMM) weighting.**

This matters because it places the method in three existing literatures (so reviewers will ask about them):

| Literature | Relation to your method | Key refs |
|---|---|---|
| **Compressive learning / sketching** | Same pipeline: average fixed feature functions over data once ("sketch"), then fit mixture parameters by nonlinear least squares on the sketch. They use random Fourier features; you use Gaussian windows at landmarks. | Keriven, Bourrier, Gribonval, Pérez, arXiv:1606.02838; Gribonval et al., arXiv:1706.07180; Gribonval et al. "Sketching datasets…", arXiv:2008.01839; guarantees arXiv:2004.08085; "Sketch and shift" decoder arXiv:2312.09940 |
| **Minimum-MMD estimation** | With Gaussian kernel, ‖Z − ψ(θ)‖² over landmarks is a discretized MMD between data and model. Known to be robust to outliers because the kernel is bounded — same argument as your "0 < φ ≤ 1". | Chérief-Abdellatif & Alquier, arXiv:1912.05737; Briol et al., arXiv:1906.05944; regMMD arXiv:2503.05297 |
| **Generalized Method of Moments (Hansen)** | Your 2-step W₂ = V̂⁻¹ and J-statistic are exactly Hansen GMM. Already applied to MRA. | Hansen 1982; Abas, Bendory, Sharon "GMM for MRA" arXiv:2103.02215 |

**Consequence:** "new moment estimator for GMMs" alone is not novel enough. What *can* be novel is the
**combination** below (Section 4).

## 2. Baseline methods we must compare against

| Method | Why it's a fair competitor | Code |
|---|---|---|
| EM (sklearn `GaussianMixture`, n_init≥10) | Standard | scikit-learn |
| HDBSCAN → EM | The obvious hybrid; Gemini already ran it | scikit-learn ≥1.3 |
| **EM + uniform noise component** | Standard way EM handles outliers; without it the "14× better than EM" claim is against a strawman | arXiv:1804.02744; mclust `noise=` (R) — easy to implement in numpy |
| **TCLUST** (trimmed robust mixture) | The standard robust GMM clustering baseline | R `tclust` (CRAN), via rpy2 |
| Compressive GMM (CL-OMPR) | Closest competitor to your method (sketch-based, O(1) in n) | `pycle` (PyPI; github.com/lucgiffon/pycle) |
| Tensor MoM (Hsu–Kakade / Pereira–Kileel–Kolda) | Classical moment method | arXiv:2202.06930; Julia `GMMParameterEstimation` (arXiv:2502.07648) |
| DBSCAN++ | Density clustering computed only on a sampled subset — structurally close to "landmarks" | Jang & Jiang, ICML 2019, arXiv:1810.13105 |
| HDBSCAN* → GMM extraction | Existing "GMM from HDBSCAN hierarchy" | PKDD 2020 (Zaiane group) |

## 3. Benchmark data

- **clustbench** (`pip install clustering-benchmarks`, github.com/gagolews/clustering-benchmarks): standardized batteries
  (FCPS, SIPU, Graves, WUT…) with ground truth. arXiv:2209.09493.
- Synthetic: overlapping anisotropic GMMs + uniform outliers (ε ∈ {0, 1, 5, 10, 20}%), multi-density, n ∈ {10³…10⁶}, d ∈ {2…32}.
- Real: Iris, Wine (small), plus something large (e.g. MNIST/Fashion embeddings, cytometry) for the speed claim.
- Metrics: ARI, NMI, matched parameter error (Hungarian L2 / Wasserstein), outlier F1, wall time vs n.

## 4. Candidate contribution — "one sketch, two jobs"

Observation: **DBSCAN++ computes density only at m sampled points. Your method computes a KDE at J sampled
landmarks.** Those can be the *same* points and the *same* numbers.

Proposed algorithm (working name: *Landmark-DBSCAN + Localized Moments*):
1. Sample landmarks b_j (k-center / k-means++ on a small design split).
2. One streaming pass over all n points → Z_j (your eq. 4, LSE-stabilized). Optionally multi-scale widths.
3. **Density clustering on the landmarks only**: landmarks with high Z_j are core points; connect cores within ε →
   blobs (this *is* DBSCAN++ but with your kernel density). Outliers = data far from all core landmarks.
4. Per blob: fit k-component GMM to that blob's Z_j by your LM + 2-step W₂; choose k by Hansen-J / MMSC-BIC.
   Outlier-robust because φ is bounded (MMD argument) — add an explicit uniform background term in ψ so the
   (1−ε) dilution bias Gemini mentioned is modeled rather than ignored.
5. Optional EM polish (only if n fits in memory).

Why it could beat others:
- vs EM: one pass over data, cost of optimization independent of n; automatic k; robust to outliers.
- vs HDBSCAN+EM: HDBSCAN is O(n log n)+ and needs all data in memory; here clustering runs on J ≪ n landmarks.
- vs compressive learning (CL-OMPR): localized windows give interpretable, local subproblems (per blob) instead of
  one global non-convex fit with random Fourier features, which is known to be hard to tune (arXiv:2312.09940).

Honest risks:
- High d: Gaussian windows blur (your own §5.1 shows ψ(x)−ψ(x′)→0 as s grows) → need local PCA / projection.
- Small n per blob: J-test inflation (seen on Iris/Wine in the Gemini runs).
- The Gemini "beats EM 14×" result used EM **without** a noise component on contaminated data — must be re-tested
  against noise-EM and TCLUST before claiming anything.

## 5. Notes on the existing materials

- Gemini's code is a reasonable prototype but has bugs (e.g. `alphas.append(alphs)` typo in the Hsu–Kakade version;
  the window-width regression from k-NN on a tiny design set that Gemini itself diagnosed at the end). We should
  re-implement cleanly with tests rather than paste it.
- Your paper, p.17 §6.4: "Второй этап использует (??)" — broken LaTeX reference; the 2-step weight formula
  (V̂, η_jk, s_jk) is used but never shown as a numbered equation. Hansen [9] is cited in the list but not in the text.

## 6. Proposed next steps

1. Clean repo: `localized_moments/` package (core ψ, Jacobian, LM, 2-step W, J-test) + tests reproducing your §6 example
   (θ = (3,1,0,0), errors 0.08222 → 0.03520).
2. Baseline harness: sklearn EM, noise-EM, HDBSCAN→EM, TCLUST (rpy2), pycle CL-OMPR, on clustbench + synthetic.
3. Implement Section-4 algorithm; ablations (no W₂, no background term, single-scale, no local PCA).
4. Scaling study n = 10⁴ … 10⁶.

## Sources
- https://arxiv.org/abs/1606.02838 — Sketching for large-scale learning of mixture models
- https://arxiv.org/pdf/1706.07180 — Compressive statistical learning with random feature moments
- https://arxiv.org/pdf/2008.01839 — Sketching datasets for large-scale learning
- https://arxiv.org/pdf/2004.08085 — Guarantees for compressive clustering / mixture modeling
- https://arxiv.org/abs/2312.09940 — Sketch and shift
- https://github.com/lucgiffon/pycle , https://pypi.org/project/pycle — pycle
- https://arxiv.org/pdf/1912.05737 — Parametric MMD estimation, robustness
- https://ar5iv.org/html/1906.05944 — Statistical inference for generative models (MMD)
- https://export.arxiv.org/pdf/2503.05297 — regMMD
- https://arxiv.org/abs/2103.02215 — Generalized method of moments for MRA
- https://arxiv.org/abs/2202.06930 — Tensor moments of GMMs
- https://arxiv.org/abs/2502.07648 — Method of moments for GMMs: implementation and benchmarks
- https://arxiv.org/pdf/1810.13105 — DBSCAN++
- https://arxiv.org/pdf/1705.07321 — Accelerated HDBSCAN
- https://webdocs.cs.ualberta.ca/~zaiane/postscript/PKDD2020-hdbscan.pdf — GMMs from HDBSCAN* hierarchies
- https://arxiv.org/pdf/1804.02744 — GMM with uniform background component
- https://cran.r-project.org/package=tclust — TCLUST
- https://github.com/gagolews/clustering-benchmarks , https://arxiv.org/abs/2209.09493 — clustbench
