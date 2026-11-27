<h1 align="center">locmom</h1>
<p align="center"><b>Robust Gaussian mixtures from localized moments.</b><br>
One pass over the data · the number of components chosen automatically · outliers flagged.</p>

<p align="center">
  <a href="https://github.com/tumen10/GMM-DBSCAN/actions/workflows/tests.yml"><img src="https://github.com/tumen10/GMM-DBSCAN/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2a78d6" alt="MIT license"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.png">
  <img src="assets/hero.png" alt="EM, HDBSCAN and locmom on the same 2-D data with 15% outliers: EM wraps the outliers in one huge component, locmom recovers the four components and flags the outliers.">
</picture>

**locmom** fits a Gaussian mixture to data that also contains junk. It summarises the data by
*localized moments* — averages of Gaussian windows placed around the data — and fits the
mixture to those averages instead of to every point. Bounded windows barely notice far-away
outliers, an explicit uniform-background term absorbs the rest, and the number of components
is chosen by a moment-based information criterion.

- **Robust:** a uniform background component; every point gets a cluster label or `-1` (outlier).
- **Picks k:** two-step moment fit plus the Andrews–Lu MMSC-BIC criterion, separately inside each HDBSCAN blob.
- **Scales:** one streaming pass over the data. At n = 10⁶ it is faster than EM and 10× more accurate than a compressive sketch.
- **scikit-learn style:** `fit`, `predict`, `predict_proba`, `score_samples`.
- **Orbit recovery:** the same machinery recovers a signal observed under random group actions (cyclic shifts, rotations), as in the paper.

## Installation

```bash
pip install git+https://github.com/tumen10/GMM-DBSCAN
```

Needs Python 3.10+, NumPy, SciPy and scikit-learn.

## Quick example

```python
import numpy as np
from sklearn.datasets import make_blobs
from locmom import LocalizedMomentsClustering

X, _ = make_blobs(n_samples=20_000, centers=4, random_state=1)
X = np.vstack([X, np.random.default_rng(0).uniform(-15, 10, size=(2_000, 2))])   # add 9 % junk

model = LocalizedMomentsClustering().fit(X)
labels = model.predict(X)           # component index, or -1 for an outlier

model.n_components_                 # 4 -- found, not given
model.means_, model.covariances_, model.weights_, model.noise_weight_
```

More in [`examples/`](examples): [`quickstart.py`](examples/quickstart.py),
[`outliers_vs_em.py`](examples/outliers_vs_em.py) (head-to-head against EM),
[`orbit_recovery.py`](examples/orbit_recovery.py) (the paper's worked example).

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/robustness_dark.png">
  <img src="assets/robustness.png" alt="Accuracy and outlier F1 as the share of outliers grows from 0 to 15 percent: locmom stays on top, EM and EM with a noise component collapse.">
</picture>

| | **locmom** (k found) | best competitor |
|---|---|---|
| 2-D, 15 % outliers | ARI **0.905**, outlier F1 **0.86** | TCLUST, given k: 0.882, 0.80 |
| 5-D, 5 % outliers | ARI **0.929**, outlier F1 **0.99** (with EM polish) | EM + BIC: 0.926, flags no outliers |
| n = 10⁶ points | **10.9 s**, mean error **0.004** | EM + BIC: 117 s, 0.049 · compressive GMM: 11.8 s, 0.053 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scaling_dark.png">
  <img src="assets/scaling.png" alt="Wall time and error of the fitted means versus n from ten thousand to one million points: locmom's error keeps falling while its time grows slowly.">
</picture>

**Where it is not the right tool.** At a few hundred points the window summary carries too little
information to split overlapping clusters. On Iris it matches EM + BIC (ARI 0.56 vs 0.57), but both
trail EM given the true k (0.90). Use `em_polish=True` for small data. In about 10 dimensions, pass
the number of components (`n_components=K`): on Digits that gives 0.52 vs EM's 0.54, while automatic
selection there is still unreliable. Clusters that overlap so much that HDBSCAN leaves a third of
the points unassigned can be over-split. Full tables, ablations and the negative results are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## How it works

1. **Partition.** HDBSCAN on a subsample cuts space into density blobs. It is used only to divide
   the work: its "noise" points are attached to the nearest blob, and the model decides later what is an outlier.
2. **Sketch.** In each blob, J Gaussian windows $\varphi_j(y)=e^{-\lVert y-b_j\rVert^2/2s_j^2}$ are placed
   around the data, and one streaming pass computes their means $Z_j=\frac1n\sum_i\varphi_j(y_i)$ and covariance $\hat V$.
3. **Fit.** For a mixture plus a uniform background, the expected window mean has a closed form,

$$\psi_j(\theta)=(1-\varepsilon)\sum_m w_m\,\frac{s_j^{d}}{\lvert\Sigma_m+s_j^2I\rvert^{1/2}}\,
e^{-\frac12 (b_j-\mu_m)^\top(\Sigma_m+s_j^2I)^{-1}(b_j-\mu_m)}+\varepsilon\,c_j .$$

   $\theta$ minimises $\lVert W^{1/2}(Z-\psi(\theta))\rVert^2$ by Levenberg–Marquardt, first with $W=I$ and
   then with the efficient weight $W=\hat V^{-1}$ (two-step GMM, Hansen 1982). The number of components
   minimises MMSC-BIC $=n\,\lVert\hat V^{-1/2}(Z-\psi)\rVert^2-(J-p)\ln n$ (Andrews & Lu 2001).
4. **Polish (optional).** EM with a uniform noise component, warm-started from the moment solution.

Choosing the number of components:

| option | meaning |
|---|---|
| default | each blob picks its own k ∈ 1..`max_k_per_blob` (3) |
| `max_components=12` | total Σk ≤ 12, allocated across blobs by dynamic programming on the summed criterion |
| `n_components=K` | exactly K components in total (same allocation) |

## Orbit recovery

The method comes from a paper on recovering a signal θ that is observed only through random group
actions plus noise, $y_i = g_i\theta + \sigma\varepsilon_i$ (multi-reference alignment). Its model
mean averages the window over the orbit of θ, and the same two-step fit applies.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/orbit_dark.png">
  <img src="assets/orbit.png" width="520" alt="Scatter of orbit error with identity weight against two-step weight over 200 samples: most points fall below the diagonal, mean error 0.084 to 0.041.">
</picture>
</p>

Every deterministic number printed in the paper is checked by [`tests/test_orbit_paper.py`](tests/test_orbit_paper.py).

```bash
python scripts/reproduce_section6.py 200
```

## Reproducing the benchmarks

```bash
git clone https://github.com/tumen10/GMM-DBSCAN && cd GMM-DBSCAN
pip install -e ".[bench,test]"
pytest -q                                        # 24 tests
python bench/run_synthetic.py 5                  # -> results/synthetic.csv
python bench/run_real.py                         # -> results/real.csv
python bench/run_scaling.py                      # -> results/scaling.csv
python scripts/make_figures.py                   # -> assets/*.png
```

Baselines: EM and EM + BIC (scikit-learn), EM with a uniform noise component, HDBSCAN → EM,
TCLUST (simplified re-implementation), and compressive GMM (CL-OMPR via
[`pycle`](https://github.com/schellekensv/pycle)).

<details>
<summary><b>Repository layout</b></summary>

| path | contents |
|---|---|
| `locmom/core.py` | Gaussian windows, streaming window means, $\hat V$, product windows, width rule $H_d(u)=1$ |
| `locmom/lm.py` | Levenberg–Marquardt as in §5.3 of the paper |
| `locmom/gmm_moments.py` | mixture model means, analytic Jacobians, per-blob fit, MMSC-BIC |
| `locmom/pipeline.py` | `LocalizedMomentsClustering` |
| `locmom/orbit.py` | orbit model, finite and continuous groups, `fit_orbit` |
| `locmom/baselines.py` | EM variants, TCLUST, compressive GMM |
| `bench/`, `results/` | benchmark scripts and their CSV output |
| `docs/` | [results](docs/RESULTS.md) and [background / related work](docs/RESEARCH.md) |

</details>

## Citation

If you use this code, please cite the paper (details in [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{salchak2026locmom,
  author = {Salchak, Tumen},
  title  = {Orbit recovery by the method of localized moments},
  year   = {2026},
  note   = {Code: https://github.com/tumen10/GMM-DBSCAN}
}
```

**Related work.** Compressive mixture learning (Keriven et al., [arXiv:1606.02838](https://arxiv.org/abs/1606.02838)),
generalized method of moments for multi-reference alignment ([arXiv:2103.02215](https://arxiv.org/abs/2103.02215)),
minimum-MMD estimation ([arXiv:1912.05737](https://arxiv.org/abs/1912.05737)),
accelerated HDBSCAN ([arXiv:1705.07321](https://arxiv.org/abs/1705.07321)),
mixtures with a uniform background ([arXiv:1804.02744](https://arxiv.org/abs/1804.02744)).
More in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

[MIT](LICENSE)
