# Localized moments for orbit recovery and robust Gaussian mixtures

Code for the method of localized moments ("Восстановление орбиты методом локализованных моментов")
and its extension to clustering: **HDBSCAN partition → two-step localized-moments GMM with a
uniform background → (optional) global moment refinement or EM polish**.

Background reading and prior work: [RESEARCH.md](RESEARCH.md). Benchmark results: [RESULTS.md](RESULTS.md).

## Layout

| Path | What |
|---|---|
| `locmom/core.py` | Gaussian windows, streaming LSE window means `Z`, empirical `V̂`, product windows, `B` with `BᵀB = (V̂+εI)⁻¹`, width rule `H_d(u)=1` |
| `locmom/lm.py` | Levenberg–Marquardt exactly as in §5.3 (scaling `D`, Nielsen update, both stopping rules) |
| `locmom/orbit.py` | Orbit model: finite groups and quadrature for continuous groups, exact SO(2) formula (Bessel), exact model covariance for the two-step weight, `fit_orbit` (§5) |
| `locmom/gmm_moments.py` | Free GMM model: full/diag/spherical covariances, uniform background term (exact), analytic Jacobians, per-blob fit with MMSC-BIC, `GlobalSketch` (joint refit + backward selection) |
| `locmom/pipeline.py` | `LocalizedMomentsClustering` — sklearn-style `fit / predict / predict_proba / score_samples` |
| `locmom/baselines.py` | EM, EM + uniform noise, HDBSCAN→EM, TCLUST (Python re-implementation), compressive GMM (CL-OMPR via `pycle`) |
| `tests/` | Every deterministic number in the paper; Jacobians vs finite differences; z-score check; end-to-end |
| `scripts/reproduce_section6.py` | §6 cyclic-shift experiment over many random samples |
| `bench/` | Synthetic, real-data and scaling benchmarks → `results/*.csv` (older runs kept as `*_v1/_v2.csv`) |

## Setup

```bash
uv venv .venv --python 3.12
```

```bash
uv pip install --python .venv/bin/python numpy scipy scikit-learn pandas matplotlib pytest pycle clustering-benchmarks
```

## Run

```bash
.venv/bin/python -m pytest -q
```

```bash
PYTHONPATH=. .venv/bin/python scripts/reproduce_section6.py 200
```

```bash
PYTHONPATH=. .venv/bin/python bench/run_synthetic.py 5
```

```bash
PYTHONPATH=. .venv/bin/python bench/run_real.py
```

```bash
PYTHONPATH=. .venv/bin/python bench/run_scaling.py
```

## Usage

```python
from locmom.pipeline import LocalizedMomentsClustering
model = LocalizedMomentsClustering(max_k_per_blob=3, em_polish=False).fit(X)
labels = model.predict(X)          # -1 = outlier (uniform background most probable)
model.means_, model.covariances_, model.weights_, model.noise_weight_
```

Choosing the number of components:

| option | meaning |
|---|---|
| default | each HDBSCAN blob picks its own k ∈ 1..`max_k_per_blob` by MMSC-BIC |
| `max_components=12` | total cap Σk ≤ 12, allocated across blobs by dynamic programming on the summed MMSC-BIC; large blobs may use diagonal covariances beyond what a full-covariance fit supports (needed in d ≈ 10) |
| `n_components=K` | exactly K components in total (same allocation) — the counterpart of "oracle k" baselines |
| `em_polish=True` | likelihood polish (EM with a uniform noise component) from the moment solution; recommended when n is small (≲ a few thousand), where the window sketch carries too little information |

`fit_blob(..., sd_floor="auto")` keeps component standard deviations ≥ min(0.25, 0.02 d) × the smallest window
width: structure much finer than the windows is not identified by the sketch, and without the floor
fits in d ≈ 10 collapse onto spikes at window centres.

## Method in one paragraph

For windows `φ_j(y) = exp(-‖y-b_j‖²/2s_j²)` the sample means `Z_j` are a kernel density estimate at the
landmarks `b_j`; the model mean of a Gaussian component is closed-form, and of a uniform background on a
box is a product of normal CDFs. Each HDBSCAN blob is fitted by two-step GMM-style least squares
(`W = I`, then `W = V̂⁻¹`), and the number of components per blob is chosen by Andrews–Lu MMSC-BIC on the
Hansen J-statistic — no rescan of the data. Bounded windows make the fit insensitive to far outliers; the
background term models the ones that remain.
