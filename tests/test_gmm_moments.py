import numpy as np
import pytest

from locmom.core import window_means_and_cov
from locmom.gmm_moments import Spec, background_log_c, fit_blob, psi_and_jac


@pytest.mark.parametrize("cov", ["full", "diag", "spherical"])
@pytest.mark.parametrize("bg", [True, False])
def test_jacobian_matches_finite_differences(cov, bg):
    rng = np.random.default_rng(1)
    k, d, J = 3, 3, 15
    spec = Spec(k, d, cov, bg)
    centers = rng.normal(size=(J, d))
    widths = rng.uniform(0.5, 1.5, J)
    log_c = background_log_c(centers, widths, -4 * np.ones(d), 4 * np.ones(d))
    var = rng.uniform(0.3, 1.5, (k, d))
    th = spec.pack([0.2, 0.5, 0.3], rng.normal(size=(k, d)), var, eps=0.1)
    psi, Jac = psi_and_jac(th, spec, centers, widths, -1.0, log_c)
    t = 1e-6
    fd = np.stack([(psi_and_jac(th + t * e, spec, centers, widths, -1.0, log_c, False)[0]
                    - psi_and_jac(th - t * e, spec, centers, widths, -1.0, log_c, False)[0]) / (2 * t)
                   for e in np.eye(spec.p)], axis=1)
    assert np.max(np.abs(fd - Jac)) < 1e-6 * max(1.0, np.abs(Jac).max())


def test_model_mean_matches_sample_mean():
    """Z_j - psi_j(Theta*) should be ~N(0, V_jj / n): z-scores of order 1."""
    rng = np.random.default_rng(2)
    d, n = 2, 200_000
    mu = np.array([[0.0, 0.0], [3.0, 1.0]])
    sd = np.array([[1.0, 0.5], [0.7, 1.2]])
    comp = rng.choice(2, n, p=[0.6, 0.4])
    lo, hi = np.full(d, -8.0), np.full(d, 8.0)
    n_out = 10_000
    X = np.vstack([mu[comp] + sd[comp] * rng.normal(size=(n, d)), rng.uniform(lo, hi, (n_out, d))])
    eps = n_out / len(X)
    centers = rng.normal(size=(20, d)) * 2
    widths = rng.uniform(0.5, 1.5, 20)
    log_Z, zeta, V = window_means_and_cov(X, centers, widths)
    spec = Spec(2, d, "diag", True)
    th = spec.pack([0.6, 0.4], mu, sd ** 2, eps=eps)
    psi, _ = psi_and_jac(th, spec, centers, widths, zeta, background_log_c(centers, widths, lo, hi), False)
    z = (np.exp(log_Z - zeta) - psi) / np.sqrt(np.diag(V) / len(X))
    assert np.sqrt(np.mean(z ** 2)) < 3.0


def test_fit_blob_recovers_two_overlapping_components():
    rng = np.random.default_rng(3)
    mu = np.array([[0.0, 0.0], [2.5, 0.5]])
    sd = np.array([[0.6, 1.0], [0.9, 0.5]])
    comp = rng.choice(2, 6000, p=[0.5, 0.5])
    X = mu[comp] + sd[comp] * rng.normal(size=(6000, 2))
    X = X[rng.permutation(len(X))]
    fit = fit_blob(X[:600], X[600:], max_k=3, rng=0)
    assert fit.k == 2
    err = min(np.abs(fit.means - mu).sum(), np.abs(fit.means[::-1] - mu).sum())
    assert err < 0.5


def test_pipeline_end_to_end_with_outliers():
    from bench.common import make_mixture
    from locmom.pipeline import LocalizedMomentsClustering
    from sklearn.metrics import adjusted_rand_score
    X, y, mu, _ = make_mixture(n=4000, k=3, d=2, eps=0.05, overlap_pairs=1, seed=1)
    m = LocalizedMomentsClustering(random_state=0, global_refine=True).fit(X)
    lab = m.predict(X)
    assert m.n_components_ == 3
    assert adjusted_rand_score(y[y != -1], lab[y != -1]) > 0.85
    assert np.mean(lab[y == -1] == -1) > 0.5


def test_allocation_dp_exact_and_capped():
    from locmom.pipeline import LocalizedMomentsClustering as L

    def opts(bics):
        return {k: (None, None, None, 0.0, b) for k, b in bics.items()}
    o = [opts({1: 0.0, 2: -5.0, 3: -7.0}), opts({1: 0.0, 2: -1.0}), opts({1: 0.0})]
    assert L._allocate(o, None) == [3, 2, 1]
    assert L._allocate(o, 4) == [2, 1, 1]            # exact total: best use of one extra component
    assert L._allocate(o, None, Kmax=5) == [3, 1, 1]  # cap: -7 + 0 beats -5 - 1
    assert L._allocate(o, 2) == [1, 1, 1]            # fewer than blobs: one each


def test_sd_floor_keeps_components_above_window_resolution():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6))
    fit = fit_blob(X[:500], X[500:], max_k=2, min_k=2, rng=0, sd_floor=0.5)
    ev = np.linalg.eigvalsh(fit.fits[2]["covs"]).min()
    assert ev > 0.0 and np.isfinite(fit.fits[2]["mmsc_bic"])


def test_pipeline_oracle_components_reaches_k():
    from bench.common import make_mixture
    from locmom.pipeline import LocalizedMomentsClustering
    X, y, mu, _ = make_mixture(n=4000, k=4, d=2, eps=0.05, overlap_pairs=1, seed=2)
    m = LocalizedMomentsClustering(random_state=0, n_components=4).fit(X)
    assert m.n_components_ == 4
    m2 = LocalizedMomentsClustering(random_state=0, max_components=12).fit(X)
    assert 2 <= m2.n_components_ <= 12
