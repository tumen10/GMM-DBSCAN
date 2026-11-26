"""Every deterministic number printed in the paper, checked against the implementation."""

import numpy as np
import pytest
from scipy.special import logsumexp

from locmom.core import log_window_means, width_ratio, product_windows
from locmom.orbit import (cyclic_shift_group, plane_rotation_group, orbit_log_psi, log_F,
                          plane_rotation_log_psi_exact, exact_model_cov_scaled)

SEC6_CENTERS = np.array([
    [2, 0, 0, 0], [1.2, 1.6, 0.1, 0.2], [-0.2, 2.6, 0.6, 0.4], [0.1, 0.7, 2.4, 0.5],
    [0.3, -0.2, 0.9, 2.7], [0.9, 0.4, -0.4, 0.5], [-0.5, 0.7, 1.5, 0.2],
    [0.8, 0.4, 1.1, -0.4], [0.1, 1.1, 0.7, 1.8]], float)
THETA = np.array([3.0, 1.0, 0.0, 0.0])
SIGMA = 0.5


def psi(x, centers, widths, sigma, group):
    return np.exp(orbit_log_psi(x, centers, widths, sigma, group, with_grad=False))


def test_section2_window_mean_example():
    # b = 0, s = 1, observations 0, 1, 2  ->  Z = (1 + e^{-1/2} + e^{-2}) / 3 = 0.581
    Z = np.exp(log_window_means(np.array([[0.0], [1.0], [2.0]]), np.zeros((1, 1)), np.array([1.0])))
    assert Z[0] == pytest.approx(0.581, abs=5e-4)


@pytest.mark.parametrize("d, ratio", [(2, 0.76), (4, 1.11), (32, 2.37)])
def test_section51_width_rule(d, ratio):
    assert width_ratio(d) == pytest.approx(ratio, abs=5e-3)


def test_section52_lse():
    assert logsumexp([-1000.0, -1001.0]) == pytest.approx(-999.687, abs=1e-3)


def test_section62_conditional_means_table2():
    G = cyclic_shift_group(4)
    b1 = SEC6_CENTERS[0]
    expected = [0.287571, 0.002367, 0.002367, 0.011722]
    for h, e in enumerate(expected):
        assert np.exp(log_F(G.mats[h] @ THETA, b1, 1.0, SIGMA)) == pytest.approx(e, abs=1e-6)
    assert G.mats[1] @ THETA == pytest.approx([0, 3, 1, 0])  # right cyclic shift


def test_section62_psi1_and_V11():
    G = cyclic_shift_group(4)
    p = psi(THETA, SEC6_CENTERS[:1], np.array([1.0]), SIGMA, G)
    assert p[0] == pytest.approx(0.076006, abs=1e-6)
    p_half = psi(THETA, SEC6_CENTERS[:1], np.array([1 / np.sqrt(2)]), SIGMA, G)
    V11 = p_half[0] - p[0] ** 2
    assert V11 == pytest.approx(0.023673, abs=1e-6)
    assert np.sqrt(V11 / 2000) == pytest.approx(0.00344, abs=1e-5)
    # the same number from the general product-window covariance
    V = exact_model_cov_scaled(THETA, SEC6_CENTERS, np.ones(9), SIGMA, G, zeta=0.0)
    assert V[0, 0] == pytest.approx(0.023673, abs=1e-6)


def test_section63_second_window_separates_permutation():
    G = cyclic_shift_group(4)
    x_prime = np.array([3.0, 0.0, 0.0, 1.0])
    p_t = psi(THETA, SEC6_CENTERS[:2], np.ones(2), SIGMA, G)
    p_x = psi(x_prime, SEC6_CENTERS[:2], np.ones(2), SIGMA, G)
    assert p_t[0] == pytest.approx(p_x[0], abs=1e-12)      # window 1 cannot tell them apart
    assert p_t[1] == pytest.approx(0.069700, abs=1e-6)
    assert p_x[1] == pytest.approx(0.086260, abs=1e-6)


def test_section332_circle_quadrature():
    x, b, s, sig = np.array([1.0, 0.0]), np.array([[0.90, 0.58]]), np.array([0.27]), 0.23
    assert np.exp(log_F(x, b[0], 0.27, sig)) == pytest.approx(0.146257, abs=1e-6)
    four = psi(x, b, s, sig, plane_rotation_group(4))[0]
    assert four == pytest.approx(0.03944, abs=1e-5)
    exact = np.exp(plane_rotation_log_psi_exact(1.0, b, s, sig))[0]
    assert exact == pytest.approx(0.07891, abs=1e-5)
    assert psi(x, b, s, sig, plane_rotation_group(8))[0] == pytest.approx(0.07840, abs=1e-5)
    err16 = abs(psi(x, b, s, sig, plane_rotation_group(16))[0] - exact)
    assert err16 == pytest.approx(3.4e-7, rel=0.05)


def test_section42_local_identifiability():
    G = plane_rotation_group(4)
    theta = np.array([1.0, 0.4])
    centers = np.array([[0.95, 0.35], [-1.25, 0.12]])
    lp, g = orbit_log_psi(theta, centers, np.full(2, 0.45), 0.5, G)
    grad = np.exp(lp)[:, None] * g
    assert grad[0] == pytest.approx([-0.06151, -0.02872], abs=1e-5)
    assert grad[1] == pytest.approx([-0.00415, -0.05407], abs=1e-5)
    assert np.linalg.det(grad) == pytest.approx(0.00321, abs=1e-5)


def test_section64_V12():
    # V_12 = eta_12 * u_12 - z1 z2 with s12 = 1/sqrt2, b12 = (b1+b2)/2, eta12 = exp(-|b1-b2|^2/4)
    b_jk, s_jk, log_eta = product_windows(SEC6_CENTERS[:2], np.ones(2))
    assert s_jk[0, 1] == pytest.approx(1 / np.sqrt(2))
    assert b_jk[0, 1] == pytest.approx(SEC6_CENTERS[:2].mean(0))
    assert np.exp(log_eta[0, 1]) == pytest.approx(np.exp(-np.sum((SEC6_CENTERS[0] - SEC6_CENTERS[1]) ** 2) / 4))


def test_invariance_and_jacobian():
    rng = np.random.default_rng(0)
    G = cyclic_shift_group(4)
    x = rng.normal(size=4)
    widths = rng.uniform(0.6, 1.5, size=9)
    lp, g = orbit_log_psi(x, SEC6_CENTERS, widths, SIGMA, G)
    for h in range(4):
        assert np.allclose(orbit_log_psi(G.mats[h] @ x, SEC6_CENTERS, widths, SIGMA, G, False), lp, atol=1e-12)
    t = 1e-6
    fd = np.stack([(orbit_log_psi(x + t * e, SEC6_CENTERS, widths, SIGMA, G, False)
                    - orbit_log_psi(x - t * e, SEC6_CENTERS, widths, SIGMA, G, False)) / (2 * t)
                   for e in np.eye(4)], axis=1)
    assert np.max(np.abs(fd - g)) < 1e-7
