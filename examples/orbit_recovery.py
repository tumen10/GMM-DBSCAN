"""Orbit recovery under cyclic shifts: the worked example of Section 6 of the paper.

Observations y_i = g_i theta + sigma * noise, with g_i a random cyclic shift. The signal is
identifiable only up to a shift, so the error is measured as the distance between orbits.
"""

import numpy as np

from locmom import cyclic_shift_group, fit_orbit, orbit_distance
from locmom.paper import N, SEC6_CENTERS, SEC6_WIDTHS, SIGMA, THETA

rng = np.random.default_rng(0)
G = cyclic_shift_group(4)
Y = G.mats[G.sample(N, rng)] @ THETA + SIGMA * rng.normal(size=(N, 4))

fit = fit_orbit(Y, SIGMA, G, centers=SEC6_CENTERS, widths=SEC6_WIDTHS, n_starts=10, rng=0)
print("true theta        :", THETA)
print("step 1 (W = I)    :", np.round(fit.x1, 3), f" orbit error {orbit_distance(fit.x1, THETA, G):.4f}")
print("step 2 (W = W2)   :", np.round(fit.x2, 3), f" orbit error {orbit_distance(fit.x2, THETA, G):.4f}")
print(f"LM steps          : {fit.step1.n_steps} then {fit.step2.n_steps}")
