"""locmom: the method of localized moments.

Robust Gaussian mixtures from Gaussian-window moments (HDBSCAN partition, two-step moment fit
with a uniform background, k chosen by MMSC-BIC), and orbit recovery under group actions.
"""

from .gmm_moments import fit_blob
from .orbit import cyclic_shift_group, fit_orbit, orbit_distance, plane_rotation_group
from .pipeline import LocalizedMomentsClustering

__version__ = "0.2.0"

__all__ = ["LocalizedMomentsClustering", "fit_blob", "fit_orbit", "orbit_distance",
           "cyclic_shift_group", "plane_rotation_group", "__version__"]
