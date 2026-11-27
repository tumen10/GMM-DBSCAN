"""Constants of the worked example in Section 6 of the paper (cyclic shifts of length 4)."""

import numpy as np

#: true signal theta = (3, 1, 0, 0)
THETA = np.array([3.0, 1.0, 0.0, 0.0])
#: noise level sigma
SIGMA = 0.5
#: number of observations used in the paper's experiment
N = 2000
#: the J = 9 window centres b_j of Section 6 (all widths s_j = 1)
SEC6_CENTERS = np.array([
    [2, 0, 0, 0], [1.2, 1.6, 0.1, 0.2], [-0.2, 2.6, 0.6, 0.4], [0.1, 0.7, 2.4, 0.5],
    [0.3, -0.2, 0.9, 2.7], [0.9, 0.4, -0.4, 0.5], [-0.5, 0.7, 1.5, 0.2],
    [0.8, 0.4, 1.1, -0.4], [0.1, 1.1, 0.7, 1.8]], float)
SEC6_WIDTHS = np.ones(len(SEC6_CENTERS))
