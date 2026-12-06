"""Naive approaches kept for comparison. Not part of the package."""

import numpy as np


def ols_weights(X, y):
    """Least squares on donors with no constraint on the weights."""
    return np.linalg.lstsq(X, y, rcond=None)[0]
