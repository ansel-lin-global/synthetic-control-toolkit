"""Naive approaches kept for comparison. Not part of the package."""

import numpy as np


def ols_weights(X, y):
    """Least squares on donors with no constraint on the weights."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def naive_att_log(p):
    """Plain convex fit on outcome levels, no shift: the gap carries the level difference."""
    from synthetic_control.synth import COVARIATES
    from synthetic_control.weights import fit_weights, synthetic_outcome

    fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    syn = synthetic_outcome(p.panel, fit.donors, fit.weights)
    treated = p.panel[p.panel["unit"] == p.treated_unit].set_index("time")["log_outcome"]
    return float((treated - syn)[treated.index >= p.treatment_time].mean())
