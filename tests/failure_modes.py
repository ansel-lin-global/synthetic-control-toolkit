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


def select_on_post_period(p, grid):
    """Pick the setting whose synthetic path fits the treated unit best after treatment."""
    from synthetic_control.estimator import estimate
    from synthetic_control.synth import COVARIATES

    best, best_mse = None, np.inf
    for params in grid:
        e = estimate(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **params)
        post = e.path.index >= p.treatment_time
        mse = float(np.mean(e.path.loc[post, "gap_log"] ** 2))
        if mse < best_mse:
            best, best_mse = e, mse
    return best
