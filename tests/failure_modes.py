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


def contaminated_placebo(p):
    """Placebo ranking where every placebo pool still contains the treated unit.

    Returns (p_value, mean placebo ratio).
    """
    import pandas as pd

    from synthetic_control.estimator import estimate
    from synthetic_control.synth import COVARIATES

    t0 = pd.Timestamp(p.treatment_time)

    def ratio(unit, donors):
        e = estimate(p.panel, p.predictors, unit, t0, COVARIATES, donors=donors)
        gap = e.path["gap_log"].to_numpy()
        pre = e.path.index < t0
        return np.sqrt(np.mean(gap[~pre] ** 2)) / np.sqrt(np.mean(gap[pre] ** 2))

    everyone = [*p.donors, p.treated_unit]
    treated = ratio(p.treated_unit, p.donors)
    placebos = [ratio(u, [d for d in everyone if d != u]) for u in p.donors]
    p_value = float((1 + sum(r >= treated for r in placebos)) / (1 + len(placebos)))
    return p_value, float(np.mean(placebos))
