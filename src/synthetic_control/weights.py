"""Convex donor weights with outcome and covariate balance on a common scale.

The treated unit's pre-period outcome path is matched by a weighted average of
donors, with weights in [0, 1] summing to one. Weights are chosen to minimise

    mean_t ((y_t - sum_j w_j x_tj) / s_y)^2  +  cov_lambda * mean_k c_k * (p_k - sum_j w_j P_kj)^2

where ``s_y`` is the spread of the donors' pre-period outcomes and each covariate
is z-scored across donors. Both terms are therefore measured in "typical
donor-to-donor differences", so ``cov_lambda = 1`` means equal weight and the
answer does not change if outcome or covariate units are rescaled.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

UNIT, TIME, OUTCOME = "unit", "time", "log_outcome"


@dataclass(frozen=True)
class Weights:
    donors: list[str]
    weights: np.ndarray
    pre_outcome_rmse: float  # in outcome units (log points)
    covariate_gap: np.ndarray  # treated minus synthetic, in donor standard deviations
    converged: bool


def _wide(panel):
    wide = panel.pivot(index=TIME, columns=UNIT, values=OUTCOME).sort_index()
    if wide.isna().any().any() or len(panel) != wide.size:
        raise ValueError("panel must be balanced: every unit needs an outcome in every period")
    return wide


def fit_weights(
    panel,
    predictors,
    treated_unit,
    treatment_time,
    covariates,
    donors=None,
    cov_lambda=1.0,
    cov_weights=None,
    center=False,
    l2=0.0,
    entropy=0.0,
):
    """Fit convex donor weights on the pre-treatment period.

    ``panel`` has columns ``unit``, ``time``, ``log_outcome``; ``predictors`` has
    ``unit``, ``time`` and the ``covariates`` columns. Covariates are averaged
    over the pre period. ``cov_weights`` weights covariates against each other.
    ``l2`` and ``entropy`` penalise distance from uniform weights (sum of squared
    differences, and sum of w log w); both are off by default.
    With ``center=True`` every unit's pre-period outcome is demeaned first, so only
    the shape of the path is matched and not its level (see ``estimator``).
    """
    wide = _wide(panel)
    if treated_unit not in wide.columns:
        raise ValueError(f"treated unit {treated_unit!r} is not in the panel")
    pre = wide[wide.index < pd.Timestamp(treatment_time)]
    if len(pre) < 3:
        raise ValueError("need at least 3 pre-treatment periods")

    donors = [u for u in wide.columns if u != treated_unit] if donors is None else list(donors)
    if not donors:
        raise ValueError("no donor units")

    y = pre[treated_unit].to_numpy()
    X = pre[donors].to_numpy()
    if center:
        y = y - y.mean()
        X = X - X.mean(axis=0)
    s_y = X.std()
    if s_y == 0:
        raise ValueError("donor outcomes have no variation")

    p_pre = predictors[predictors[TIME] < pd.Timestamp(treatment_time)]
    means = p_pre.groupby(UNIT)[list(covariates)].mean()
    mu = means.loc[donors].mean()
    sd = means.loc[donors].std(ddof=0).replace(0.0, 1.0)
    z = (means - mu) / sd
    p = z.loc[treated_unit].to_numpy()
    P = z.loc[donors].to_numpy().T
    c = np.ones(len(covariates)) if cov_weights is None else np.asarray(cov_weights, dtype=float)

    T, K, J = len(y), len(p), len(donors)
    eps = 1e-12

    def loss(w):
        r = (y - X @ w) / s_y
        g = p - P @ w
        return (
            np.mean(r**2)
            + cov_lambda * np.mean(c * g**2)
            + l2 * np.sum((w - 1.0 / J) ** 2)
            + entropy * np.sum(w * np.log(w + eps))
        )

    def grad(w):
        r = (y - X @ w) / s_y
        g = p - P @ w
        return (
            -2 * X.T @ r / (T * s_y)
            - 2 * cov_lambda * P.T @ (c * g) / K
            + 2 * l2 * (w - 1.0 / J)
            + entropy * (np.log(w + eps) + 1.0)
        )

    res = minimize(
        loss,
        np.full(J, 1.0 / J),
        jac=grad,
        bounds=[(0.0, 1.0)] * J,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(J)}],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    w = np.clip(res.x, 0.0, None)
    w = w / w.sum()

    return Weights(
        donors=donors,
        weights=w,
        pre_outcome_rmse=float(np.sqrt(np.mean((y - X @ w) ** 2))),
        covariate_gap=p - P @ w,
        converged=bool(res.success),
    )


def synthetic_outcome(panel, donors, weights):
    """Weighted donor average for every period, in the same units as the outcome."""
    wide = _wide(panel)
    return pd.Series(
        wide[list(donors)].to_numpy() @ np.asarray(weights, dtype=float), index=wide.index
    )
