"""Each naive approach, run against the design that replaces it."""

import numpy as np
import pytest

from synthetic_control.estimator import estimate
from synthetic_control.synth import COVARIATES, generate
from synthetic_control.weights import fit_weights, synthetic_outcome

from .failure_modes import naive_att_log, ols_weights

SEEDS = range(20)
N_PRE = 24  # close to the 20 donors: the regime where unconstrained regression breaks


def _post_rmse(p, syn):
    post = syn.index >= p.treatment_time
    return float(np.sqrt(np.mean((syn[post] - p.counterfactual_log[post]) ** 2)))


def _wide(p):
    return p.panel.pivot(index="time", columns="unit", values="log_outcome")


@pytest.fixture(scope="module")
def runs():
    out = []
    for seed in SEEDS:
        p = generate("effect", seed=seed, n_pre=N_PRE)
        fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
        wide = _wide(p)
        pre = wide.index < p.treatment_time
        w_ols = ols_weights(
            wide.loc[pre, p.donors].to_numpy(), wide.loc[pre, p.treated_unit].to_numpy()
        )
        out.append(
            {
                "convex": _post_rmse(p, synthetic_outcome(p.panel, fit.donors, fit.weights)),
                "ols": _post_rmse(p, synthetic_outcome(p.panel, p.donors, w_ols)),
                "ols_w": w_ols,
            }
        )
    return out


def test_unconstrained_regression_extrapolates_out_of_sample(runs):
    convex_wins = sum(r["convex"] < r["ols"] for r in runs)
    assert convex_wins >= 17
    assert np.median([r["ols"] for r in runs]) > 1.8 * np.median([r["convex"] for r in runs])


def test_unconstrained_regression_needs_weights_outside_zero_one(runs):
    assert all((r["ols_w"] < 0).any() for r in runs)


def test_plain_fit_reports_a_spurious_effect_when_treated_is_larger_than_every_donor():
    errors_naive, errors_shifted = [], []
    for seed in SEEDS:
        p = generate("outside_hull", seed=seed, effect=0.10)
        naive = naive_att_log(p)
        shifted = estimate(
            p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES
        ).att_log
        errors_naive.append(abs(naive - 0.10))
        errors_shifted.append(abs(shifted - 0.10))
    assert min(errors_naive) > 0.5
    assert max(errors_shifted) < 0.05
