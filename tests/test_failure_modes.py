"""Each naive approach, run against the design that replaces it."""

import numpy as np
import pytest

from synthetic_control.estimator import estimate
from synthetic_control.placebo import placebo_test
from synthetic_control.report import analyze
from synthetic_control.synth import COVARIATES, generate
from synthetic_control.tuning import select_params
from synthetic_control.weights import fit_weights, synthetic_outcome

from .failure_modes import (
    contaminated_placebo,
    naive_att_log,
    ols_weights,
    select_on_post_period,
)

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


LEAK_GRID = [
    {"cov_lambda": c, "l2": l2, "entropy": en}
    for l2 in (0.0, 0.1, 1.0)
    for en in (0.0, 0.1)
    for c in (0.1, 1.0, 10.0)
]


def test_selecting_regularisation_on_the_post_period_shrinks_the_effect():
    naive, honest = [], []
    for seed in range(12):
        p = generate("effect", seed=seed, n_pre=24, effect=0.10)
        naive.append(select_on_post_period(p, LEAK_GRID).att_log - 0.10)
        sel = select_params(
            p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, grid=LEAK_GRID
        )
        e = estimate(
            p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **sel.params
        )
        honest.append(e.att_log - 0.10)
    assert np.mean(naive) < -0.03
    assert sum(b < 0 for b in naive) >= 9
    assert abs(np.mean(honest)) < 0.015


def test_a_placebo_pool_containing_the_treated_unit_inflates_placebo_ratios():
    clean, dirty = [], []
    for seed in range(12):
        p = generate("effect", seed=seed, n_donors=12, n_pre=36, effect=0.5)
        r = placebo_test(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
        clean.append(r.placebos["ratio"].mean())
        dirty.append(contaminated_placebo(p)[1])
    assert np.mean(dirty) - np.mean(clean) > 0.1
    assert sum(d > c for d, c in zip(dirty, clean, strict=True)) >= 9


def test_without_the_gate_a_poorly_fitted_effect_is_reported_as_no_effect():
    reports = []
    for seed in range(8):
        p = generate("poor_fit", seed=seed, effect=0.10)
        reports.append(
            analyze(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, alpha=0.10)
        )
    assert all(not r.trusted for r in reports)
    # decided on the p-value alone, most of these would read "no detectable effect"
    assert sum(r.p_value > r.alpha for r in reports) >= 5
