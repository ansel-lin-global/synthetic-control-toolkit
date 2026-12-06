import numpy as np
import pandas as pd
import pytest

from synthetic_control.synth import COVARIATES, SCENARIOS, generate
from synthetic_control.weights import fit_weights, synthetic_outcome


def _frames(X, y, P, p):
    """Build panel/predictor frames from matrices: X (T, J), y (T,), P (K, J), p (K,)."""
    T, J = X.shape
    times = pd.date_range("2020-01-01", periods=T + 4, freq="MS")
    donors = [f"d{j}" for j in range(J)]
    levels = np.vstack([X, np.full((4, J), 0.0)])
    y_full = np.concatenate([y, np.zeros(4)])
    wide = pd.DataFrame(np.column_stack([levels, y_full]), index=times, columns=[*donors, "t"])
    panel = (
        wide.rename_axis("time")
        .reset_index()
        .melt("time", var_name="unit", value_name="log_outcome")
    )
    cols = COVARIATES[: P.shape[0]]
    rows = []
    for j, u in enumerate([*donors, "t"]):
        vec = P[:, j] if j < J else p
        for tt in times:
            rows.append({"unit": u, "time": tt, **dict(zip(cols, vec, strict=True))})
    return panel, pd.DataFrame(rows), donors, times[T], cols


def test_recovers_true_weights_when_treated_is_an_exact_convex_combination():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    P = rng.normal(size=(3, 8))
    w_true = np.array([0.5, 0.0, 0.3, 0.0, 0.2, 0.0, 0.0, 0.0])
    panel, preds, donors, t0, cols = _frames(X, X @ w_true, P, P @ w_true)
    fit = fit_weights(panel, preds, "t", t0, cols)
    assert fit.donors == donors
    assert np.allclose(fit.weights, w_true, atol=1e-4)
    assert fit.pre_outcome_rmse < 1e-4 and fit.converged


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_weights_are_a_probability_vector_and_the_optimiser_converges(scenario):
    p = generate(scenario, seed=0)
    fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    assert np.isclose(fit.weights.sum(), 1.0)
    assert (fit.weights >= 0).all() and (fit.weights <= 1).all()
    assert fit.converged


def test_weights_do_not_depend_on_the_units_of_outcome_or_covariates():
    p = generate("effect", seed=1)
    base = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    panel = p.panel.assign(log_outcome=p.panel["log_outcome"] * 7 + 3)
    preds = p.predictors.assign(**{c: p.predictors[c] * 100 - 5 for c in COVARIATES})
    scaled = fit_weights(panel, preds, p.treated_unit, p.treatment_time, COVARIATES)
    assert np.allclose(base.weights, scaled.weights, atol=1e-4)


def test_covariate_balance_gets_more_weight_with_a_larger_lambda():
    p = generate("effect", seed=2)
    lo = fit_weights(
        p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, cov_lambda=0.01
    )
    hi = fit_weights(
        p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, cov_lambda=100.0
    )
    assert np.abs(hi.covariate_gap).sum() < np.abs(lo.covariate_gap).sum()
    assert hi.pre_outcome_rmse >= lo.pre_outcome_rmse


def test_donor_list_is_respected():
    p = generate("effect", seed=0)
    subset = p.donors[:6]
    fit = fit_weights(
        p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, donors=subset
    )
    assert fit.donors == subset and len(fit.weights) == 6


def test_unknown_treated_unit_and_incomplete_panel_are_rejected():
    p = generate("effect", seed=0)
    with pytest.raises(ValueError, match="treated unit"):
        fit_weights(p.panel, p.predictors, "nobody", p.treatment_time, COVARIATES)
    holes = p.panel.drop(p.panel.index[5])
    with pytest.raises(ValueError, match="balanced"):
        fit_weights(holes, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)


def test_synthetic_outcome_is_the_weighted_donor_average_in_every_period():
    p = generate("effect", seed=0)
    fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    syn = synthetic_outcome(p.panel, fit.donors, fit.weights)
    wide = p.panel.pivot(index="time", columns="unit", values="log_outcome")
    assert syn.index.equals(wide.index)
    assert np.allclose(syn.to_numpy(), wide[fit.donors].to_numpy() @ fit.weights)


def test_post_period_counterfactual_is_close_to_the_truth():
    p = generate("effect", seed=0)
    fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    syn = synthetic_outcome(p.panel, fit.donors, fit.weights)
    post = syn.index >= p.treatment_time
    rmse = float(np.sqrt(np.mean((syn[post] - p.counterfactual_log[post]) ** 2)))
    assert rmse < 0.15
