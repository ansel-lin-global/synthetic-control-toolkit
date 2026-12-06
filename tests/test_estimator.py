import numpy as np
import pytest

from synthetic_control.estimator import estimate
from synthetic_control.synth import COVARIATES, SCENARIOS, generate


def _est(p, **kw):
    return estimate(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **kw)


def test_pre_period_gap_is_zero_on_average_by_construction():
    p = generate("effect", seed=0)
    e = _est(p)
    pre = e.path.index < p.treatment_time
    assert abs(e.path.loc[pre, "gap_log"].mean()) < 1e-9


def test_path_levels_are_the_exponential_of_log_space():
    p = generate("effect", seed=0)
    e = _est(p)
    assert np.allclose(e.path["treated"], np.exp(e.path["treated_log"]))
    assert np.allclose(e.path["synthetic"], np.exp(e.path["synthetic_log"]))
    assert np.allclose(e.path["gap_log"], e.path["treated_log"] - e.path["synthetic_log"])


@pytest.mark.parametrize("seed", range(5))
def test_recovers_the_planted_effect_when_treated_is_inside_the_hull(seed):
    p = generate("effect", seed=seed, effect=0.10)
    assert abs(_est(p).att_log - 0.10) < 0.04


@pytest.mark.parametrize("seed", range(5))
def test_reports_no_effect_on_the_null_scenario(seed):
    assert abs(_est(generate("null", seed=seed)).att_log) < 0.04


@pytest.mark.parametrize("seed", range(5))
def test_recovers_the_planted_effect_when_treated_is_larger_than_every_donor(seed):
    p = generate("outside_hull", seed=seed, effect=0.10)
    assert abs(_est(p).att_log - 0.10) < 0.05


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scaling_the_treated_unit_does_not_change_the_effect(scenario):
    p = generate(scenario, seed=1)
    base = _est(p).att_log
    is_treated = p.panel["unit"] == p.treated_unit
    bigger = p.panel.assign(log_outcome=p.panel["log_outcome"] + np.where(is_treated, 1.5, 0.0))
    e = estimate(bigger, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    assert np.isclose(e.att_log, base, atol=1e-6)
