import numpy as np
import pytest

from synthetic_control import placebo as placebo_module
from synthetic_control.placebo import in_time_placebo, placebo_test
from synthetic_control.synth import COVARIATES, generate


def _run(p, **kw):
    return placebo_test(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **kw)


def test_the_treated_unit_is_never_in_a_placebo_donor_pool(monkeypatch):
    p = generate("effect", seed=0, n_donors=8)
    seen = []
    real = placebo_module.estimate

    def spy(panel, predictors, treated_unit, *a, **kw):
        seen.append((treated_unit, set(panel["unit"])))
        return real(panel, predictors, treated_unit, *a, **kw)

    monkeypatch.setattr(placebo_module, "estimate", spy)
    _run(p)
    placebo_pools = [units for unit, units in seen if unit != p.treated_unit]
    assert len(placebo_pools) == 8
    assert all(p.treated_unit not in units for units in placebo_pools)


def test_p_value_is_a_rank_and_cannot_go_below_one_over_units_plus_one():
    p = generate("effect", seed=0, n_donors=9, effect=0.3)
    r = _run(p)
    assert r.n_used == 9
    assert r.min_p_value == pytest.approx(1 / 10)
    assert r.p_value == pytest.approx(r.min_p_value)  # a large effect ranks first
    assert r.p_value >= r.min_p_value


def test_no_effect_is_not_ranked_first_by_construction():
    ranks = []
    for seed in range(15):
        p = generate("null", seed=seed, n_donors=9)
        ranks.append(_run(p).p_value)
    assert np.mean(np.array(ranks) <= 0.1) < 0.3


def test_units_that_cannot_be_fitted_are_listed_not_skipped(monkeypatch):
    p = generate("effect", seed=0, n_donors=8)
    real = placebo_module.estimate

    def flaky(panel, predictors, treated_unit, *a, **kw):
        if treated_unit == "donor_03":
            raise ValueError("synthetic failure")
        return real(panel, predictors, treated_unit, *a, **kw)

    monkeypatch.setattr(placebo_module, "estimate", flaky)
    r = _run(p)
    row = r.placebos.set_index("unit").loc["donor_03"]
    assert row["status"].startswith("failed") and "synthetic failure" in row["status"]
    assert r.n_used == 7
    assert r.min_p_value == pytest.approx(1 / 8)


def test_a_pre_fit_filter_drops_poorly_fitted_placebo_units_from_the_ranking():
    p = generate("effect", seed=0, n_donors=12)
    open_ = _run(p)
    strict = _run(p, max_pre_rmse_ratio=2.0)
    assert strict.n_used < open_.n_used
    dropped = strict.placebos[strict.placebos["status"].str.startswith("dropped")]
    assert len(dropped) == open_.n_used - strict.n_used
    assert (dropped["pre_rmse"] > 2.0 * strict.treated_pre_rmse).all()


def test_in_time_placebo_finds_nothing_before_the_intervention():
    estimates = [
        in_time_placebo(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
        for p in (generate("effect", seed=s) for s in range(5))
    ]
    assert np.max(np.abs(estimates)) < 0.05


def test_without_any_usable_placebo_unit_there_is_no_p_value():
    p = generate("effect", seed=0, n_donors=3)
    with pytest.raises(ValueError, match="placebo"):
        _run(p, max_pre_rmse_ratio=1e-9)
