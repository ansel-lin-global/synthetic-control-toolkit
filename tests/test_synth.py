import numpy as np
import pandas as pd
import pytest

from synthetic_control.synth import SCENARIOS, generate


def test_same_seed_gives_byte_identical_data():
    a = generate("effect", seed=3)
    b = generate("effect", seed=3)
    assert a.panel.to_csv() == b.panel.to_csv()
    assert a.predictors.to_csv() == b.predictors.to_csv()
    assert generate("effect", seed=4).panel.to_csv() != a.panel.to_csv()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_panel_shape_and_columns(scenario):
    p = generate(scenario, seed=0, n_donors=15, n_pre=40, n_post=10)
    assert list(p.panel.columns) == ["unit", "time", "log_outcome"]
    assert p.panel["unit"].nunique() == 16
    assert p.panel["time"].nunique() == 50
    assert p.treated_unit not in p.donors and len(p.donors) == 15
    assert pd.Timestamp(p.treatment_time) == sorted(p.panel["time"].unique())[40]
    assert set(p.predictors["unit"]) == set(p.panel["unit"])
    assert not p.panel.isna().any().any()


def test_effect_is_planted_only_after_treatment():
    p = generate("effect", seed=0, effect=0.10)
    pre = p.true_effect.index < p.treatment_time
    assert (p.true_effect[pre] == 0).all()
    assert np.allclose(p.true_effect[~pre], 0.10)
    treated = p.panel[p.panel["unit"] == p.treated_unit].set_index("time")["log_outcome"]
    assert np.allclose(treated - p.counterfactual_log, p.true_effect)


@pytest.mark.parametrize("seed", range(5))
def test_null_has_exactly_zero_effect(seed):
    p = generate("null", seed=seed)
    assert (p.true_effect == 0).all()
    treated = p.panel[p.panel["unit"] == p.treated_unit].set_index("time")["log_outcome"]
    assert np.array_equal(treated.to_numpy(), p.counterfactual_log.to_numpy())


@pytest.mark.parametrize("seed", range(10))
def test_outside_hull_treated_exceeds_every_donor_before_treatment(seed):
    p = generate("outside_hull", seed=seed)
    wide = p.panel.pivot(index="time", columns="unit", values="log_outcome")
    pre = wide[wide.index < p.treatment_time]
    assert (pre[p.treated_unit] > pre[p.donors].max(axis=1)).all()


def test_in_hull_scenarios_are_not_outside_hull():
    p = generate("effect", seed=0)
    wide = p.panel.pivot(index="time", columns="unit", values="log_outcome")
    pre = wide[wide.index < p.treatment_time]
    assert not (pre[p.treated_unit] > pre[p.donors].max(axis=1)).all()


def test_in_hull_treated_loadings_are_a_convex_combination_of_donors():
    p = generate("effect", seed=0)
    w = p.true_weights
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all() and (w > 0).sum() >= 2
    expected = (p.loadings.loc[w.index].mul(w, axis=0)).sum()
    assert np.allclose(p.loadings.loc[p.treated_unit], expected)


def test_poor_fit_treated_loads_on_a_factor_no_donor_has():
    p = generate("poor_fit", seed=0)
    extra = p.loadings["treated_only"]
    assert (extra[p.donors] == 0).all()
    assert extra[p.treated_unit] != 0
    for s in ("effect", "null", "outside_hull"):
        assert "treated_only" not in generate(s, seed=0).loadings.columns


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="scenario"):
        generate("nope")
