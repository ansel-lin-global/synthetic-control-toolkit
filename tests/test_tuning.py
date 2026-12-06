import numpy as np
import pytest

from synthetic_control.synth import COVARIATES, generate
from synthetic_control.tuning import DEFAULT_GRID, select_params
from synthetic_control.weights import fit_weights


def _fit(p, **kw):
    return fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **kw)


@pytest.mark.parametrize("penalty", ["l2", "entropy"])
def test_a_large_penalty_pulls_weights_toward_uniform(penalty):
    p = generate("effect", seed=0)
    loose = _fit(p)
    tight = _fit(p, **{penalty: 1e4})
    uniform = np.full(len(p.donors), 1 / len(p.donors))
    assert np.abs(tight.weights - uniform).max() < 0.01
    assert np.abs(loose.weights - uniform).max() > 0.05


def test_penalties_default_to_off():
    p = generate("effect", seed=0)
    assert np.allclose(_fit(p).weights, _fit(p, l2=0.0, entropy=0.0).weights)


def test_selection_returns_a_grid_member_and_scores_every_candidate():
    p = generate("effect", seed=0)
    sel = select_params(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    assert sel.params in DEFAULT_GRID
    assert len(sel.scores) == len(DEFAULT_GRID)
    assert sel.scores.min() == sel.scores[DEFAULT_GRID.index(sel.params)]


def test_selection_never_looks_at_the_post_period():
    p = generate("effect", seed=1)
    pre_only = p.panel[p.panel["time"] < p.treatment_time]
    a = select_params(pre_only, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    rng = np.random.default_rng(0)
    post = p.panel["time"] >= p.treatment_time
    shocked = p.panel.assign(
        log_outcome=p.panel["log_outcome"] + np.where(post, rng.normal(0, 2, len(p.panel)), 0.0)
    )
    b = select_params(shocked, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
    assert a.params == b.params
    assert np.array_equal(a.scores, b.scores)


def test_too_short_a_pre_period_is_rejected():
    p = generate("effect", seed=0, n_pre=8)
    with pytest.raises(ValueError, match="pre-treatment"):
        select_params(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
