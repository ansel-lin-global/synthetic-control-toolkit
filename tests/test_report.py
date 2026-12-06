import numpy as np
import pytest

from synthetic_control.report import analyze, trust_gate
from synthetic_control.synth import COVARIATES, generate


def _run(p, **kw):
    return analyze(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **kw)


def test_a_planted_effect_is_reported_inside_its_interval():
    p = generate("effect", seed=0, effect=0.10)
    r = _run(p)
    assert r.trusted and r.decision.startswith("effect")
    lo, hi = r.interval_pct
    assert lo < (np.exp(0.10) - 1) * 100 < hi
    assert r.p_value <= r.alpha and r.min_p_value <= r.alpha
    assert r.cumulative_effect > 0


def test_a_null_panel_reports_no_detectable_effect():
    r = _run(generate("null", seed=0))
    assert r.trusted and r.decision.startswith("no detectable effect")
    lo, hi = r.interval_pct
    assert lo < 0 < hi


def test_a_treated_unit_larger_than_every_donor_is_still_measured():
    p = generate("outside_hull", seed=0, effect=0.10)
    r = _run(p)
    assert r.trusted and r.decision.startswith("effect")
    assert abs(r.effect_pct - (np.exp(0.10) - 1) * 100) < 4


def test_a_treated_unit_driven_by_a_factor_no_donor_has_is_refused():
    r = _run(generate("poor_fit", seed=0))
    assert not r.trusted
    assert r.decision.startswith("cannot conclude")
    assert any("pre-period fit" in reason for reason in r.reasons)


def test_too_few_placebos_cannot_reach_the_requested_level():
    p = generate("effect", seed=0, n_donors=6, effect=0.3)
    r = _run(p, alpha=0.05)
    assert r.min_p_value > 0.05
    assert r.decision.startswith("inconclusive")
    assert "smallest attainable p" in r.decision


def test_a_short_pre_period_is_refused_not_an_error():
    r = _run(generate("effect", seed=0, n_pre=8))
    assert not r.trusted
    assert any("pre-treatment periods" in reason for reason in r.reasons)


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"pre_rmse": 0.5}, "pre-period fit"),
        ({"n_pre": 6}, "pre-treatment periods"),
        ({"effective_donors": 1.2}, "effective donors"),
        ({"converged": False}, "converge"),
    ],
)
def test_each_gate_condition_refuses_on_its_own(kwargs, fragment):
    ok = {"pre_rmse": 0.02, "n_pre": 48, "effective_donors": 5.0, "converged": True}
    assert trust_gate(**ok) == []
    reasons = trust_gate(**{**ok, **kwargs})
    assert len(reasons) == 1 and fragment in reasons[0]
