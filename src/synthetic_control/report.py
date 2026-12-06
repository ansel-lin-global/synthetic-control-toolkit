"""Effect estimate, interval, p-value, and a gate that refuses to conclude.

A point estimate with a clean-looking plot invites a conclusion the data may not
support. Before reporting, the result is checked against four conditions; if any
fails, the decision is "cannot conclude" with the reasons, whatever the p-value.
The thresholds are assumptions backed by the backtest in ADR 005.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .placebo import placebo_test
from .tuning import MIN_PRE_PERIODS, select_params
from .weights import TIME

MAX_PRE_RMSE = 0.10  # log points: the synthetic path may miss the treated one by ~10%
MIN_EFFECTIVE_DONORS = 2.0  # 1 / sum(w^2); below this the "average" is one donor


@dataclass(frozen=True)
class Report:
    alpha: float
    trusted: bool
    reasons: list[str]
    decision: str
    effect_pct: float  # mean post-period effect, percent
    interval_pct: tuple[float, float]  # percent, pre-fit-scaled placebo interval at 1 - alpha
    cumulative_effect: float  # sum of treated minus synthetic over the post period, outcome units
    p_value: float
    min_p_value: float
    n_placebos: int
    pre_rmse: float
    effective_donors: float
    params: dict


def trust_gate(
    pre_rmse,
    n_pre,
    effective_donors,
    converged,
    max_pre_rmse=MAX_PRE_RMSE,
    min_pre_periods=MIN_PRE_PERIODS,
    min_effective_donors=MIN_EFFECTIVE_DONORS,
):
    """Return the reasons the result should not be trusted (empty when it can be)."""
    reasons = []
    if n_pre < min_pre_periods:
        reasons.append(f"only {n_pre} pre-treatment periods (need at least {min_pre_periods})")
    if pre_rmse > max_pre_rmse:
        reasons.append(
            f"pre-period fit is poor (RMSE {pre_rmse:.3f} log points, limit {max_pre_rmse:.3f})"
        )
    if effective_donors < min_effective_donors:
        reasons.append(
            f"weights rest on {effective_donors:.1f} effective donors (need at least "
            f"{min_effective_donors:.1f})"
        )
    if not converged:
        reasons.append("the weight optimiser did not converge")
    return reasons


def _pct(log_points):
    return (math.exp(log_points) - 1.0) * 100.0


def _interval(att_log, treated_pre_rmse, placebo_atts, placebo_pre_rmse, alpha):
    """Estimate plus or minus a rank-quantile of the placebo effects, scaled by pre-fit.

    Each placebo effect is divided by that placebo's pre-period RMSE, so poorly fitted
    placebos do not widen the interval; the quantile is rescaled by the treated unit's
    own pre-period RMSE. With n placebos the quantile is the ceil((1 - alpha)(n + 1))-th
    smallest size, and the interval is unbounded when that rank exceeds n.
    """
    n = len(placebo_atts)
    k = math.ceil((1 - alpha) * (n + 1))
    if k > n:
        return -math.inf, math.inf
    q = float(np.sort(np.abs(placebo_atts / placebo_pre_rmse))[k - 1]) * treated_pre_rmse
    return _pct(att_log - q), _pct(att_log + q)


def _fmt_interval(lo, hi, alpha):
    level = f"{1 - alpha:.0%}"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"unbounded at {level}"
    return f"{lo:+.1f}% to {hi:+.1f}% at {level}"


def analyze(
    panel,
    predictors,
    treated_unit,
    treatment_time,
    covariates,
    donors=None,
    alpha=0.10,
    tune=True,
    **params,
):
    """Estimate, test and gate one treated unit. ``params`` override the fixed defaults."""
    t0 = pd.Timestamp(treatment_time)
    n_pre = int((panel[TIME].drop_duplicates() < t0).sum())
    nan = float("nan")
    if n_pre < MIN_PRE_PERIODS:
        reasons = trust_gate(0.0, n_pre, np.inf, True)
        return Report(
            alpha=alpha,
            trusted=False,
            reasons=reasons,
            decision=f"cannot conclude: {'; '.join(reasons)}",
            effect_pct=nan,
            interval_pct=(nan, nan),
            cumulative_effect=nan,
            p_value=nan,
            min_p_value=nan,
            n_placebos=0,
            pre_rmse=nan,
            effective_donors=nan,
            params={},
        )

    if tune and not params:
        params = select_params(
            panel, predictors, treated_unit, t0, covariates, donors=donors
        ).params
    r = placebo_test(panel, predictors, treated_unit, t0, covariates, donors=donors, **params)
    est = r.estimate
    w = est.weights.weights
    eff_donors = float(1.0 / np.sum(w**2))
    reasons = trust_gate(r.treated_pre_rmse, n_pre, eff_donors, est.weights.converged)

    used = r.placebos[r.placebos["status"] == "used"]
    lo, hi = _interval(
        est.att_log,
        r.treated_pre_rmse,
        used["att_log"].to_numpy(),
        used["pre_rmse"].to_numpy(),
        alpha,
    )
    post = est.path.index >= t0
    cumulative = float((est.path.loc[post, "treated"] - est.path.loc[post, "synthetic"]).sum())
    effect_pct = _pct(est.att_log)
    span = _fmt_interval(lo, hi, alpha)

    if reasons:
        decision = f"cannot conclude: {'; '.join(reasons)}"
    elif r.min_p_value > alpha:
        decision = (
            f"inconclusive: with {r.n_used} placebo units the smallest attainable p is "
            f"{r.min_p_value:.3f}, above the requested level {alpha}; more donors or a looser level "
            f"are needed (estimate {effect_pct:+.1f}%)"
        )
    elif r.p_value <= alpha:
        decision = (
            f"effect {effect_pct:+.1f}% ({span}), p = {r.p_value:.3f}; "
            f"cumulative {cumulative:+,.0f}"
        )
    else:
        decision = (
            f"no detectable effect: estimate {effect_pct:+.1f}% ({span}), p = {r.p_value:.3f}"
        )

    return Report(
        alpha=alpha,
        trusted=not reasons,
        reasons=reasons,
        decision=decision,
        effect_pct=effect_pct,
        interval_pct=(lo, hi),
        cumulative_effect=cumulative,
        p_value=r.p_value,
        min_p_value=r.min_p_value,
        n_placebos=r.n_used,
        pre_rmse=r.treated_pre_rmse,
        effective_donors=eff_donors,
        params=dict(params),
    )
