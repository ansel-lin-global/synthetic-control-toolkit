"""Placebo inference: is the treated unit's post/pre error ratio unusual?

Every donor is treated as if it had received the intervention, with the *other
donors* as its pool. The treated unit is never in a placebo pool: its post period
contains the effect, which would inflate every placebo ratio and cost power. The
p-value is the rank of the treated unit's ratio among the placebo ratios,

    p = (1 + #{placebo ratio >= treated ratio}) / (1 + number of placebos used),

so with J usable placebos the smallest attainable p-value is 1 / (J + 1). That
floor is reported. Placebo units that cannot be fitted, did not converge, or fit
the pre period much worse than the treated unit are listed with the reason, not
silently skipped, because they change the denominator.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimator import Estimate, estimate
from .weights import TIME, UNIT


@dataclass(frozen=True)
class PlaceboResult:
    treated_pre_rmse: float
    treated_post_rmse: float
    treated_ratio: float
    placebos: pd.DataFrame  # unit, pre_rmse, post_rmse, ratio, att_log, status
    p_value: float
    min_p_value: float
    n_used: int
    estimate: Estimate  # the treated unit's own estimate


def _errors(path, t0):
    pre = path.index < t0
    gap = path["gap_log"].to_numpy()
    return (
        float(np.sqrt(np.mean(gap[pre] ** 2))),
        float(np.sqrt(np.mean(gap[~pre] ** 2))),
    )


def placebo_test(
    panel,
    predictors,
    treated_unit,
    treatment_time,
    covariates,
    donors=None,
    max_pre_rmse_ratio=None,
    **params,
):
    """Rank the treated unit's post/pre RMSE ratio among in-space placebos.

    ``max_pre_rmse_ratio`` drops placebo units whose pre-period RMSE exceeds that
    multiple of the treated unit's. ``params`` (``cov_lambda``, ``l2``, ...) are
    applied identically to the treated unit and to every placebo.
    """
    t0 = pd.Timestamp(treatment_time)
    main = estimate(panel, predictors, treated_unit, t0, covariates, donors=donors, **params)
    pre_t, post_t = _errors(main.path, t0)
    ratio_t = post_t / pre_t

    pool = list(main.weights.donors)
    clean_panel = panel[panel[UNIT] != treated_unit]
    clean_preds = predictors[predictors[UNIT] != treated_unit]

    rows = []
    for u in pool:
        others = [d for d in pool if d != u]
        try:
            e = estimate(clean_panel, clean_preds, u, t0, covariates, donors=others, **params)
            if not e.weights.converged:
                raise ValueError("optimizer did not converge")
        except (ValueError, KeyError) as exc:
            rows.append(
                {
                    "unit": u,
                    "pre_rmse": np.nan,
                    "post_rmse": np.nan,
                    "ratio": np.nan,
                    "att_log": np.nan,
                }
                | {"status": f"failed: {exc}"}
            )
            continue
        pre, post = _errors(e.path, t0)
        status = "used"
        if max_pre_rmse_ratio is not None and pre > max_pre_rmse_ratio * pre_t:
            status = "dropped: poor pre-period fit"
        rows.append(
            {
                "unit": u,
                "pre_rmse": pre,
                "post_rmse": post,
                "ratio": post / pre,
                "att_log": e.att_log,
                "status": status,
            }
        )

    table = pd.DataFrame(
        rows, columns=["unit", "pre_rmse", "post_rmse", "ratio", "att_log", "status"]
    )
    used = table[table["status"] == "used"]
    if used.empty:
        raise ValueError("no usable placebo units")
    n = len(used)
    return PlaceboResult(
        treated_pre_rmse=pre_t,
        treated_post_rmse=post_t,
        treated_ratio=ratio_t,
        placebos=table,
        p_value=float((1 + (used["ratio"] >= ratio_t).sum()) / (1 + n)),
        min_p_value=1.0 / (1 + n),
        n_used=n,
        estimate=main,
    )


def in_time_placebo(
    panel, predictors, treated_unit, treatment_time, covariates, lead=None, donors=None, **params
):
    """Pretend treatment began ``lead`` periods early, using the pre period only.

    Returns the mean log gap after the fake date; it should be near zero.
    """
    t0 = pd.Timestamp(treatment_time)
    pre = panel[panel[TIME] < t0]
    times = np.sort(pre[TIME].unique())
    lead = max(3, len(times) // 4) if lead is None else lead
    if len(times) - lead < 3:
        raise ValueError("pre period too short for an in-time placebo")
    e = estimate(
        pre, predictors, treated_unit, times[len(times) - lead], covariates, donors=donors, **params
    )
    return e.att_log
