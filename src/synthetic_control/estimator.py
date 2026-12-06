"""Log-space synthetic control with an intercept shift.

Convex weights cannot reach a treated unit that is larger than every donor: a
plain fit leaves a permanent level gap that continues after treatment and reads
as an effect. Here every unit's pre-period outcome is demeaned for the weight
fit, so only the *shape* of the path is matched, and the pre-period mean
difference is added back as a shift ``c``:

    synthetic_log_t = sum_j w_j * y_jt + c,   c = mean_pre(y_treated - sum_j w_j * y_j)

Outcomes are logs, so ``exp(c)`` is a constant ratio between the treated unit
and its synthetic control: the design is invariant to the treated unit's size.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .weights import OUTCOME, TIME, UNIT, Weights, fit_weights, synthetic_outcome


@dataclass(frozen=True)
class Estimate:
    weights: Weights
    shift: float  # log points
    treatment_time: pd.Timestamp
    path: pd.DataFrame  # index time: treated_log, synthetic_log, gap_log, treated, synthetic

    @property
    def att_log(self):
        """Mean post-treatment gap in log points."""
        post = self.path.index >= self.treatment_time
        return float(self.path.loc[post, "gap_log"].mean())


def estimate(
    panel,
    predictors,
    treated_unit,
    treatment_time,
    covariates,
    donors=None,
    cov_lambda=1.0,
    cov_weights=None,
    l2=0.0,
    entropy=0.0,
):
    t0 = pd.Timestamp(treatment_time)
    w = fit_weights(
        panel,
        predictors,
        treated_unit,
        t0,
        covariates,
        donors=donors,
        cov_lambda=cov_lambda,
        cov_weights=cov_weights,
        center=True,
        l2=l2,
        entropy=entropy,
    )
    syn = synthetic_outcome(panel, w.donors, w.weights)
    treated = panel[panel[UNIT] == treated_unit].set_index(TIME)[OUTCOME].sort_index()
    pre = treated.index < t0
    shift = float((treated[pre] - syn[pre]).mean())
    syn = syn + shift

    path = pd.DataFrame({"treated_log": treated, "synthetic_log": syn})
    path["gap_log"] = path["treated_log"] - path["synthetic_log"]
    path["treated"] = np.exp(path["treated_log"])
    path["synthetic"] = np.exp(path["synthetic_log"])
    return Estimate(weights=w, shift=shift, treatment_time=t0, path=path)
