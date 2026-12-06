"""Choose regularisation from the pre-treatment period only.

Selecting by how well a setting explains the treated unit *after* treatment lets
the effect leak into the choice: the setting that absorbs the effect looks best.
Here every candidate is scored by rolling-origin validation inside the pre period:
fit on the periods before an origin, predict the next ``horizon`` periods, repeat
at several origins. The post period is never read.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimator import estimate
from .weights import TIME

MIN_PRE_PERIODS = 12

# Ordered from least to most regularised; ties go to the earlier entry. The backtest in
# ADR 003 shows tuning cov_lambda or adding an entropy penalty does not pay for itself.
DEFAULT_GRID = [{"cov_lambda": 1.0, "l2": l2} for l2 in (0.0, 0.01, 0.1, 1.0)]


@dataclass(frozen=True)
class Selection:
    params: dict
    scores: np.ndarray  # mean holdout RMSE (log points), aligned with the grid


def _origins(n_pre, n_folds, horizon):
    first = (n_pre + 1) // 2
    last = n_pre - horizon
    return sorted({int(round(x)) for x in np.linspace(first, last, n_folds)})


def select_params(
    panel,
    predictors,
    treated_unit,
    treatment_time,
    covariates,
    grid=None,
    donors=None,
    n_folds=4,
):
    grid = DEFAULT_GRID if grid is None else grid
    t0 = pd.Timestamp(treatment_time)
    pre = panel[panel[TIME] < t0]
    times = np.sort(pre[TIME].unique())
    n_pre = len(times)
    if n_pre < MIN_PRE_PERIODS:
        raise ValueError(f"need at least {MIN_PRE_PERIODS} pre-treatment periods to tune")

    horizon = max(3, n_pre // 8)
    origins = _origins(n_pre, n_folds, horizon)

    scores = np.zeros(len(grid))
    for k, params in enumerate(grid):
        sq = []
        for o in origins:
            e = estimate(
                pre, predictors, treated_unit, times[o], covariates, donors=donors, **params
            )
            window = e.path.index[(e.path.index >= times[o])][:horizon]
            sq.append(np.mean(e.path.loc[window, "gap_log"].to_numpy() ** 2))
        scores[k] = float(np.sqrt(np.mean(sq)))
    return Selection(params=grid[int(np.argmin(scores))], scores=scores)
