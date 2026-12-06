"""Seeded synthetic panels with a known planted effect.

Outcomes follow a latent-factor model in log space:

    log y_it(0) = alpha_i + sum_k lambda_tk * mu_ik + noise

The treated unit's counterfactual is known exactly, so an estimator can be
scored against the truth. Scenarios isolate the situations where synthetic
control works or breaks:

- ``effect``: treated unit lies inside the donors' convex hull; a lift is planted.
- ``null``: same, with no effect at all.
- ``outside_hull``: treated unit is larger than every donor in every period.
- ``poor_fit``: treated unit is driven by a factor no donor has.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SCENARIOS = ("effect", "null", "outside_hull", "poor_fit")
TREATED_UNIT = "treated"
COVARIATES = ["cov_1", "cov_2", "cov_3"]
N_FACTORS = 3


@dataclass(frozen=True)
class Panel:
    scenario: str
    seed: int
    panel: pd.DataFrame  # unit, time, log_outcome
    predictors: pd.DataFrame  # unit, time, cov_*
    treated_unit: str
    donors: list[str]
    treatment_time: pd.Timestamp
    true_effect: pd.Series  # log-points lift by time, zero before treatment
    counterfactual_log: pd.Series  # treated unit's log outcome without treatment
    loadings: pd.DataFrame  # unit x factor
    true_weights: pd.Series  # donor weights that build the treated unit (hull scenarios)


def _factors(rng, n_periods):
    t = np.arange(n_periods)
    trend = t / n_periods
    season = np.sin(2 * np.pi * t / 12)
    walk = np.cumsum(rng.normal(0, 0.1, n_periods))
    return np.column_stack([trend * 2.0, season * 0.3, walk])


def generate(
    scenario="effect",
    seed=0,
    n_donors=20,
    n_pre=48,
    n_post=12,
    effect=0.10,
    noise=0.02,
):
    """Generate one synthetic panel with a single treated unit.

    ``effect`` is the planted lift in log points (0.10 is about +10.5%); it is
    ignored for ``null``.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")

    rng = np.random.default_rng(seed)
    n_periods = n_pre + n_post
    times = pd.date_range("2020-01-01", periods=n_periods, freq="MS")
    donors = [f"donor_{i:02d}" for i in range(n_donors)]

    lam = _factors(rng, n_periods)
    donor_mu = rng.normal(1.0, 0.3, (n_donors, N_FACTORS))
    donor_alpha = rng.normal(5.0, 0.4, n_donors)

    k = min(5, n_donors)
    chosen = rng.choice(n_donors, size=k, replace=False)
    raw = rng.dirichlet(np.ones(k))
    w = np.zeros(n_donors)
    w[chosen] = raw
    treated_mu = w @ donor_mu
    treated_alpha = w @ donor_alpha

    eps = rng.normal(0, noise, (n_periods, n_donors + 1))
    donor_y = donor_alpha + lam @ donor_mu.T + eps[:, :n_donors]
    treated_base = lam @ treated_mu + eps[:, n_donors]
    if scenario == "outside_hull":
        # Level shift chosen against the realised donors, so the treated unit sits
        # at least a factor of two above every donor in every period.
        treated_alpha = (donor_y.max(axis=1) - treated_base).max() + np.log(2.0)
    treated_cf = treated_alpha + treated_base

    loadings = pd.DataFrame(
        np.vstack([donor_mu, treated_mu]),
        index=[*donors, TREATED_UNIT],
        columns=["trend", "season", "walk"],
    )
    if scenario == "poor_fit":
        g = np.cumsum(rng.normal(0, 0.15, n_periods))
        treated_cf = treated_cf + 1.0 * g
        loadings["treated_only"] = [0.0] * n_donors + [1.0]

    lift = np.where(np.arange(n_periods) >= n_pre, 0.0 if scenario == "null" else effect, 0.0)
    treated_y = treated_cf + lift

    units = [*donors, TREATED_UNIT]
    y = np.column_stack([donor_y, treated_y])
    panel = pd.DataFrame(
        {
            "unit": np.repeat(units, n_periods),
            "time": np.tile(times, len(units)),
            "log_outcome": y.T.ravel(),
        }
    )

    all_mu = np.vstack([donor_mu, treated_mu])
    cov_noise = rng.normal(0, 0.1, (len(units), n_periods, N_FACTORS))
    cov = all_mu[:, None, :] + cov_noise
    predictors = pd.DataFrame(
        {
            "unit": np.repeat(units, n_periods),
            "time": np.tile(times, len(units)),
            **{c: cov[:, :, j].ravel() for j, c in enumerate(COVARIATES)},
        }
    )

    return Panel(
        scenario=scenario,
        seed=seed,
        panel=panel,
        predictors=predictors,
        treated_unit=TREATED_UNIT,
        donors=donors,
        treatment_time=times[n_pre],
        true_effect=pd.Series(lift, index=times, name="true_effect"),
        counterfactual_log=pd.Series(treated_cf, index=times, name="counterfactual_log"),
        loadings=loadings,
        true_weights=pd.Series(w[chosen], index=[donors[i] for i in chosen], name="weight"),
    )
