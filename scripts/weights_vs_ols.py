"""Convex weights vs unconstrained regression, by pre-period length (ADR 001)."""

import numpy as np

from synthetic_control.synth import COVARIATES, generate
from synthetic_control.weights import fit_weights, synthetic_outcome
from tests.failure_modes import ols_weights

N_SEEDS = 40
N_DONORS = 20


def post_rmse(p, syn):
    post = syn.index >= p.treatment_time
    return float(np.sqrt(np.mean((syn[post] - p.counterfactual_log[post]) ** 2)))


def run(n_pre):
    convex, ols, neg = [], [], []
    for seed in range(N_SEEDS):
        p = generate("effect", seed=seed, n_donors=N_DONORS, n_pre=n_pre)
        fit = fit_weights(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
        wide = p.panel.pivot(index="time", columns="unit", values="log_outcome")
        pre = wide.index < p.treatment_time
        w = ols_weights(
            wide.loc[pre, p.donors].to_numpy(), wide.loc[pre, p.treated_unit].to_numpy()
        )
        convex.append(post_rmse(p, synthetic_outcome(p.panel, fit.donors, fit.weights)))
        ols.append(post_rmse(p, synthetic_outcome(p.panel, p.donors, w)))
        neg.append(float((w < 0).sum()))
    return (
        np.median(convex),
        np.median(ols),
        np.mean(np.array(convex) < np.array(ols)),
        np.mean(neg),
    )


def main():
    print(
        f"{N_DONORS} donors, {N_SEEDS} seeds, post-period RMSE against the true counterfactual (log points)"
    )
    print(
        "| pre periods | convex (median) | unconstrained (median) | convex better | negative weights |"
    )
    print("|---|---|---|---|---|")
    for n_pre in (48, 36, 30, 24, 22):
        c, o, win, neg = run(n_pre)
        print(f"| {n_pre} | {c:.3f} | {o:.3f} | {win:.0%} | {neg:.1f} of {N_DONORS} |")


if __name__ == "__main__":
    main()
