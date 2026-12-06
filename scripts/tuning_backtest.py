"""Which penalties earn their place, and what selecting on the post period costs (ADR 003)."""

import sys
from itertools import product

import numpy as np

from synthetic_control.estimator import estimate
from synthetic_control.synth import COVARIATES, generate
from synthetic_control.tuning import select_params

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
# The full candidate set, ordered from least to most regularised.
FULL_GRID = [
    {"cov_lambda": c, "l2": l2, "entropy": en}
    for l2, en, c in product([0.0, 0.01, 0.1, 1.0], [0.0, 0.01, 0.1], [0.0, 0.1, 1.0, 10.0])
]
FIXED = {"cov_lambda": 1.0, "l2": 0.0, "entropy": 0.0}
FAMILIES = {
    "fixed (cov_lambda = 1)": lambda c: c == FIXED,
    "cov_lambda only": lambda c: c["l2"] == 0 and c["entropy"] == 0,
    "+ l2": lambda c: c["entropy"] == 0,
    "l2 only (shipped grid)": lambda c: c["cov_lambda"] == 1.0 and c["entropy"] == 0,
    "+ entropy": lambda c: c["l2"] == 0,
    "cov_lambda + l2 + entropy": lambda c: True,
}
SETTINGS = [("effect", 24), ("effect", 48), ("outside_hull", 24)]


def _fit(p, params):
    return estimate(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, **params)


def _post_rmse(p, e):
    post = e.path.index >= p.treatment_time
    return float(
        np.sqrt(np.mean((e.path.loc[post, "synthetic_log"] - p.counterfactual_log[post]) ** 2))
    )


def penalties():
    print(
        f"{N_SEEDS} seeds; median post-period RMSE of the synthetic path against the true counterfactual (log points)"
    )
    print("| family | " + " | ".join(f"{s}, {n} pre" for s, n in SETTINGS) + " |")
    print("|---|" + "---|" * len(SETTINGS))
    rows = {name: [] for name in FAMILIES}
    for scenario, n_pre in SETTINGS:
        acc = {name: [] for name in FAMILIES}
        for seed in range(N_SEEDS):
            p = generate(scenario, seed=seed, n_pre=n_pre)
            sel = select_params(
                p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, grid=FULL_GRID
            )
            for name, keep in FAMILIES.items():
                idx = [i for i, c in enumerate(FULL_GRID) if keep(c)]
                best = idx[int(np.argmin(sel.scores[idx]))]
                acc[name].append(_post_rmse(p, _fit(p, FULL_GRID[best])))
        for name in FAMILIES:
            rows[name].append(np.median(acc[name]))
    for name in FAMILIES:
        print(f"| {name} | " + " | ".join(f"{v:.4f}" for v in rows[name]) + " |")


def leakage():
    print()
    print(
        f"{N_SEEDS} seeds, effect scenario, 24 pre periods, planted +0.10; bias = estimated minus planted (log points)"
    )
    print("| selection | mean bias | seeds with estimate below the planted effect |")
    print("|---|---|---|")
    out = {"pre-period holdout": [], "post-period fit": [], "fixed (cov_lambda = 1)": []}
    for seed in range(N_SEEDS):
        p = generate("effect", seed=seed, n_pre=24, effect=0.10)
        sel = select_params(
            p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, grid=FULL_GRID
        )
        fits = [_fit(p, c) for c in FULL_GRID]
        post = fits[0].path.index >= p.treatment_time
        post_mse = [np.mean(f.path.loc[post, "gap_log"] ** 2) for f in fits]
        out["pre-period holdout"].append(_fit(p, sel.params).att_log - 0.10)
        out["post-period fit"].append(fits[int(np.argmin(post_mse))].att_log - 0.10)
        out["fixed (cov_lambda = 1)"].append(_fit(p, FIXED).att_log - 0.10)
    for name, v in out.items():
        v = np.array(v)
        print(f"| {name} | {v.mean():+.4f} | {int((v < 0).sum())} of {len(v)} |")


if __name__ == "__main__":
    penalties()
    leakage()
