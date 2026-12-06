"""Bias of the effect estimate with and without the log-space shift (ADR 002)."""

import numpy as np

from synthetic_control.estimator import estimate
from synthetic_control.synth import COVARIATES, SCENARIOS, generate
from tests.failure_modes import naive_att_log

N_SEEDS = 40
EFFECT = 0.10


def main():
    print(f"{N_SEEDS} seeds; bias = estimated minus planted mean post effect (log points)")
    print(
        "| scenario | planted | plain fit: median bias | plain fit: worst | shifted: median bias | shifted: worst |"
    )
    print("|---|---|---|---|---|---|")
    for scenario in SCENARIOS:
        planted = 0.0 if scenario == "null" else EFFECT
        plain, shifted = [], []
        for seed in range(N_SEEDS):
            p = generate(scenario, seed=seed, effect=EFFECT)
            plain.append(naive_att_log(p) - planted)
            e = estimate(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
            shifted.append(e.att_log - planted)
        plain, shifted = np.array(plain), np.array(shifted)
        print(
            f"| {scenario} | {planted:+.2f} | {np.median(plain):+.3f} | {np.abs(plain).max():.3f} "
            f"| {np.median(shifted):+.3f} | {np.abs(shifted).max():.3f} |"
        )


if __name__ == "__main__":
    main()
