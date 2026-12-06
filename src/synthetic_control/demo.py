"""End to end on every synthetic scenario: tune, estimate, test, gate, decide."""

import math

from .report import analyze
from .synth import COVARIATES, SCENARIOS, generate

ALPHA = 0.10
EFFECT = 0.10


def main():
    for scenario in SCENARIOS:
        p = generate(scenario, seed=0, effect=EFFECT)
        planted = 0.0 if scenario == "null" else (math.exp(EFFECT) - 1) * 100
        print(
            f"=== scenario: {scenario} ({len(p.donors)} donors, {p.panel['time'].nunique()} periods, "
            f"planted {planted:+.1f}% from {p.treatment_time:%Y-%m}, seed 0) ==="
        )
        r = analyze(
            p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, alpha=ALPHA
        )
        print(r.decision)


if __name__ == "__main__":
    main()
