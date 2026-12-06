"""Gate thresholds, interval coverage and what the gate prevents (ADR 005)."""

import sys

import numpy as np

from synthetic_control.report import MAX_PRE_RMSE, MIN_EFFECTIVE_DONORS, analyze
from synthetic_control.synth import COVARIATES, SCENARIOS, generate

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
EFFECT = 0.10
TRUE_PCT = (np.exp(EFFECT) - 1) * 100
ALPHA = 0.10


def kind(decision):
    return (
        decision.split(":")[0].split(" ")[0]
        if decision.startswith("effect")
        else decision.split(":")[0]
    )


def analyze_one(scenario, seed, effect):
    p = generate(scenario, seed=seed, effect=effect)
    return analyze(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, alpha=ALPHA)


def main():
    runs = {s: [] for s in SCENARIOS}
    for s in SCENARIOS:
        for seed in range(N_SEEDS):
            p = generate(s, seed=seed, effect=EFFECT)
            r = analyze(
                p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, alpha=ALPHA
            )
            runs[s].append(r)

    print(
        f"{N_SEEDS} seeds per scenario, alpha = {ALPHA}, planted +{EFFECT} log points ({TRUE_PCT:.1f}%), limits: pre RMSE {MAX_PRE_RMSE}, effective donors {MIN_EFFECTIVE_DONORS}"
    )
    print(
        "| scenario | pre RMSE (min / median / max) | effective donors (min / median / max) | refused | effect | no detectable effect |"
    )
    print("|---|---|---|---|---|---|")
    for s, rs in runs.items():
        pre = np.array([r.pre_rmse for r in rs])
        eff = np.array([r.effective_donors for r in rs])
        k = [kind(r.decision) for r in rs]
        print(
            f"| {s} | {pre.min():.3f} / {np.median(pre):.3f} / {pre.max():.3f} "
            f"| {eff.min():.1f} / {np.median(eff):.1f} / {eff.max():.1f} "
            f"| {k.count('cannot conclude')} | {k.count('effect')} | {k.count('no detectable effect')} |"
        )

    print()
    print(f"Interval at {1 - ALPHA:.0%} (placebo effects scaled by pre-fit), trusted runs only")
    print(
        "| scenario | planted | contains the planted effect | median width (points) | p <= alpha and interval contains 0, or the reverse |"
    )
    print("|---|---|---|---|---|")
    weak = [analyze_one("effect", seed, 0.05) for seed in range(N_SEEDS)]
    cases = [
        ("effect", EFFECT, runs["effect"]),
        ("null", 0.0, runs["null"]),
        ("outside_hull", EFFECT, runs["outside_hull"]),
        ("effect", 0.05, weak),
    ]
    for s, planted, rs in cases:
        truth = (np.exp(planted) - 1) * 100
        ok = [r for r in rs if r.trusted]
        hit = np.mean([r.interval_pct[0] <= truth <= r.interval_pct[1] for r in ok])
        width = np.median([r.interval_pct[1] - r.interval_pct[0] for r in ok])
        clash = np.mean(
            [(r.p_value <= ALPHA) == (r.interval_pct[0] <= 0 <= r.interval_pct[1]) for r in ok]
        )
        print(f"| {s} | {truth:+.1f}% | {hit:.0%} of {len(ok)} | {width:.1f} | {clash:.0%} |")

    print()
    print("poor_fit without the gate (decision from the p-value alone):")
    rs = runs["poor_fit"]
    missed = sum(r.p_value > ALPHA for r in rs)
    off = sum(r.p_value <= ALPHA and abs(r.effect_pct - TRUE_PCT) > 5 for r in rs)
    print(f"- {missed} of {len(rs)}: 'no detectable effect' although +{TRUE_PCT:.1f}% was planted")
    print(f"- {off} of {len(rs)}: 'effect' with an estimate more than 5 points from the truth")
    print(f"- {sum(not r.trusted for r in rs)} of {len(rs)} refused by the gate")


if __name__ == "__main__":
    main()
