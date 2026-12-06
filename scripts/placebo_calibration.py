"""False-positive rate, power and pool contamination of the placebo test (ADR 004)."""

import sys

import numpy as np

from synthetic_control.placebo import placebo_test
from synthetic_control.synth import COVARIATES, generate
from tests.failure_modes import contaminated_placebo

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_DONORS = 20
N_PRE = 36
ALPHAS = (0.05, 0.10)
FILTERS = (None, 5.0, 3.0, 2.0)
EFFECTS = (0.0, 0.05, 0.10, 0.20)
CONTAMINATION_EFFECTS = (0.05, 0.10, 0.20)


def ranked(result, factor):
    used = result.placebos[result.placebos["status"] == "used"]
    if factor is not None:
        used = used[used["pre_rmse"] <= factor * result.treated_pre_rmse]
    p = (1 + (used["ratio"] >= result.treated_ratio).sum()) / (1 + len(used))
    return float(p), len(used)


def main():
    print(f"{N_DONORS} donors, {N_PRE} pre periods, {N_SEEDS} seeds per row")
    print(
        "| planted effect | drop placebos with pre RMSE above | placebo units (median) | smallest attainable p | reject at 0.05 | reject at 0.10 |"
    )
    print("|---|---|---|---|---|---|")
    clean = {}
    for effect in EFFECTS:
        scenario = "null" if effect == 0 else "effect"
        per = {f: [] for f in FILTERS}
        ratios = []
        for seed in range(N_SEEDS):
            p = generate(scenario, seed=seed, n_donors=N_DONORS, n_pre=N_PRE, effect=effect)
            r = placebo_test(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES)
            ratios.append(r.placebos["ratio"].mean())
            for f in FILTERS:
                per[f].append(ranked(r, f))
        clean[effect] = (np.array([x[0] for x in per[None]]), float(np.mean(ratios)))
        for f in FILTERS:
            ps = np.array([x[0] for x in per[f]])
            n = int(np.median([x[1] for x in per[f]]))
            rates = " | ".join(f"{np.mean(ps <= a):.0%}" for a in ALPHAS)
            label = "no filter" if f is None else f"{f:g} x treated"
            print(f"| {effect:+.2f} | {label} | {n} | {1 / (n + 1):.3f} | {rates} |")

    print()
    print(
        "Treated unit left inside the placebo pools, no filter (mean p-value, mean placebo ratio):"
    )
    print(
        "| planted effect | p, treated excluded | p, treated included | placebo ratio, excluded | placebo ratio, included |"
    )
    print("|---|---|---|---|---|")
    for effect in CONTAMINATION_EFFECTS:
        ps, rs = [], []
        for seed in range(N_SEEDS):
            p = generate("effect", seed=seed, n_donors=N_DONORS, n_pre=N_PRE, effect=effect)
            a, b = contaminated_placebo(p)
            ps.append(a)
            rs.append(b)
        print(
            f"| {effect:+.2f} | {clean[effect][0].mean():.3f} | {np.mean(ps):.3f} | {clean[effect][1]:.2f} | {np.mean(rs):.2f} |"
        )


if __name__ == "__main__":
    main()
