# ADR 004: Placebo inference ranks the treated unit among untreated donors and reports what it could not use

**Status:** Accepted

## Context
A single synthetic control gives a point estimate and no uncertainty: there is one treated unit, so the usual sampling arguments do not apply. Placebo inference supplies one by asking how unusual the treated unit's post/pre error ratio is compared with units that were never treated.

Three things make the naive version unreliable. The treated unit's post period contains the effect, so letting it into a placebo donor pool distorts the placebo fits. Units that cannot be fitted, or fit badly, change the number of placebos without anyone noticing. And with J placebos the smallest attainable p-value is 1/(J+1): a p-value of 0.05 is unreachable with fewer than 19, however large the effect.

## Decision
1. **In-space placebos with the treated unit removed.** Each donor is treated as if it received the intervention, with the other donors as its pool. The same settings (`cov_lambda`, `l2`) are applied to the treated unit and to every placebo.
2. **Rank-based p-value.** `p = (1 + #{placebo ratio >= treated ratio}) / (1 + n_used)`, with the ratio taken from the post- and pre-period RMSE of the log gap.
3. **The floor is part of the result.** `min_p_value = 1 / (1 + n_used)` is returned with `p_value`, and the number of placebos used is explicit.
4. **Failures and drops are rows, not omissions.** Every placebo unit appears in the result table with a status: `used`, `failed: <reason>` (including optimiser non-convergence), or `dropped: poor pre-period fit`.
5. **The pre-fit filter is optional and off by default.** `max_pre_rmse_ratio` drops placebos whose pre-period RMSE exceeds a multiple of the treated unit's.
6. **An in-time placebo** re-runs the estimate with a fake treatment date inside the pre period; it should find nothing.

## Consequences
- **The test is conservative, not exactly calibrated.** On the `null` scenario the false-positive rate is 0% at a nominal 5% and 1% at a nominal 10%, where an exact rank test would give about 4.8% and 9.5%. The treated unit in these panels lies inside the donors' convex hull, while a placebo unit generally does not, so placebo fits extrapolate worse and their ratios run high. Real panels will differ in how exchangeable the units are; this is a property of the synthetic panels, and the experiment does not measure it for real data.
- **The cost of being conservative is power.** With 20 donors and 36 pre-periods a planted +0.05 (about +5%) is rejected in 50% of seeds at the 5% level; +0.10 in 97%; +0.20 in 100%.
- **The pre-fit filter trades the wrong thing here.** Tighter filters move the false-positive rate toward its nominal value (5% at the 10% level with a 2× filter) but shrink the pool, so the smallest attainable p-value rises above 0.05 and rejection at the 5% level collapses (0% at 2×). Without a filter the 5% level is reachable; with one it often is not. A user who filters must read `min_p_value`.
- **Contamination is real but small in this range.** Leaving the treated unit in the pools raises mean placebo ratios, and the rise grows with the effect (1.50 → 1.58 at a planted effect of 0.20), yet the p-value does not move for planted effects between 0.05 and 0.20, because the treated unit's own ratio stays above nearly all placebos. Excluding it is correct on principle and costs nothing, but this experiment does not show it changing a decision.
- A p-value from fewer than about 20 placebos cannot be small; the trust gate (ADR 005) treats `min_p_value` above the chosen level as "cannot conclude".

## Evidence
`just placebo-calibration`: 20 donors, 36 pre periods, 100 seeds per row. "Reject" means `p <= level`.

| planted effect | drop placebos with pre RMSE above | placebo units (median) | smallest attainable p | reject at 0.05 | reject at 0.10 |
|---|---|---|---|---|---|
| +0.00 | no filter | 20 | 0.048 | 0% | 1% |
| +0.00 | 5 x treated | 18 | 0.053 | 1% | 2% |
| +0.00 | 3 x treated | 15 | 0.062 | 0% | 3% |
| +0.00 | 2 x treated | 12 | 0.077 | 0% | 5% |
| +0.05 | no filter | 20 | 0.048 | 50% | 60% |
| +0.05 | 5 x treated | 18 | 0.053 | 23% | 61% |
| +0.05 | 3 x treated | 15 | 0.062 | 2% | 66% |
| +0.05 | 2 x treated | 12 | 0.077 | 0% | 71% |
| +0.10 | no filter | 20 | 0.048 | 97% | 99% |
| +0.10 | 5 x treated | 18 | 0.053 | 47% | 99% |
| +0.10 | 3 x treated | 15 | 0.062 | 3% | 97% |
| +0.10 | 2 x treated | 12 | 0.077 | 0% | 95% |
| +0.20 | no filter | 20 | 0.048 | 100% | 100% |
| +0.20 | 5 x treated | 18 | 0.053 | 49% | 100% |
| +0.20 | 3 x treated | 15 | 0.062 | 3% | 100% |
| +0.20 | 2 x treated | 12 | 0.077 | 0% | 97% |

Treated unit left inside the placebo pools, no filter:

| planted effect | p, treated excluded | p, treated included | placebo ratio, excluded | placebo ratio, included |
|---|---|---|---|---|
| +0.05 | 0.146 | 0.145 | 1.50 | 1.51 |
| +0.10 | 0.050 | 0.050 | 1.50 | 1.52 |
| +0.20 | 0.048 | 0.048 | 1.50 | 1.58 |

- `test_a_placebo_pool_containing_the_treated_unit_inflates_placebo_ratios` (`tests/test_failure_modes.py`): at a planted effect of 0.5 the contaminated placebo ratios are higher by more than 0.1 on average and in at least 9 of 12 seeds.
- `test_the_treated_unit_is_never_in_a_placebo_donor_pool`: every placebo fit's panel excludes the treated unit.
- `test_units_that_cannot_be_fitted_are_listed_not_skipped`: a failing unit appears with its reason and the floor moves from 1/9 to 1/8.
- `test_p_value_is_a_rank_and_cannot_go_below_one_over_units_plus_one`.
- `test_in_time_placebo_finds_nothing_before_the_intervention`.
