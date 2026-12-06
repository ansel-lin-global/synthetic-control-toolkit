# ADR 005: The result is reported with an interval, and refused when the data cannot support it

**Status:** Accepted

## Context
A synthetic control always returns a number. If the donors cannot reproduce the treated unit before the intervention, that number is the difference between two unrelated series, and nothing in the point estimate says so. Such a result tends to read as "no effect" rather than as an error: a badly fitted treated unit has large pre-period error, which shrinks the post/pre ratio and makes the placebo test fail to reject.

A second problem is the interval. A placebo-based interval built from raw placebo effects is dominated by placebo units that fit worse than the treated one; the report then shows a significant p-value next to an interval that contains zero.

## Decision
1. **Effect, interval, cumulative effect.** The effect is the mean post-period log gap, shown as a percentage. The cumulative effect is the sum of treated minus synthetic in outcome units over the post period.
2. **A pre-fit-scaled placebo interval.** Each placebo effect is divided by that placebo's pre-period RMSE, the `ceil((1 - alpha)(n + 1))`-th smallest absolute value is taken, and it is rescaled by the treated unit's own pre-period RMSE. The interval is unbounded when that rank exceeds the number of placebos.
3. **A gate with four conditions.** The decision is "cannot conclude" if any holds: fewer than 12 pre-treatment periods; pre-period RMSE above 0.10 log points; fewer than 2.0 effective donors (`1 / sum(w^2)`); optimiser did not converge. Reasons are listed and the p-value does not override them.
4. **A fourth decision besides effect and no effect.** "Inconclusive" when the smallest attainable p-value (ADR 004) already exceeds the requested level.
5. **Regularisation is tuned in the pre period** (ADR 003) before estimating, and the same settings are used for the placebos.

## Consequences
- **The limits are assumptions.** The pre-fit limit of 0.10 sits in a wide gap between the two kinds of panel in the backtest (0.027 at most when the donors can reproduce the treated unit, 0.184 at least when they cannot), but the `poor_fit` panel was written to be that case, so the separation is partly by construction. Real panels will not fall so cleanly; the limit is something to calibrate on data from the domain.
- **The effective-donors condition did not fire in the backtest.** Its minimum in the good scenarios was 2.1, just above the limit, and the distribution for `poor_fit` was no different, so it does not distinguish the cases here. Because weights are not identified (ADR 001), concentration alone is weak evidence; the condition guards against the extreme case of a single-donor control and is covered only by a unit test.
- The interval is **conservative**, like the test it comes from (ADR 004): it contained the planted effect in all 40 seeds in every setting. Its width (about 10 percentage points here) is the price.
- **The p-value and the interval use different statistics** (post/pre RMSE rank versus scaled placebo effect size). They agreed in all runs at planted +10.5% and at no effect, but disagreed in 10% of runs at a planted +5.1%, which is near the detection limit. A report in that range can show a significant p-value with an interval touching zero.
- The gate can be too strict in a real analysis: a long, noisy treated series may exceed 0.10 log points of pre-period error and still be informative. The refusal says why, and the thresholds are parameters of `trust_gate`.
- Reports use `alpha = 0.10` by default so that 20 placebos can reach the level; at `alpha = 0.05` at least 19 usable placebos are needed.

## Evidence
`just gate-backtest`: 40 seeds per row, alpha 0.10, planted +0.10 log points (+10.5%), 20 donors, 48 pre-periods.

| scenario | pre RMSE (min / median / max) | effective donors (min / median / max) | refused | effect | no detectable effect |
|---|---|---|---|---|---|
| effect | 0.016 / 0.021 / 0.027 | 2.1 / 9.2 / 18.2 | 0 | 40 | 0 |
| null | 0.016 / 0.021 / 0.027 | 2.1 / 9.2 / 18.2 | 0 | 0 | 40 |
| outside_hull | 0.016 / 0.021 / 0.027 | 2.1 / 9.2 / 18.2 | 0 | 40 | 0 |
| poor_fit | 0.184 / 0.346 / 0.720 | 2.1 / 3.5 / 17.7 | 40 | 0 | 0 |

Interval at 90% (placebo effects scaled by pre-fit), trusted runs only:

| scenario | planted | contains the planted effect | median width (points) | p <= alpha and interval contains 0, or the reverse |
|---|---|---|---|---|
| effect | +10.5% | 100% of 40 | 10.1 | 0% |
| null | +0.0% | 100% of 40 | 9.1 | 0% |
| outside_hull | +10.5% | 100% of 40 | 10.1 | 0% |
| effect | +5.1% | 100% of 40 | 9.6 | 10% |

`poor_fit` without the gate (decision from the p-value alone): 34 of 40 read "no detectable effect" although +10.5% was planted; 6 of 40 read "effect" with an estimate more than 5 points from the truth; the gate refuses all 40.

- `test_without_the_gate_a_poorly_fitted_effect_is_reported_as_no_effect` (`tests/test_failure_modes.py`): all eight `poor_fit` runs are refused, and at least five would have read as no effect.
- `test_each_gate_condition_refuses_on_its_own`: each of the four conditions refuses alone.
- `test_too_few_placebos_cannot_reach_the_requested_level`: the "inconclusive" decision.
- `test_demo_reaches_the_right_decision_in_every_scenario`: effect, no effect, effect outside the hull, refusal.
