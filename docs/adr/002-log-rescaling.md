# ADR 002: Fit the shape in log space and add the level back as a ratio

**Status:** Accepted

## Context
Convex weights can only produce outcomes between the smallest and largest donor. When the treated unit is larger than every donor, no weights reach its level. A plain fit then does two harmful things: it puts nearly all weight on the largest donor to close as much of the level gap as it can, ignoring dynamics, and it leaves a gap that persists after treatment and reads as an effect.

Markets and customer segments differ in size by orders of magnitude, so this is the normal case, not an edge case.

## Decision
1. **Outcomes are logs.** A size difference between units becomes an additive constant, and an effect is a percentage.
2. **Weights are fitted on demeaned pre-period paths.** Each unit's pre-period outcome has its own mean removed, so the weights match shape (growth, seasonality) and not level.
3. **The level is added back as one shift.** `c` is the pre-period mean of treated minus synthetic; `exp(c)` is a constant ratio between the two units. Levels are reconstructed with `exp`.
4. **The pre-period mean gap is zero by construction**, so an effect is whatever departs from that ratio after treatment.

## Consequences
- The estimate is invariant to the treated unit's size: adding a constant to its log outcome changes `c` and nothing else.
- Demeaning costs nothing when the treated unit is inside the donors' range (see the table, `effect` and `null` rows).
- **The shift does not repair a poor fit.** In `poor_fit` the treated unit is driven by a factor no donor has; the shape cannot be matched, and the estimate is still wrong in some seeds (worst bias 1.18). Detecting that case is the job of the trust gate (ADR 005), not of this design.
- A constant ratio assumes the size difference is multiplicative throughout. If the treated unit's advantage grows or shrinks over time for reasons other than the intervention, the shift absorbs the pre-period average and the rest looks like an effect.

## Evidence
`just rescaling-bias`: 40 seeds, bias = estimated minus planted mean post effect, log points. "Plain fit" is a convex fit on outcome levels with no shift.

| scenario | planted | plain fit: median bias | plain fit: worst | shifted: median bias | shifted: worst |
|---|---|---|---|---|---|
| effect | +0.10 | -0.003 | 0.038 | -0.003 | 0.031 |
| null | +0.00 | -0.003 | 0.038 | -0.003 | 0.031 |
| outside_hull | +0.10 | +1.147 | 1.914 | -0.003 | 0.031 |
| poor_fit | +0.10 | -0.084 | 1.942 | -0.036 | 1.181 |

- `test_plain_fit_reports_a_spurious_effect_when_treated_is_larger_than_every_donor` (`tests/test_failure_modes.py`): plain fit is off by more than 0.5 log points in all 20 seeds, the shifted estimator by less than 0.05.
- `test_scaling_the_treated_unit_does_not_change_the_effect`: invariance in every scenario.
- `test_pre_period_gap_is_zero_on_average_by_construction`.
