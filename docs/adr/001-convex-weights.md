# ADR 001: Donor weights are convex and balanced on a common scale

**Status:** Accepted

## Context
A synthetic control is a weighted average of untreated donors that tracks the treated unit before the intervention. Two things go wrong with the obvious implementation.

**Unconstrained regression extrapolates.** Regressing the treated series on donors lets weights go negative or above one. With many donors and few pre-treatment periods it fits the noise, and the post-period counterfactual inherits the error. Convexity (weights in [0, 1] summing to one) rules out extrapolation beyond the donors' range and acts as a strong regulariser.

**Mixed units make the covariate penalty meaningless.** An outcome loss in log points added to a covariate loss in z-scores has a trade-off that depends on the data's units: rescale the outcome and the same `lambda` means something else.

## Decision
1. **Weights live on the simplex.** Non-negative, sum to one, solved by SLSQP with an analytic gradient.
2. **Both loss terms are measured in donor spread.** The outcome residual is divided by the standard deviation of the donors' pre-period outcomes; each covariate is z-scored across donors. `cov_lambda = 1` then means equal weight, and rescaling the outcome or any covariate does not change the weights.
3. **Covariates enter as pre-period means** per unit, with optional per-covariate weights.
4. **Balanced panels only.** An incomplete panel raises; silently renormalising weights per period changes the estimator from one period to the next.

## Consequences
- With few latent factors, **weights are not identified, only the counterfactual is**: on the synthetic panels the fitted weights differ from the true weights by up to 0.3 in a single donor while the pre-period error stays at the noise level. Weights must not be read as "which donors are the same as the treated unit".
- `cov_lambda` is a free parameter here. It is chosen from the pre period in ADR 003, not set by hand.
- The optimiser reports `converged`; the trust gate (ADR 005) is responsible for acting on it.
- The advantage is regime-dependent. With 48 pre-periods and 20 donors unconstrained regression is only slightly worse; the gap opens as the pre period approaches the number of donors, which is the common case for market-level panels.

## Evidence
`just weights-vs-ols`: 20 donors, 40 seeds, post-period RMSE against the true counterfactual (log points).

| pre periods | convex (median) | unconstrained (median) | convex better | negative weights |
|---|---|---|---|---|
| 48 | 0.023 | 0.028 | 72% | 7.6 of 20 |
| 36 | 0.024 | 0.035 | 85% | 8.5 of 20 |
| 30 | 0.027 | 0.038 | 85% | 8.5 of 20 |
| 24 | 0.027 | 0.063 | 95% | 9.2 of 20 |
| 22 | 0.027 | 0.068 | 95% | 9.4 of 20 |

- `test_recovers_true_weights_when_treated_is_an_exact_convex_combination`: noiseless data, true weights recovered to 1e-4.
- `test_weights_do_not_depend_on_the_units_of_outcome_or_covariates`: outcome ×7 + 3 and covariates ×100 − 5 give the same weights.
- `test_unconstrained_regression_extrapolates_out_of_sample` (`tests/test_failure_modes.py`): with 24 pre-periods the naive fit loses in at least 17 of 20 seeds and its median error is more than 1.8× larger.
