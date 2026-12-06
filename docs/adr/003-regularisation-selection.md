# ADR 003: Regularisation is selected inside the pre period, never on the post period

**Status:** Accepted

## Context
Donor weights have free settings: how strongly to balance covariates, and how strongly to pull weights toward uniform (an L2 penalty, or an entropy penalty). Something has to choose them.

The tempting criterion is "the setting whose synthetic path fits the treated unit best". After treatment that criterion is contaminated: the treated unit's outcome contains the effect, so the setting that happens to absorb part of the effect scores best, and the estimate is pulled toward zero. A second question is whether the extra penalties are worth having at all, since three that all pull toward uniform weights may be redundant.

## Decision
1. **Rolling-origin validation inside the pre period.** For each candidate, fit on the periods before an origin, predict the next `max(3, n_pre // 8)` periods, and repeat at four origins between the middle and the end of the pre period. The score is the RMSE of those held-out gaps. The post period is never read; a test shocks it and checks the choice does not change.
2. **A short default grid.** `l2 ∈ {0, 0.01, 0.1, 1}` with `cov_lambda` fixed at 1. Ties go to the less regularised setting.
3. **The entropy penalty stays available but is not in the grid**, and `cov_lambda` is not tuned. The backtest below does not show that either earns its place.

## Consequences
- **The gain from tuning is small and not uniform.** Against the fixed setting, the shipped grid is 3.6% worse at 24 pre-periods and 4.3% better at 48, with errors close to the noise floor (about 0.02). What the module guarantees is the absence of leakage, not accuracy.
- The benefit of an L2 penalty appears at longer pre periods (about 6% with both settings tuned); at 24 periods the validation folds are too short to find it.
- "Earns its place" was judged as: lowers the median error by at least about 5% in some setting without hurting the others. That threshold is an assumption. By it, entropy is redundant once L2 is available (0.0217 with L2 alone, 0.0213 with both), and tuning `cov_lambda` alone does nothing.
- **One covariate structure was tested.** Covariates here are noisy proxies of the factor loadings. If real covariates are weak or misleading, `cov_lambda` is the setting to revisit; this backtest says nothing about that.
- Holdout scores come from at most four overlapping windows, so on short pre periods the choice among close candidates is noisy.

## Evidence
`just tuning-backtest`: 40 seeds. Median post-period RMSE of the synthetic path against the true counterfactual, log points. Each family picks its setting by the pre-period holdout from the full candidate set (`l2 × entropy × cov_lambda`, 48 settings) restricted to that family.

| family | effect, 24 pre | effect, 48 pre | outside_hull, 24 pre |
|---|---|---|---|
| fixed (cov_lambda = 1) | 0.0251 | 0.0232 | 0.0251 |
| cov_lambda only | 0.0255 | 0.0232 | 0.0255 |
| + l2 | 0.0254 | 0.0217 | 0.0254 |
| l2 only (shipped grid) | 0.0260 | 0.0222 | 0.0260 |
| + entropy | 0.0255 | 0.0221 | 0.0255 |
| cov_lambda + l2 + entropy | 0.0247 | 0.0213 | 0.0247 |

Effect scenario, 24 pre-periods, planted +0.10; bias = estimated minus planted effect, log points.

| selection | mean bias | seeds with estimate below the planted effect |
|---|---|---|
| pre-period holdout | +0.0021 | 22 of 40 |
| post-period fit | -0.0467 | 36 of 40 |
| fixed (cov_lambda = 1) | -0.0008 | 20 of 40 |

- `test_selecting_regularisation_on_the_post_period_shrinks_the_effect` (`tests/test_failure_modes.py`): post-period selection has mean bias below -0.03 and underestimates in at least 9 of 12 seeds; holdout selection stays within 0.015 of the planted effect.
- `test_selection_never_looks_at_the_post_period`: shocking post-period outcomes leaves the choice and every score unchanged.
- `test_a_large_penalty_pulls_weights_toward_uniform`: both penalties do what they claim.
