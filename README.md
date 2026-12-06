# synthetic-control

[![CI](https://github.com/ansel-lin-global/synthetic-control-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/ansel-lin-global/synthetic-control-toolkit/actions/workflows/ci.yml)

Synthetic control for measuring the causal impact of an intervention on one unit when a randomised test is not possible. It builds a counterfactual for the treated unit from untreated donors, tests the result against what chance could produce, and refuses to conclude when the data cannot support an answer.

**Input:** a panel of units over time (log outcome and a few covariates), one treated unit, and a treatment date.
**Output:** a decision per analysis, for example:

```text
effect +7.3% (+0.5% to +14.6% at 90%), p = 0.095; cumulative +1,969
no detectable effect: estimate -2.9% (-9.1% to +3.7% at 90%), p = 0.381
cannot conclude: pre-period fit is poor (RMSE 0.376 log points, limit 0.100)
```

**Stack:** Python 3.12, NumPy, pandas, SciPy, uv, ruff, pytest, just, GitHub Actions. Everything runs locally on seeded synthetic panels with a known planted effect; no data downloads and no credentials.

## Highlights

- **Convex weights on a common scale.** Unconstrained regression on donors extrapolates and fits noise; weights are kept on the simplex, and outcome and covariate losses are both measured in donor spread so rescaling units does not change the answer. With 20 donors and 24 pre-periods the median counterfactual error is 0.027 log points against 0.063 for unconstrained regression (better in 95% of 40 seeds); with 48 periods the gap shrinks to 0.023 against 0.028. → [ADR 001](docs/adr/001-convex-weights.md)
- **A treated unit larger than every donor is still measurable.** Convex weights cannot reach its level, so a plain fit leaves a permanent gap that reads as an effect (median bias +1.15 log points). Fitting the demeaned shape and adding the level back as a constant log ratio brings it to -0.003 and makes the estimate invariant to the treated unit's size. The shift does not repair a treated unit driven by something no donor has. → [ADR 002](docs/adr/002-log-rescaling.md)
- **Regularisation chosen without looking at the effect.** Selecting by post-period fit lets the effect leak into the choice: mean bias -0.047 log points, below the planted effect in 36 of 40 seeds, against +0.002 for rolling-origin validation inside the pre period. The gain from tuning itself is small (a few percent either way), and the backtest says so. → [ADR 003](docs/adr/003-regularisation-selection.md)
- **Placebo inference that reports what it could not use.** The treated unit is excluded from every placebo pool, failed and dropped units are listed with reasons, and the smallest attainable p-value, 1/(J+1), is part of the result. On panels with no effect the test is conservative (0% false positives at a nominal 5%); with 20 donors and 36 pre-periods it detects +10% in 97% of seeds and +5% in 50%. → [ADR 004](docs/adr/004-placebo-inference.md)
- **A gate that says "cannot conclude".** A poorly fitted treated unit has a large pre-period error, which makes the placebo test fail to reject: without the gate, 34 of 40 such panels would read "no detectable effect" although +10.5% was planted. The gate refuses all 40 and lists the reasons. The interval scales each placebo effect by its own pre-fit, so it stays consistent with the p-value (width about 10 points). → [ADR 005](docs/adr/005-trust-gate.md)

Every design decision, with its evidence tables, is in [`docs/adr/`](docs/adr/).

## Architecture

```mermaid
flowchart LR
    S[synth<br>seeded panel,<br>planted effect] --> T[tuning<br>rolling origin in<br>the pre period]
    T --> E[estimator<br>convex weights,<br>log-space shift]
    E --> P[placebo<br>rank p-value,<br>failures listed]
    P --> R[report<br>interval, gate]
    R -->|trusted| D[effect / no effect /<br>inconclusive]
    R -->|not trusted| C[cannot conclude<br>and why]
```

| module | responsibility |
|---|---|
| `synth` | seeded latent-factor panels with a known effect: `effect`, `null`, `outside_hull`, `poor_fit` |
| `weights` | convex donor weights, outcome and covariate balance on a common scale, optional L2 and entropy penalties |
| `estimator` | demeaned fit, intercept shift in log space, level-space path and mean effect |
| `tuning` | rolling-origin selection of regularisation inside the pre period |
| `placebo` | in-space placebos without the treated unit, rank p-value and its floor, in-time placebo |
| `report` | effect, interval, cumulative effect, trust gate, decision sentence |
| `demo` | the whole flow for every scenario |

## Quick start

```bash
uv sync
just demo               # a few seconds: every scenario end to end
just check              # ruff, format check, pytest
just weights-vs-ols     # tables behind each ADR, several minutes for the longer ones
just rescaling-bias
just tuning-backtest
just placebo-calibration
just gate-backtest
```

From Python:

```python
from synthetic_control.report import analyze
from synthetic_control.synth import COVARIATES, generate

p = generate("effect", seed=0)
report = analyze(p.panel, p.predictors, p.treated_unit, p.treatment_time, COVARIATES, alpha=0.10)
print(report.decision)
```

`panel` has columns `unit`, `time`, `log_outcome`; `predictors` has `unit`, `time` and the covariate columns.

## Demo

`just demo` (seed 0). `tests/test_readme.py` checks that this block appears verbatim in a fresh run. The planted effect is +10.5% in every scenario except `null`.

<!-- demo:start -->
```text
=== scenario: effect (20 donors, 60 periods, planted +10.5% from 2024-01, seed 0) ===
effect +7.3% (+0.5% to +14.6% at 90%), p = 0.095; cumulative +1,969
=== scenario: null (20 donors, 60 periods, planted +0.0% from 2024-01, seed 0) ===
no detectable effect: estimate -2.9% (-9.1% to +3.7% at 90%), p = 0.381
=== scenario: outside_hull (20 donors, 60 periods, planted +10.5% from 2024-01, seed 0) ===
effect +7.3% (+0.5% to +14.6% at 90%), p = 0.095; cumulative +8,876
=== scenario: poor_fit (20 donors, 60 periods, planted +10.5% from 2024-01, seed 0) ===
cannot conclude: pre-period fit is poor (RMSE 0.376 log points, limit 0.100)
```
<!-- demo:end -->

Reading it: the first two panels have the treated unit inside the donors' range; the estimate lands near the planted effect (+7.3% against +10.5% on this seed, within the bias range in ADR 002) and the null panel reports nothing. In `outside_hull` the treated unit is larger than every donor and the same percentage effect is recovered, with a cumulative effect in larger units. In `poor_fit` the treated unit follows a pattern no donor has, and the result is refused instead of reported.

## Engineering

- **Reproducible.** Everything is seeded; `uv.lock` pins dependencies and `.python-version` fixes Python. The demo output above is identical on macOS (arm64) and in CI (Linux x86-64).
- **Tests at three levels.** Hand-built cases (exact weight recovery, size and unit invariance, each gate condition alone); statistical properties over many seeds rather than one lucky one; and `tests/test_failure_modes.py`, where each naive approach is shown failing: unconstrained regression, a plain level fit, selecting on the post period, placebo pools that contain the treated unit, and reporting without a gate.
- **CI.** Lint, format check, tests, and the full demo, which fails the build if anything reaches stderr.

## Project layout

```text
src/synthetic_control/   synth, weights, estimator, tuning, placebo, report, demo
scripts/                 backtests that produce the tables in the ADRs
tests/                   unit, property and failure-mode tests; test_readme.py
docs/adr/                001-005 design decisions with evidence
```

## Scope

Not included: real data connectors, several treated units or staggered adoption, time-varying covariates beyond their pre-period mean, unbalanced panels (rejected with an error), and a plot.

When synthetic control is the wrong tool: the pre period is short (the gate refuses under 12 periods); no donor combination can follow the treated unit's pattern; donors are themselves affected by the intervention; or the effect is expected to change sign or shape over time, since the report gives a mean.

All results come from synthetic panels with a latent-factor structure and independent noise. The gate limits (0.10 log points of pre-period error, 12 periods, 2.0 effective donors) are assumptions, and the placebo test's conservatism comes partly from how those panels are built; neither has been checked against real data.
