# Task runner — run `just --list` to see all recipes.

default:
    @just --list

sync:
    uv sync

lint:
    uv run ruff check .

fmt:
    uv run ruff format .

fmt-check:
    uv run ruff format --check .

test:
    uv run pytest

# Full pre-push gate
check: lint fmt-check test

hooks:
    uv run pre-commit install

# End-to-end run on the synthetic panels
demo *args:
    uv run python -m synthetic_control.demo {{args}}

# Convex weights vs unconstrained regression table behind ADR 001
weights-vs-ols:
    uv run python -m scripts.weights_vs_ols

# Bias with and without the log-space shift, behind ADR 002
rescaling-bias:
    uv run python -m scripts.rescaling_bias

# Penalty comparison and post-period leakage table behind ADR 003 (~6 minutes)
tuning-backtest:
    uv run python -m scripts.tuning_backtest 40

# False-positive rate, power and pool contamination tables behind ADR 004 (~8 minutes)
placebo-calibration:
    uv run python -m scripts.placebo_calibration 100

# Gate thresholds, interval coverage and what the gate prevents, behind ADR 005 (~5 minutes)
gate-backtest:
    uv run python -m scripts.gate_backtest 40
