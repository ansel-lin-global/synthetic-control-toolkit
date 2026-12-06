"""Describe the synthetic scenarios (placeholder until the estimator lands)."""

from .synth import SCENARIOS, generate


def main():
    for scenario in SCENARIOS:
        p = generate(scenario, seed=0)
        post = p.true_effect[p.true_effect.index >= p.treatment_time]
        print(
            f"=== scenario: {scenario} ({len(p.donors)} donors, "
            f"{p.panel['time'].nunique()} periods, seed 0) ==="
        )
        print(f"planted effect after {p.treatment_time:%Y-%m}: {post.mean():+.3f} log points")


if __name__ == "__main__":
    main()
