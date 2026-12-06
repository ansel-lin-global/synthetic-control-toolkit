from synthetic_control.demo import main
from synthetic_control.synth import SCENARIOS


def test_demo_describes_every_scenario(capsys):
    main()
    out = capsys.readouterr().out
    for s in SCENARIOS:
        assert f"scenario: {s}" in out
