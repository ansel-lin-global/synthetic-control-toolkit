from synthetic_control.demo import main
from synthetic_control.synth import SCENARIOS


def _blocks(out):
    blocks = {}
    for line in out.splitlines():
        if line.startswith("=== scenario: "):
            current = line.split()[2]
            blocks[current] = []
        else:
            blocks[current].append(line)
    return blocks


def test_demo_reaches_the_right_decision_in_every_scenario(capsys):
    main()
    blocks = _blocks(capsys.readouterr().out)
    assert set(blocks) == set(SCENARIOS)
    assert blocks["effect"][0].startswith("effect +")
    assert blocks["null"][0].startswith("no detectable effect")
    assert blocks["outside_hull"][0].startswith("effect +")
    assert blocks["poor_fit"][0].startswith("cannot conclude: pre-period fit is poor")
