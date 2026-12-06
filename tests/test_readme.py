import re
from pathlib import Path

from synthetic_control.demo import main

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def test_demo_block_appears_verbatim_in_a_fresh_run(capsys):
    block = re.search(r"<!-- demo:start -->\n```text\n(.*?)```\n<!-- demo:end -->", README, re.S)
    assert block, "demo block markers missing"
    main()
    assert block.group(1) in capsys.readouterr().out


def test_python_example_runs():
    code = re.search(r"```python\n(.*?)```", README, re.S).group(1)
    exec(compile(code, "README.md", "exec"), {})


def test_every_adr_linked_from_the_readme_exists():
    links = re.findall(r"\]\((docs/adr/[^)#]+)\)", README)
    assert len(links) >= 5
    for link in links:
        assert (ROOT / link).exists(), link
