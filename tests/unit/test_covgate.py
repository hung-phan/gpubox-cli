"""tests/harness/covgate.py on a real `coverage json` report: a tiny module run under coverage in its own process, outside this
run's own measurement, with one function called and one not."""

import os
import subprocess
import sys

from tests.harness import covgate

MODULE = "def used():\n    return 1\n\n\ndef unused():\n    return 2\n\n\nused()\n"


def _report(tmp_path):
    (tmp_path / "m.py").write_text(MODULE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}
    for args in (["run", "--data-file=m.coverage", "m.py"], ["json", "-q", "--data-file=m.coverage", "-o", "m.json"]):
        subprocess.run([sys.executable, "-m", "coverage", *args], cwd=tmp_path, env=env, check=True, timeout=60)
    return tmp_path / "m.json"


def test_summary_prints_one_line_of_numbers_and_gates_nothing(tmp_path, capsys):
    report = _report(tmp_path)
    assert covgate.main([str(report), "--summary", "unit"]) == 0  # 80% and 50%: the gate would fail
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].split()[0] == "unit"
    assert "line  80.00%" in out[0] and "function  50.00% (1 of 2 uncovered)" in out[0]
    assert "files below 95%: 1/1" in out[0] and out[0].endswith("total 80.00%")


def test_the_gate_fails_the_same_report_below_the_floor_and_passes_at_it(tmp_path, capsys):
    report = _report(tmp_path)
    assert covgate.main([str(report)]) == 1
    out = capsys.readouterr().out
    assert " 80.0%  functions missed 1/2  m.py" in out and "coverage gate: FAIL (floor 95%)" in out
    assert covgate.main([str(report), "--floor", "50"]) == 0
    assert "coverage gate: pass" in capsys.readouterr().out
