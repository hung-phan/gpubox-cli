import hashlib
import json
import random

import pytest

from gpubox import gate

SHA = hashlib.sha256(b"test rows").hexdigest()


def doc(units, **kw) -> bytes:
    return json.dumps(
        {"v": 1, "metric": "f1", "higher_is_better": True, "complete": True, "test_sha256": SHA, "units": units, **kw}
    ).encode()


def units(n, base=0.5, tuned=0.8, noise=0.0, seed=1):
    r = random.Random(seed)
    return [
        {"id": f"u{i}", "base": base + r.uniform(-noise, noise), "tuned": tuned + r.uniform(-noise, noise)}
        for i in range(n)
    ]


def test_a_clear_gain_on_enough_units_passes():
    g = gate.verdict(doc(units(60)), SHA)
    assert g["verdict"] == "passed" and g["n"] == 60 and g["lower"] > 0 and round(g["delta"], 6) == 0.3
    assert gate.passed(g) and "n=60" in gate.line(g)


def test_lower_is_better_flips_the_sign():
    g = gate.verdict(doc(units(60, base=2.0, tuned=1.0), higher_is_better=False), SHA)
    assert g["verdict"] == "passed" and g["delta"] > 0


def test_too_few_units_is_insufficient_evidence_whatever_the_gain():
    g = gate.verdict(doc(units(49, tuned=0.99)), SHA)
    assert g["verdict"] == "insufficient-evidence" and not gate.passed(g)


def test_no_real_gain_fails():
    assert gate.verdict(doc(units(200, base=0.5, tuned=0.5, noise=0.3)), SHA)["verdict"] == "failed"


def test_a_stopped_run_is_incomplete_and_no_eval_is_missing():
    assert gate.verdict(doc(units(60), complete=False), SHA)["verdict"] == "incomplete"
    assert gate.verdict(None, SHA)["verdict"] == "missing"


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        doc(units(60), test_sha256="0" * 64),
        doc([*units(59), units(1)[0]]),
        doc([{**u, "tuned": float("nan")} for u in units(60)]),
        doc(units(gate.MAX_UNITS + 1)),
        doc(units(60), metric=7),
        b"x" * (gate.EVAL_CAP + 1),
        json.dumps([1]).encode(),
        b"[" * 200_000,
        doc(units(60)).replace(b'"units": [', b'"units": [{"id": "big", "base": 0, "tuned": 1' + b"0" * 400 + b"},", 1),
        doc(
            [{"id": f"w{i}", "base": -1.7e308, "tuned": 1.7e308} for i in range(20)]
            + [{"id": f"l{i}", "base": 1.7e308, "tuned": -1.7e308} for i in range(40)]
        ),
    ],
)
def test_a_broken_eval_is_invalid_never_a_crash(body):
    g = gate.verdict(body, SHA)
    assert g["verdict"] == "invalid" and g["why"] and not gate.passed(g) and gate.line(g)


def test_the_verdict_is_the_same_on_every_render():
    body = doc(units(80, noise=0.4))
    assert gate.verdict(body, SHA) == gate.verdict(body, SHA)


def test_a_constant_difference_bounds_at_itself():
    assert gate.lower_bound([0.25] * 50) == pytest.approx(0.25)


def test_no_gate_counts_as_passed_and_empty_units_do_not_crash():
    assert gate.passed(None)
    g = gate.verdict(doc([]), SHA)
    assert g["verdict"] == "insufficient-evidence"
    assert gate.line(g)


def test_a_missing_planned_sha_never_matches_a_missing_field():
    body = json.dumps({"v": 1, "metric": "f1", "higher_is_better": True, "complete": True, "units": units(60)})
    assert gate.verdict(body.encode(), "")["verdict"] == "invalid"
