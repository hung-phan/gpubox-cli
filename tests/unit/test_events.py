import io
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpubox import ndjson
from gpubox.errors import GpuboxError
from gpubox.events import (
    FLOWS,
    Emitter,
    SchemaError,
    follow,
    parse_since,
    read_events,
    render,
    until_terminal,
    validate_doc,
    validate_event,
)

DEP = "gliner2-base-v1-3fa9c2"
REPO = Path(__file__).resolve().parents[2]


def ev(**kw):
    base = {
        "v": 1,
        "ts": "2026-10-11T09:30:12.345Z",
        "deployment": DEP,
        "phase": "plan",
        "status": "started",
        "detail": {"command": "deploy"},
    }
    base.update(kw)
    return base


def test_valid_events_pass():
    validate_event(ev())
    validate_event(ev(phase="state", status="succeeded", detail={"state": "scaled-to-zero"}))
    validate_event(
        ev(
            phase="create-ic",
            status="failed",
            detail={},
            error={"class": "capacity", "code": "ResourceLimitExceeded", "cause": "c", "fix": "f", "logs_tail": ""},
        )
    )


def test_the_bedrock_deploy_flow_and_its_details():
    """M2a (B4): the profile's create and the smoke's token counts are detail the schema takes."""
    assert FLOWS["bedrock-deploy"] == [
        "plan",
        "consent",
        "validate-access",
        "create-inference-profile",
        "smoke",
        "ready",
    ]
    validate_event(ev(phase="create-inference-profile", status="succeeded", detail={"reused": False, "seconds": 1.2}))
    validate_event(ev(phase="smoke", status="succeeded", detail={"input_tokens": 9, "output_tokens": 16}))
    with pytest.raises(SchemaError):
        validate_event(ev(phase="create-inference-profile", status="succeeded", detail={"arn": "x"}))  # names: result


def test_the_eks_deploy_flow_starts_with_plan_and_consent_and_its_details_are_counts():
    """M4 ruling 6: the read-only preflight and render are steps inside `plan`, and diff is apply-check's, not events of
    their own; key rotate went with the gate key (ruling 9). The EKS phases report counts and timings only."""
    assert FLOWS["eks-deploy"] == [
        "plan",
        "consent",
        "bundle",
        "apply-check",
        "stage-weights",
        "apply",
        "operator-reconcile",
        "pods-scheduled",
        "image-pull",
        "serve-deploy",
        "smoke",
        "ready",
    ]
    assert FLOWS["eks-code-redeploy"][:2] == ["plan", "consent"] and "key-rotate" not in FLOWS
    for phase, detail in (
        ("bundle", {"files": 3, "bytes": 900}),
        ("apply", {"seconds": 1.5, "reused": True}),
        ("operator-reconcile", {"seconds": 2}),
        ("pods-scheduled", {"seconds": 30}),
        ("image-pull", {"seconds": 90}),
        ("serve-deploy", {"seconds": 40}),
        ("smoke", {"http_status": 200, "attempt": 3, "seconds": 9}),
    ):
        validate_event(ev(phase=phase, status="succeeded", detail=detail))
    for gone in ("preflight", "render", "diff", "key-rotate"):
        with pytest.raises(SchemaError):
            validate_event(ev(phase=gone, status="succeeded", detail={}))
    with pytest.raises(SchemaError):
        validate_event(ev(phase="apply", status="succeeded", detail={"name": "gpubox-x"}))  # names: the result's


@pytest.mark.parametrize(
    "bad",
    [
        ev(status="failed"),  # failed needs an error
        ev(error={"class": "preflight", "code": "x", "cause": "", "fix": "", "logs_tail": ""}),  # error only on failed
        ev(ts="2026-10-11T09:30:12Z"),  # milliseconds required
        ev(phase="warm-up"),  # unknown phase
        ev(phase="state", status="started", detail={"state": "serving"}),
        ev(phase="state", status="succeeded", detail={"state": "hot"}),
        ev(detail={}),  # plan detail needs command
        ev(v=2),
        ev(deployment="Not-An-Id"),
    ],
)
def test_invalid_events_fail(bad):
    with pytest.raises(SchemaError):
        validate_event(bad)


def test_emitter_writes_file_and_mirrors_json(tmp_path):
    out, path = io.StringIO(), tmp_path / "events.ndjson"
    em = Emitter(DEP, path=path, json_out=True, out=out)
    em.emit("plan", "started", {"command": "deploy"})
    em.emit(
        "plan", "failed", {"command": "deploy"}, error=GpuboxError("preflight", "quota", "no quota", "file an increase")
    )
    em.result({"command": "deploy"}, status="failed", error=GpuboxError("preflight", "quota", "no quota"))
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["phase"] for e in lines] == ["plan", "plan", "result"]
    assert [e["phase"] for e in read_events(path)] == ["plan", "plan"]  # result never goes to the file
    assert lines[0]["ts"].endswith("Z") and len(lines[0]["ts"]) == 24


def test_concurrent_appenders_never_interleave(tmp_path):
    path = tmp_path / "events.ndjson"
    procs = [
        subprocess.Popen([sys.executable, "-m", "tests.unit.events_child", str(path), str(w), "200"], cwd=REPO)
        for w in range(6)
    ]
    assert all(p.wait(120) == 0 for p in procs)
    evs = read_events(path)
    assert len(evs) == 1200
    for w in range(6):
        assert sorted(e["detail"]["seq"] for e in evs if e["detail"]["writer"] == w) == list(range(200))


def test_torn_tail_is_healed_by_the_next_append(tmp_path):
    path = tmp_path / "f.ndjson"
    ndjson.append(path, {"a": 1})
    with Path(path).open("ab") as fh:
        fh.write(b'{"a":')  # what a writer killed mid-write leaves behind
    assert ndjson.read(path) == [{"a": 1}]
    ndjson.append(path, {"a": 2})
    assert ndjson.read(path) == [{"a": 1}, {"a": 2}]


def test_corrupt_middle_line_is_an_error(tmp_path):
    path = tmp_path / "f.ndjson"
    path.write_bytes(b'{"a":1}\nnot json\n{"a":2}\n')
    with pytest.raises(ndjson.NdjsonCorrupt, match=":2:"):
        ndjson.read(path)


def test_follow_stops_at_the_terminal_phase(tmp_path):
    path = tmp_path / "events.ndjson"
    em = Emitter(DEP, path=path, json_out=False, echo=False)
    em.emit("consent", "needs-approval", {"plan_hash": "a" * 64})  # history: never ends this follow

    def later():
        time.sleep(0.5)
        em.emit("plan", "started", {"command": "stop"})
        em.emit("consent", "succeeded", {"plan_hash": "b" * 64, "via": "ui"})
        em.emit("stop", "succeeded", {})

    threading.Thread(target=later).start()
    seen = [e["phase"] for e in follow(path, until=until_terminal(), poll_s=0.1, timeout_s=20)]
    assert seen == ["consent", "plan", "consent", "stop"]


def test_parse_since():
    now = datetime(2026, 10, 11, 10, 0, tzinfo=timezone.utc)
    assert parse_since("10m", now) == datetime(2026, 10, 11, 9, 50, tzinfo=timezone.utc)
    assert parse_since("2026-10-11T09:30:12.345Z") == datetime(2026, 10, 11, 9, 30, 12, 345000, tzinfo=timezone.utc)


def test_needs_approval_doc_never_carries_the_ui_token():
    doc = {
        "v": 1,
        "command": "deploy",
        "deployment": DEP,
        "plan_hash": "a" * 64,
        "expires_at": "2026-10-11T10:00:00.000Z",
        "approve_at": ["gpubox ui", "gpubox approve"],
        "approve_line": f"gpubox approve -d {DEP} --command deploy",
    }
    validate_doc("needs-approval", doc)
    validate_doc("needs-approval", {**doc, "resources": [{"kind": "endpoint", "name": "ep", "action": "delete"}]})
    with pytest.raises(SchemaError):  # the list is the plan's resources: each has a kind, name and action
        validate_doc("needs-approval", {**doc, "resources": [{"kind": "endpoint"}]})
    with pytest.raises(SchemaError):  # every filed plan has its expiry (P6 salvage: no broker to wait for)
        validate_doc("needs-approval", {k: v for k, v in doc.items() if k != "expires_at"})
    with pytest.raises(SchemaError):
        validate_doc("needs-approval", {**doc, "waiting": "broker"})
    with pytest.raises(SchemaError):
        validate_doc("needs-approval", {**doc, "ui_url": "http://127.0.0.1:1/?token=x"})
    with pytest.raises(SchemaError):  # M1a's list is gone everywhere at once
        validate_doc("needs-approval", {**doc, "approve_at": ["tty", "gpubox ui"]})


def test_consent_approve_at_and_the_events_approve_at_are_one_list():
    """P6 salvage T2: consent.APPROVE_AT (what the gate's event and result carry) and events.approve_at (what their
    schemas allow) stay in step: one list, in one place, so a change to one is a change to both."""
    from gpubox import consent, events

    assert consent.APPROVE_AT is events.APPROVE_AT and events.APPROVE_AT == ("gpubox ui", "gpubox approve")
    detail = events.DETAIL_SCHEMAS["consent"]["properties"]["approve_at"]
    assert detail == {"type": "array", "items": {"enum": list(events.APPROVE_AT)}}
    assert events.NEEDS_APPROVAL_SCHEMA["properties"]["approve_at"] == detail  # final review 7: a failed gate's is less


def test_show_prints_an_event_as_it_is_and_writes_nothing(tmp_path):
    """Emitter.show (printing an event that was written already, as gpubox approve shows its claim's): the same line,
    its own ts, to the console or as JSON; nothing goes to the emitter's file, and echo=False prints nothing."""
    from rich.console import Console

    e = Emitter(DEP, path=None, json_out=False, echo=False).emit("consent", "needs-approval", {"plan_hash": "a" * 64})
    e = {**e, "ts": "2026-10-12T10:00:00.000Z"}  # an older line: show never restamps it
    path, out, text = tmp_path / "events.ndjson", io.StringIO(), io.StringIO()
    Emitter(DEP, path=path, json_out=True, out=out).show(e)
    Emitter(DEP, path=path, json_out=False, console=Console(file=text, highlight=False)).show(e)
    Emitter(DEP, path=path, json_out=True, echo=False, out=out).show(e)
    assert [json.loads(line) for line in out.getvalue().splitlines()] == [e]
    assert text.getvalue() == render(e) + "\n"
    assert not path.exists()


def test_follow_stops_at_ready_when_the_plan_started_before_following(tmp_path):
    path = tmp_path / "events.ndjson"
    em = Emitter(DEP, path=path, json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    em.emit("consent", "needs-approval", {"plan_hash": "a" * 64})

    def later():
        time.sleep(0.5)
        em.emit("consent", "succeeded", {"plan_hash": "a" * 64, "via": "ui"})
        em.emit("ready", "succeeded", {})

    threading.Thread(target=later).start()
    t0 = time.monotonic()
    seen = [e["phase"] for e in follow(path, until=until_terminal(), poll_s=0.1, timeout_s=20)]
    assert seen[-1] == "ready" and time.monotonic() - t0 < 10  # stopped at ready, not at the timeout


def test_follow_calls_on_idle_each_poll(tmp_path):
    path, calls = tmp_path / "events.ndjson", []
    list(follow(path, poll_s=0.05, timeout_s=0.3, on_idle=lambda: calls.append(1)))
    assert len(calls) >= 3


def test_follow_of_events_not_written_yet_waits_and_a_blank_line_is_passed_over(tmp_path):
    """A follow of a deployment whose events aren't written yet reads nothing and waits (to its timeout); with a
    --since window it passes a blank line over and reads the rest. A file removed between its size and its read (a
    person's rm during `events --follow --since`; review T-6) reads as nothing yet, never a crash: the record is
    really unlinked at the very call that opens it (tests/harness/helpers.py when_called)."""
    import builtins

    from tests.harness.helpers import when_called

    path = tmp_path / "events.ndjson"
    assert list(follow(path, poll_s=0.01, timeout_s=0.05)) == []
    em = Emitter(DEP, path=path, json_out=False, echo=False)
    first = em.emit("plan", "started", {"command": "stop"})
    with path.open("ab") as fh:
        fh.write(b"\n")
    em.emit("stop", "succeeded", {})
    since = datetime(2000, 1, 1, tzinfo=timezone.utc)
    assert [e["phase"] for e in follow(path, since, until=until_terminal(), poll_s=0.01, timeout_s=5)] == [
        "plan",
        "stop",
    ]

    def gone() -> None:
        path.unlink()

    head = lambda f: f.f_code.co_name == "_read_from" and f.f_back.f_code.co_name == "follow"  # noqa: E731
    with when_called("events.py", (builtins.open, head, gone)) as fired:
        assert list(follow(path, since, poll_s=0.01, timeout_s=0.05)) == []
    assert fired == [0] and first["phase"] == "plan" and not path.exists()


def test_every_schema_is_a_valid_schema_though_import_no_longer_checks_them():
    """Trial 3: the validators are built on first use (an import that checked them all cost every command ~0.2 s),
    so this checks each one, as import did."""
    from jsonschema import Draft202012Validator

    from gpubox import events

    for schema in [events.EVENT_SCHEMA, *events.DETAIL_SCHEMAS.values(), *events.DOC_SCHEMAS.values()]:
        Draft202012Validator.check_schema(schema)
    assert events._validator(events.EVENT_SCHEMA) is events._validator(events.EVENT_SCHEMA)  # built once
