import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from gpubox import consent, state
from gpubox.card import lines as card_text, view as card_view
from gpubox.card.view import ConsentView
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter, read_events, validate_doc
from tests.harness.helpers import DEP, HERO_SMOKE, PLANTS, printable, sample_doc

NOW = datetime(2026, 10, 11, 9, 0, tzinfo=timezone.utc)


def _gate(doc, now=NOW):
    """A gated command's consent step (R10): it files the plan and exits 3, whatever its stdin is."""
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, now=now)
    return n.value.result


def _failed_codes():
    return [e["error"]["code"] for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]


def _lines(doc, last=None) -> list[str]:
    """What gpubox approve prints for a plan it rendered: the header line, the card's lines, then the recap."""
    lines, recap = card_view.card_lines(doc, last)
    return [*lines, recap]


def test_the_gate_writes_pending_and_needs_approval(gpubox_home):
    doc = sample_doc()
    result = _gate(doc)
    validate_doc("needs-approval", result)
    assert result["plan_hash"] == doc["plan_hash"] and result["expires_at"] == "2026-10-11T09:30:00.000Z"
    rec = json.loads(consent.PendingPlan(DEP, doc["plan_hash"]).path.read_text())
    assert rec["status"] == "pending" and rec["plan"] == doc and rec["account"] == "123456789012"
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))] == [("consent", "needs-approval")]


def test_rerun_same_hash_reemits_and_changed_hash_supersedes(gpubox_home):
    first = _gate(sample_doc())
    assert _gate(sample_doc(), now=NOW + timedelta(minutes=5)) == first  # same hash: same plan, same expiry
    _gate(sample_doc(instance_type="ml.g6.xlarge"), now=NOW + timedelta(minutes=6))
    assert consent.PendingPlan(DEP, first["plan_hash"]).load()["status"] == "superseded"
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, first["plan_hash"]).approve(via="ui", now=NOW + timedelta(minutes=7))
    assert e.value.code == "superseded"
    assert _failed_codes() == ["superseded"]


def test_expired_plan_is_not_approvable(gpubox_home):
    doc = sample_doc()
    _gate(doc)
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).approve(via="ui", now=NOW + timedelta(minutes=31))
    assert e.value.code == "expired"
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "expired"
    assert _failed_codes() == ["expired"]
    again = _gate(doc, now=NOW + timedelta(minutes=32))  # re-running makes a fresh pending plan
    assert again["expires_at"] == "2026-10-11T10:02:00.000Z"


def test_tampered_plan_is_refused_as_changed(gpubox_home):
    doc = sample_doc()
    _gate(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = json.loads(path.read_text())
    rec["plan"]["requests"][0]["request"]["EndpointName"] = "gpubox-someone-else-111111"
    path.write_text(json.dumps(rec))
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).approve(via="ui", now=NOW)
    assert e.value.code == "plan-changed"


def test_a_pending_plan_whose_smoke_body_was_edited_is_refused_as_changed(gpubox_home):
    """I5: the hash covers the smoke body through its sha256, which the re-hash recomputes from the body the pending
    plan holds: a different body, even under the same summary fields, is another plan."""
    import base64

    doc = sample_doc(smoke=HERO_SMOKE)
    _gate(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = json.loads(path.read_text())
    rec["plan"]["smoke"]["body_base64"] = base64.b64encode(b'{"text": "someone else"}').decode()
    path.write_text(json.dumps(rec))
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).approve(via="ui", now=NOW)
    assert e.value.code == "plan-changed"


def test_a_pending_plan_whose_smoke_body_was_replaced_by_its_summary_is_refused_as_changed(gpubox_home):
    """N2: the summary's own `bytes` and `sha256` don't count: the re-hash reads the body, which is gone."""
    from gpubox.plan import smoke_summary

    doc = sample_doc(smoke=HERO_SMOKE)
    _gate(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = json.loads(path.read_text())
    rec["plan"]["smoke"] = smoke_summary(HERO_SMOKE)
    path.write_text(json.dumps(rec))
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).approve(via="ui", now=NOW)
    assert e.value.code == "plan-changed"


def test_fixture_approval(approve_plan):
    doc = sample_doc()
    a = approve_plan(doc)
    assert (a.deployment, a.plan_hash, a.via) == (DEP, doc["plan_hash"], "fixture")


def test_refuse_deletes_pending_and_emits_refused(gpubox_home):
    doc = sample_doc()
    _gate(doc)
    # the plan was made at NOW; judge expiry from there
    consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", now=NOW)
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["status"], last["error"]["code"], last["detail"]["via"]) == (
        "consent",
        "failed",
        "refused",
        "ui",
    )


def test_list_pending_reads_the_index(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    doc = sample_doc()
    _gate(doc)
    assert [r["plan_hash"] for r in consent.list_pending(NOW)] == [doc["plan_hash"]]


def test_ls_shows_a_plan_waiting_for_approval_until_it_expires(gpubox_home):
    from typer.testing import CliRunner

    from gpubox.cli import app
    from gpubox.views import ls_doc

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    filed = _gate(sample_doc())
    path = consent.PendingPlan(DEP, filed["plan_hash"]).path
    rec = json.loads(path.read_text())
    path.write_text(json.dumps({**rec, "expires_at": "2026-10-12T09:00:00.000Z"}))  # the agent can write a later one
    doc = ls_doc(NOW + timedelta(minutes=1))
    validate_doc("ls", doc)
    (waiting,) = doc["deployments"][0]["awaiting_approval"]
    assert waiting["command"] == "deploy" and waiting["expires_at"] == "2026-10-11T09:30:00.000Z"  # capped at TTL
    assert "awaiting_approval" not in ls_doc(NOW + consent.TTL)["deployments"][0]  # expired: nothing to approve
    _gate(sample_doc(instance_type="ml.g6.xlarge"), now=datetime.now(timezone.utc))  # the text table reads the clock
    r = CliRunner().invoke(app, ["ls"], env={"HOME": str(gpubox_home), "COLUMNS": "400"})
    assert r.exit_code == 0 and "initialized (waiting for approval: deploy)" in r.stdout, r.stdout


def test_ls_counts_the_deployments_taken_down_instead_of_listing_them(gpubox_home):
    """Trial 23: the list only grew. A deleted deployment is counted, --all lists it, and one with a plan waiting for
    an approval is listed whatever its state."""
    from typer.testing import CliRunner

    from gpubox.cli import app
    from gpubox.views import ls_doc

    state.put_deployment("live-a1b2c3", {"target": "sagemaker", "state": "serving", "app_dir": ""})
    state.put_deployment("gone-d4e5f6", {"target": "sagemaker", "state": "deleted", "app_dir": ""})
    doc = ls_doc(NOW)
    validate_doc("ls", doc)
    assert [d["id"] for d in doc["deployments"]] == ["live-a1b2c3"] and doc["deleted_hidden"] == 1
    every = ls_doc(NOW, every=True)
    validate_doc("ls", every)
    assert [d["id"] for d in every["deployments"]] == ["gone-d4e5f6", "live-a1b2c3"]
    assert "deleted_hidden" not in every
    r = CliRunner().invoke(app, ["ls"], env={"HOME": str(gpubox_home), "COLUMNS": "400"})
    assert r.exit_code == 0 and "gone-d4e5f6" not in r.stdout, r.stdout
    assert "1 deployment you took down: gpubox ls --all lists them" in r.stdout
    r = CliRunner().invoke(app, ["ls", "--all"], env={"HOME": str(gpubox_home), "COLUMNS": "400"})
    assert r.exit_code == 0 and "gone-d4e5f6" in r.stdout, r.stdout


def test_ls_lists_a_deleted_deployment_with_a_plan_waiting(gpubox_home):
    from gpubox.views import ls_doc

    state.put_deployment(DEP, {"target": "sagemaker", "state": "deleted", "app_dir": ""})
    _gate(sample_doc())
    doc = ls_doc(NOW)
    validate_doc("ls", doc)
    assert [d["id"] for d in doc["deployments"]] == [DEP] and "deleted_hidden" not in doc


def test_apply_lock_is_exclusive(gpubox_home):
    with consent.ApplyLock(DEP):
        with pytest.raises(GpuboxError) as e:
            consent.ApplyLock(DEP).acquire()
        assert e.value.code == "applying" and "events --follow" in e.value.fix
    consent.ApplyLock(DEP).acquire().release()


def test_apply_lock_across_processes(gpubox_home):
    code = (
        "import sys, time; from gpubox.consent import ApplyLock; "
        "ApplyLock(sys.argv[1]).acquire(); print('held', flush=True); time.sleep(60)"
    )
    p = subprocess.Popen(
        [sys.executable, "-c", code, DEP],
        env={**os.environ, "HOME": str(gpubox_home)},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert p.stdout is not None
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(GpuboxError, match="already running"):
            consent.ApplyLock(DEP).acquire()
    finally:
        p.kill()
        p.wait(10)
    consent.ApplyLock(DEP).acquire().release()


def test_begin_apply_marks_applying_emits_succeeded_and_blocks_refuse(gpubox_home):
    doc = sample_doc()
    _gate(doc)
    approval, rec = consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=NOW)
    assert (approval.via, rec["plan"]) == ("ui", doc)
    assert json.loads(consent.PendingPlan(DEP, doc["plan_hash"]).path.read_text())["status"] == "applying"
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["status"], last["detail"]["via"]) == ("consent", "succeeded", "ui")
    for call in (
        lambda: consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui"),
        lambda: consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=NOW),
    ):
        with pytest.raises(GpuboxError) as e:
            call()
        assert e.value.code == "applying"
    assert consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()


def test_expire_due_marks_and_announces_once(gpubox_home):
    doc = sample_doc()
    _gate(doc)
    assert consent.expire_due(DEP, now=NOW + timedelta(minutes=31)) == 1
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "expired"
    assert consent.expire_due(DEP, now=NOW + timedelta(minutes=32)) == 0
    assert _failed_codes() == ["expired"]


def test_an_ended_plan_s_record_goes_once_its_30_minutes_are_up(gpubox_home):
    """Audit core.2: a superseded or expired record is removed by the idle sweep once its expiry is past, so an agent
    that replans often leaves no pile of records that every poll reads; until then it still answers `superseded`."""
    first = _gate(sample_doc())
    second = _gate(sample_doc(instance_type="ml.g6.xlarge"), now=NOW + timedelta(minutes=1))  # supersedes the first
    assert consent.expire_due(DEP, now=NOW + timedelta(minutes=29)) == 0
    assert consent.PendingPlan(DEP, first["plan_hash"]).load()["status"] == "superseded"
    assert consent.expire_due(DEP, now=NOW + timedelta(minutes=31)) == 1  # the second expires; the first goes
    assert not consent.PendingPlan(DEP, first["plan_hash"]).path.exists()
    assert consent.PendingPlan(DEP, second["plan_hash"]).load()["status"] == "expired"
    assert consent.expire_due(DEP, now=NOW + timedelta(minutes=32)) == 0
    assert list(state.pending_dir(DEP).glob("*.json")) == []
    assert _failed_codes() == ["superseded", "expired"]


def test_the_card_shows_every_plan_warning():
    """I1 (design 2.8, R101): gpubox approve's card, which the page shows too, has every plan warning on it, as
    `warning <code>: <message>`; the plan hash covers them. A plan with none shows none."""
    warns = [
        {"code": "redeploy-outage", "message": "the inference component is recreated, so requests fail"},
        {"code": "usage-unknown", "message": "1 other endpoint(s) ..."},
    ]
    doc = sample_doc(warnings=warns)
    validate_doc("plan", doc)
    lines = _lines(doc)
    assert "  warning redeploy-outage: the inference component is recreated, so requests fail" in lines
    assert "  warning usage-unknown: 1 other endpoint(s) ..." in lines
    assert not any("warning" in x for x in _lines(sample_doc()))


def test_card_lines_are_the_consent_view_and_the_recap_last():
    """Task 17 review M-2: gpubox approve prints the 5.5 view, as the page does (ConsentView.card: the cost cap, R142's
    month, the code); I-1: the recap (cost, deletes, plan) is its last line, right above the prompt."""
    doc = sample_doc()
    doc.update(wake="start", warm_s=None, idle="off")  # an always-warm copy: R142's month figure
    lines = _lines(doc)
    view = ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None)
    assert lines == [card_view.HEADER_LINE, *view.summary_lines(), view.recap()]
    assert lines[1] == f"gpubox deploy {DEP}"
    assert "  always on: $148.92/month while deployed (idle = off: no window; calls add no copy)" in lines
    assert lines[-1].startswith("  approve:   ml.c6i.xlarge at $0.204/h, $148.92/month while deployed; 0 deletes;")


def test_the_card_prints_every_plan_warning_and_the_smoke_summary_in_a_row():
    """I4: an approver sees each warning as `warning <code>: <message>` and, I5, the smoke request's summary: its
    headers, size and sha256, never the body; the plan by its hash on the plan line."""
    from tests.harness.helpers import HERO_EXAMPLE

    warnings = [
        {"code": "generic-app-on-gpu", "message": "text-generation runs as the Ray app"},
        {"code": "engine-pending", "message": "a production engine (vLLM) for this task lands next"},
    ]
    doc = {**sample_doc(smoke=HERO_SMOKE), "warnings": warnings}
    lines = _lines(doc)
    sha = hashlib.sha256(HERO_EXAMPLE).hexdigest()
    smoke = (
        "  smoke request: application/json, accept application/json, custom attributes route=/predict; "
        f"body {len(HERO_EXAMPLE)} bytes, sha256 {sha[:12]}"
    )
    at = lines.index(smoke)
    assert lines[at : at + 3] == [
        smoke,
        "  warning generic-app-on-gpu: text-generation runs as the Ray app",
        "  warning engine-pending: a production engine (vLLM) for this task lands next",
    ]
    assert f"  plan:      {doc['plan_hash']}" in lines
    assert not any(HERO_SMOKE["body_base64"] in x for x in lines)
    assert card_text.smoke_line(sample_doc()) is None and not any("smoke" in x for x in _lines(sample_doc()))
    stop = {**sample_doc(command="stop", smoke=HERO_SMOKE), "warnings": []}  # N4: a stop sends no smoke request
    assert card_text.smoke_line(stop) is None and not any("smoke request" in x for x in _lines(stop))
    bare = card_text.smoke_line({"smoke": {"content_type": "", "body_base64": ""}})
    empty = hashlib.sha256(b"").hexdigest()[:12]
    assert bare == f"smoke request: no content type; body 0 bytes, sha256 {empty}"


@pytest.mark.parametrize("plant", PLANTS.values(), ids=PLANTS)
def test_the_card_prints_only_printable_ascii_whatever_a_plan_carries(plant):
    """C1, defence in depth: every field of a plan the card prints is escaped (escape.shown), so whatever a plan
    document carries (its smoke headers, warnings, names, where and price), the card and the smoke line are printable
    ASCII, one line per field (as many as the same plan with a plain `x` there prints), and the planted bytes never
    reach the terminal."""

    def planted(plant: str) -> tuple[dict, dict]:
        smoke = {
            "content_type": f"application/json{plant}",
            "accept": f"text/plain{plant}",
            "custom_attributes": f"route=/predict{plant}",
            "body_base64": "",
        }
        doc = sample_doc(smoke=smoke, warnings=[{"code": f"code{plant}", "message": f"message{plant}"}])
        doc.update(
            deployment=f"dep{plant}",
            account=f"1234{plant}",
            region=f"us-east-1{plant}",
            instance_type=f"ml.c7i.xlarge{plant}",
            price_per_hour={"usd": f"0.2{plant}", "source": f"static{plant}", "as_of": f"2026{plant}"},
            requests=[{"action": f"create{plant}", "kind": f"endpoint{plant}", "name": f"gpubox-x{plant}"}],
            plan_hash=f"{'0' * 64}{plant}",
        )
        eks = {k: v for k, v in doc.items() if k not in {"account", "region"}}
        eks.update(context=f"ctx{plant}", cluster_arn=f"arn{plant}", namespace=f"ns{plant}", price_per_hour=f"x{plant}")
        return doc, eks

    for d, plain in zip(planted(plant), planted("x"), strict=True):
        card = _lines(d)
        assert all(printable(x, newlines=False) and plant not in x for x in card), card
        assert len(card) == len(_lines(plain)), card
    line = card_text.smoke_line(planted(plant)[0])
    assert line is not None and printable(line, newlines=False) and "\\u{" in line, line


def test_a_long_header_shows_its_start_its_end_and_its_length_on_the_card_and_in_plan():
    """Main-sec review M2: [invoke]'s headers may hold up to 1024 printable characters, spaces included, which can
    lay out lines that read as the card's own when the terminal wraps. The smoke line (the card's, and gpubox
    plan's) shows a header past 64 characters as every other long value: its start, its end and its length
    (re-review N-9: escape.cut), now that no run of spaces is left in it; a short one shows whole."""
    from gpubox.escape import SPACE_SHOWN as SP

    ca = "route=/predict;" + " " * 70 + "resources: (none)"
    smoke = {"content_type": "application/json", "custom_attributes": ca, "body_base64": ""}
    line = card_text.smoke_line({"command": "deploy", "smoke": smoke})
    cut = f"route=/predict; {SP}{SP}...{SP}resources: (none) ({len(ca)} characters)"
    assert line is not None and f"custom attributes {cut};" in line, line
    assert "smoke request: application/json, custom attributes" in line
    assert "  " not in line  # Task 17 review I-1: no run of spaces, whatever the width the terminal wraps it at
    w = card_text.warning_line({"code": "c", "message": "a" * 40 + "  deletes:   0"})
    assert w == "warning c: " + "a" * 40 + " \\u{0020}deletes: \\u{0020}\\u{0020}0"
    assert len(_lines(sample_doc(smoke=smoke))) == len(_lines(sample_doc(smoke=HERO_SMOKE)))
