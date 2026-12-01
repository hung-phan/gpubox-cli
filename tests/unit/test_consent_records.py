"""The pending record on real files in a temp HOME (design 5.4 steps 4, 5, 8; P6 salvage section 2's consent row):
a 128-bit nonce, supersede by main's rule (a newer plan of the same command replaces the older ones) and never an
`applying` plan, 30 minutes from the render, event-first claims, refusals and ends, so a failed event changes nothing,
and a second decision on a used-up plan is no-pending-plan. The gate files the plan and never prompts (R10)."""

import fcntl
import io
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpubox import consent, state
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter, parse_ts, read_events, validate_doc
from gpubox.plan import plan_hash
from tests.harness.helpers import DEP, sample_doc

T0 = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)  # C2: one fixed test time, and strings that match it


@pytest.fixture(autouse=True)
def _home(gpubox_home):
    return gpubox_home  # every test here writes ~/.gpubox under a temp HOME


def _phases(path: Path) -> list[tuple[str, str]]:
    return [(e["phase"], e["status"]) for e in read_events(path)]


def test_the_record_holds_the_plan_its_expiry_and_a_nonce():
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    assert rec["plan"] == doc and rec["status"] == "pending" and rec["expires_at"] == "2026-10-12T10:30:00.000Z"
    assert len(rec["nonce"]) == 32 and int(rec["nonce"], 16) >= 0  # 128 bits, hex
    assert set(rec) == {
        "v",
        "deployment",
        "command",
        "plan_hash",
        "created_at",
        "expires_at",
        "status",
        "target",
        "account",
        "region",
        "price_per_hour",
        "nonce",
        "plan",
    }
    assert json.loads(consent.PendingPlan(DEP, doc["plan_hash"]).path.read_text()) == rec  # what's on disk


def test_an_unchanged_plan_keeps_its_nonce_and_expiry():
    doc = sample_doc()
    first = consent.write_pending(doc, T0)
    again = consent.write_pending(doc, T0 + timedelta(minutes=20))
    assert (again["nonce"], again["expires_at"]) == (first["nonce"], first["expires_at"])


def test_an_expired_plan_gets_a_new_record_and_nonce():
    doc = sample_doc()
    first = consent.write_pending(doc, T0)
    again = consent.write_pending(doc, T0 + timedelta(minutes=31))
    assert again["nonce"] != first["nonce"] and again["expires_at"] == "2026-10-12T11:01:00.000Z"
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [e["error"]["code"] for e in failed] == ["expired"]  # the old one was announced as it went


def test_a_newer_plan_of_the_same_command_supersedes_the_older_ones_only():
    """Main's rule (P6 salvage section 2): re-running a command replaces its older pending plans; another command's
    plan, one being applied, and a damaged record are left as they are."""
    old, stop = sample_doc(instance_type="ml.g6.xlarge"), sample_doc(command="stop")
    consent.write_pending(old, T0)
    consent.write_pending(stop, T0)
    damaged = state.pending_dir(DEP) / f"{'b' * 64}.json"
    damaged.write_text("{not json")
    new = consent.write_pending(sample_doc(), T0 + timedelta(minutes=1))
    assert consent.PendingPlan(DEP, old["plan_hash"]).load()["status"] == "superseded"
    assert consent.PendingPlan(DEP, stop["plan_hash"]).load()["status"] == "pending"
    assert new["status"] == "pending" and damaged.read_text() == "{not json"
    failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
    assert [(e["detail"]["plan_hash"], e["error"]["code"]) for e in failed] == [(old["plan_hash"], "superseded")]


def test_refiling_never_touches_an_applying_plan():
    doc = sample_doc()
    consent.write_pending(doc, T0)
    _, rec = consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0)
    again = consent.write_pending(doc, T0 + timedelta(minutes=1))
    assert again["status"] == "applying" and again["nonce"] == rec["nonce"]
    other = sample_doc(instance_type="ml.c6i.xlarge")  # a new hash for the same command
    consent.write_pending(other, T0 + timedelta(minutes=2))
    still = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    assert still["status"] == "applying"  # supersede touches only pending plans


def test_the_nonce_must_match_and_a_second_decision_is_no_pending_plan():
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0, nonce="0" * 32)
    assert e.value.code == "stale-nonce"
    approval, claimed = consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    assert claimed["status"] == "applying" and approval.plan_hash == doc["plan_hash"]
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    assert e.value.code == "applying"  # claimed once
    consent.PendingPlan(DEP, doc["plan_hash"]).consume()
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    for decide in (
        lambda: consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0, nonce=rec["nonce"]),
        lambda: consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", now=T0, nonce=rec["nonce"]),
    ):
        with pytest.raises(GpuboxError) as e:
            decide()
        assert e.value.code == "no-pending-plan"
    fresh = consent.write_pending(doc, T0 + timedelta(minutes=1))  # the same plan again: a new record, a new nonce
    assert fresh["nonce"] != rec["nonce"]
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(
            via="ui", now=T0 + timedelta(minutes=1), nonce=rec["nonce"]
        )
    assert e.value.code == "stale-nonce"  # the old page's nonce claims nothing


def test_expiry_counts_from_the_render():
    doc = sample_doc()
    consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0 + timedelta(minutes=30))
    assert e.value.code == "expired"


def test_the_gate_files_the_plan_and_never_prompts():
    """R10: a gated command never prompts, whatever its stdin is: the plan is filed, `needs-approval` goes to the
    events, and the result names where to approve it."""
    doc = sample_doc()
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, now=T0)
    r = n.value.result
    validate_doc("needs-approval", r)
    assert r["approve_at"] == ["gpubox ui", "gpubox approve"] and r["expires_at"] == "2026-10-12T10:30:00.000Z"
    assert (r["command"], r["deployment"], r["plan_hash"]) == ("deploy", DEP, doc["plan_hash"])
    # trial 17: --json carries the ready approve line; the resources only when the caller lists them (a cluster's)
    assert r["approve_line"] == f"gpubox approve -d {DEP} --command deploy" and "resources" not in r
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, now=T0, listed=True)
    validate_doc("needs-approval", n.value.result)
    assert n.value.result["resources"] == doc["resources"]
    e = read_events(state.events_path(DEP))[-1]
    assert (e["phase"], e["status"]) == ("consent", "needs-approval")
    assert e["detail"] == {
        "plan_hash": doc["plan_hash"],
        "expires_at": "2026-10-12T10:30:00.000Z",
        "approve_at": ["gpubox ui", "gpubox approve"],
    }
    rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    assert rec["status"] == "pending"


def test_a_failed_gate_plan_is_filed_for_gpubox_approve_only():
    """Final review 7: gpubox ui refuses a plan whose eval gate didn't pass (gate-needs-terminal), so its event and
    result name only gpubox approve, where the person types the override."""
    doc = {**sample_doc(), "gate": {"verdict": "failed", "why": "the 95% lower bound -0.0100 <= +0.00"}}
    doc["plan_hash"] = plan_hash(doc)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, now=T0)
    validate_doc("needs-approval", n.value.result)
    assert n.value.result["approve_at"] == ["gpubox approve"]
    e = read_events(state.events_path(DEP))[-1]
    assert e["detail"]["approve_at"] == ["gpubox approve"]


def test_a_dead_apply_uses_its_plan_up():
    doc, other = sample_doc(), sample_doc(command="stop")
    consent.write_pending(doc, T0)
    waiting = consent.write_pending(other, T0)  # another command's plan, still waiting: not the dead apply's
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0)
    assert consent.end_dead_apply(DEP)
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    assert consent.PendingPlan(DEP, other["plan_hash"]).load()["nonce"] == waiting["nonce"]


def test_refusing_checks_the_page_s_nonce_like_approving():
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", now=T0, nonce="0" * 32)
    assert (e.value.code, e.value.cause) == (
        "stale-nonce",
        f"plan {doc['plan_hash'][:12]} was filed again or replaced since this page loaded",
    )
    assert consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()  # a stale page refuses nothing
    consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", now=T0, nonce=rec["nonce"])
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    (e,) = read_events(state.events_path(DEP))
    assert (e["error"]["code"], e["error"]["cause"]) == (
        "refused",
        f"plan {doc['plan_hash'][:12]} was refused in gpubox ui",
    )


@pytest.mark.parametrize("decide", ["approve", "refuse"])
def test_a_terminal_s_stale_nonce_names_gpubox_approve_not_a_page(decide):
    """Task 13: `gpubox approve` claims (or refuses) with the nonce of the record it showed. One filed again since is
    refused in a terminal's words: there is no page to reload."""
    doc = sample_doc()
    consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        if decide == "approve":
            consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="approve", now=T0, nonce="0" * 32)
        else:
            consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="approve", now=T0, nonce="0" * 32)
    assert (e.value.code, e.value.cause, e.value.fix) == (
        "stale-nonce",
        f"plan {doc['plan_hash'][:12]} was filed again or replaced since gpubox approve showed it",
        "run gpubox approve again, review the plan as it is now, then approve",
    )
    assert (
        consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"
        and read_events(state.events_path(DEP)) == []
    )


class LockProbe(io.StringIO):
    """A terminal that notes, at each write, whether the deployment's pending-dir lock is held: a non-blocking flock
    on a fresh fd of that folder (flock is per open file, so begin_apply's own lock blocks it in this process too)."""

    def __init__(self, folder: Path):
        super().__init__()
        self.folder, self.under_lock = folder, []

    def write(self, s: str) -> int:
        fd = os.open(self.folder, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.under_lock.append(False)
        except BlockingIOError:
            self.under_lock.append(True)
        finally:
            os.close(fd)
        return super().write(s)


def test_a_claim_s_consent_event_goes_through_the_caller_s_emitter_and_shows_once_the_lock_is_gone():
    """gpubox approve hands begin_apply its own Emitter, so the run knows the approval is on record (em.last) if a
    signal lands before the apply starts, and the person sees `consent succeeded`. Review minor 3: never under the
    pending-dir lock, where a stopped terminal (Ctrl-S) or a stalled pipe would stall gpubox ui's decisions: begin_apply
    writes it and shows nothing; the caller shows it after (Emitter.show_unshown)."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    out = LockProbe(state.pending_dir(DEP))
    em = Emitter(DEP, path=state.events_path(DEP), json_out=True, out=out)
    consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="approve", now=T0, nonce=rec["nonce"], emitter=em)
    assert em.last is not None and (em.last["phase"], em.last["status"]) == ("consent", "succeeded")
    assert em.last == read_events(state.events_path(DEP))[-1] and out.getvalue() == ""
    assert em.last["detail"] == {"plan_hash": doc["plan_hash"], "via": "approve"}
    em.show_unshown()
    assert json.loads(out.getvalue()) == em.last and out.under_lock == [False]
    em.show_unshown()  # shown once
    assert out.getvalue().count("\n") == 1


def test_a_damaged_record_beside_a_dead_apply_never_stops_ending_it():
    """Review M4: end_dead_apply skips a record it can't read."""
    doc = sample_doc()
    consent.write_pending(doc, T0)
    Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0)
    state.pending_dir(DEP).joinpath(f"{'b' * 64}.json").write_text("{not json")
    assert consent.end_dead_apply(DEP)
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()


def test_a_claim_whose_record_can_t_be_written_after_its_event_ends_the_consent_and_stays_pending():
    """B1's other half: after its event, the claim's own write can still fail (a full disk; here a folder stands where
    its temp file goes, so the open fails EISDIR). The consent then ends with its one `failed` event, write-failed,
    so no follow waits on an apply that never started and no dead apply is ended. The record stays `pending`, with
    its nonce, and claims once it can be written."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    h, events = doc["plan_hash"], state.events_path(DEP)
    Emitter(DEP, path=events, json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    path = consent.PendingPlan(DEP, h).path
    blocker = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    blocker.mkdir()
    try:
        with pytest.raises(GpuboxError) as e, consent.ApplyLock(DEP):
            consent.PendingPlan(DEP, h).begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    finally:
        blocker.rmdir()
    assert (e.value.code, e.value.emitted) == ("write-failed", True) and "approve again" in e.value.fix
    assert consent.PendingPlan(DEP, h).load() == rec
    lines = read_events(events)
    assert _phases(events) == [("plan", "started"), ("consent", "succeeded"), ("consent", "failed")]
    assert lines[-1]["error"]["code"] == "write-failed" and consent.unfinished(lines) is None
    assert consent.end_dead_apply(DEP) is False
    assert consent.PendingPlan(DEP, h).begin_apply(via="ui", now=T0, nonce=rec["nonce"])[1]["status"] == "applying"


def _unwritable_events() -> Path:
    """The deployment's events file made unwritable for real: a folder stands at its path, so every append fails
    EISDIR. It stands for any fault of that write (a full disk, a permission)."""
    path = state.events_path(DEP)
    path.mkdir()
    return path


def test_an_event_that_fails_changes_no_record():
    """Fix rounds 4 and 5, B1: every change to a record comes after its event, under the pending-dir lock, so a
    claim, a refusal, a supersede or an expiry whose event can't be written leaves the record as it was, and works once
    the events can be written again."""
    old = sample_doc(instance_type="ml.g6.xlarge")
    first = consent.write_pending(old, T0)
    events = _unwritable_events()
    for change in (
        lambda: consent.PendingPlan(DEP, old["plan_hash"]).begin_apply(via="ui", now=T0, nonce=first["nonce"]),
        lambda: consent.PendingPlan(DEP, old["plan_hash"]).refuse(via="ui", now=T0, nonce=first["nonce"]),
        lambda: consent.write_pending(sample_doc(), T0),  # supersedes `old`: its announcement fails
        lambda: consent.expire_due(DEP, T0 + timedelta(minutes=31)),
    ):
        with pytest.raises(OSError):
            change()
        assert consent.PendingPlan(DEP, old["plan_hash"]).load() == first  # still pending, approvable
    assert not consent.PendingPlan(DEP, sample_doc()["plan_hash"]).path.exists()
    events.rmdir()
    assert consent.expire_due(DEP, T0 + timedelta(minutes=31)) == 1 and consent.expire_due(DEP, T0) == 0
    assert [x["error"]["code"] for x in read_events(events)] == ["expired"]


# P6 salvage T2, section 3: the pending record is untrusted input (a process the agent controls writes it), so its
# identity fields are checked before it is shown or claimed.


def _edited(**fields) -> tuple[Path, dict]:
    """A plan filed at T0, then its record edited on disk as an agent could: `fields` replace its own."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    edited = {**rec, **fields}
    state.atomic_write_json(path, edited)
    return path, edited


BAD_IDENTITY = {
    "a deployment that isn't its folder": (
        {"deployment": "other-0a1b2c"},
        "its deployment isn't the folder it is filed in",
    ),
    "a deployment that isn't an ID": ({"deployment": "../other"}, "its deployment isn't the folder it is filed in"),
    "a hash that isn't its stem": ({"plan_hash": "f" * 64}, "its plan hash isn't its file name"),
    "a hash that isn't 64 hex": ({"plan_hash": "F" * 64}, "its plan hash isn't its file name"),
    "an unknown command": (
        {"command": "logs"},
        "its command isn't deploy, stop, start, idle, down, benchmark or train",
    ),
    "an unknown target": ({"target": "mars"}, "its target isn't one gpubox knows"),
    "a future created_at": ({"created_at": "2026-10-12T10:05:00.000Z"}, "it says it was filed in the future"),
    "a created_at that isn't a time": ({"created_at": "yesterday"}, "its times aren't gpubox's timestamps"),
    "an expires_at that isn't a time": ({"expires_at": "2026-10-12 10:30"}, "its times aren't gpubox's timestamps"),
    "no nonce": ({"nonce": 7}, "it has no nonce to bind its approval to"),
    "a plan that isn't one": ({"plan": ["deploy"]}, "its plan's app dir, region or instance type isn't text"),
}


@pytest.mark.parametrize("case", BAD_IDENTITY)
def test_each_bad_identity_field_marks_the_record_damaged_and_unapprovable(case):
    """Each check (section 3): the deployment an ID equal to its folder, the hash 64 hex characters equal to its stem,
    a known command and target, a creation time that isn't in the future. A record that fails one is listed apart as
    damaged, by the folder and file it sits at, and is neither approved nor refused-by-claim: nothing is written."""
    fields, why = BAD_IDENTITY[case]
    path, rec = _edited(**fields)
    assert consent.PendingPlan.at(path).check_record(rec, T0) == why
    good, damaged = consent.list_records(T0)
    assert good == [] and consent.list_pending(T0) == []
    refusable = bool(consent.HASH_RE.match(path.stem))  # fix 3, M-a: its file named by a plan hash
    assert damaged == [{"deployment": DEP, "plan_hash": path.stem, "cause": why, "refusable": refusable}]
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, path.stem).begin_apply(via="ui", now=T0, nonce=str(rec.get("nonce")))
    assert (e.value.code, e.value.cause) == ("damaged-record", f"the pending record is damaged: {why}")
    assert e.value.fix == consent.DAMAGED_FIX
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, path.stem).approvable(now=T0)
    assert e.value.code == "damaged-record"
    assert read_events(state.events_path(DEP)) == [] and json.loads(path.read_text()) == rec


def test_a_sound_record_passes_and_its_plan_inputs_may_be_absent():
    path, rec = _edited()
    assert consent.PendingPlan.at(path).check_record(rec, T0) is None
    stop = sample_doc(command="stop")
    stop.pop("instance_type")
    filed = consent.write_pending({**stop, "app_dir": None}, T0)
    assert consent.PendingPlan(DEP, stop["plan_hash"]).check_record(filed, T0) is None
    good, damaged = consent.list_records(T0)
    assert {r["plan_hash"] for r in good} == {rec["plan_hash"], stop["plan_hash"]} and damaged == []


def test_an_expiry_a_day_out_is_capped_at_30_minutes_from_its_creation():
    """Section 3: the expiry is the earlier of expires_at and created_at + 30 min. A record that says it waits a day
    isn't damaged; it just isn't believed: it expires 30 minutes after it was filed, wherever it is read."""
    path, rec = _edited(expires_at="2026-10-13T10:00:00.000Z")
    assert consent.PendingPlan.at(path).check_record(rec, T0) is None
    assert consent.PendingRecord.from_dict(rec).expiry() == T0 + timedelta(minutes=30)
    assert consent.PendingRecord.from_dict(rec).effective_status(T0 + timedelta(minutes=29)) == "pending"
    assert consent.PendingRecord.from_dict(rec).effective_status(T0 + timedelta(minutes=30)) == "expired"
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, rec["plan_hash"]).begin_apply(
            via="ui", now=T0 + timedelta(minutes=31), nonce=rec["nonce"]
        )
    assert e.value.code == "expired"
    assert consent.expire_due(DEP, T0 + timedelta(minutes=31)) == 0  # the claim's check ended it already, once
    assert [x["error"]["code"] for x in read_events(state.events_path(DEP))] == ["expired"]
    sooner = {**rec, "expires_at": "2026-10-12T10:10:00.000Z"}  # an earlier one stands
    assert consent.PendingRecord.from_dict(sooner).expiry() == T0 + timedelta(minutes=10)
    assert consent.PendingRecord.from_dict({**rec, "created_at": "not a time"}).expiry() == consent.parse_ts(
        rec["expires_at"]
    )


def test_a_record_that_isn_t_one_is_damaged_at_its_claim_too():
    """A record whose fields aren't text, or a file that is JSON but no object, is refused damaged-record where it is
    claimed (approvable, begin_apply), as the listing skips it: nothing is written."""
    path, rec = _edited(status=7)
    assert consent.PendingPlan.at(path).check_record(rec, T0) == consent.UNREADABLE
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, path.stem).begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    assert e.value.code == "damaged-record"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, path.stem).approvable(now=T0)
    assert (e.value.code, e.value.cause) == ("damaged-record", consent.damaged_cause(consent.UNREADABLE))
    assert read_events(state.events_path(DEP)) == []


def test_a_plan_rewritten_into_something_that_isn_t_one_is_not_intact():
    """intact: the record's own plan still has its hash. One an agent rewrote (a smoke request that isn't one, a plan
    that isn't an object) doesn't, and is never a crash: the approval refuses it plan-changed."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    assert consent.PendingRecord.from_dict(rec).intact()
    assert not consent.PendingRecord.from_dict({**rec, "plan": {**doc, "smoke": "not a request"}}).intact()
    assert not consent.PendingRecord.from_dict({**rec, "plan": ["deploy"]}).intact()


@pytest.mark.parametrize("text", ["{not json", "[" * 200_000], ids=["not-json", "too-deep"])
def test_a_record_that_can_t_be_read_is_listed_as_damaged_too(text):
    """A file in a pending folder that isn't a record (not JSON, or no record's fields) is damaged: listed apart, so
    the person sees it, and never shown or claimed. Records that ended (superseded, expired) aren't listed at all.
    Audit core.3: JSON nested past the parser's stack (a RecursionError) is damaged too, never a crash."""
    doc = sample_doc()
    consent.write_pending(sample_doc(instance_type="ml.g6.xlarge"), T0)
    consent.write_pending(doc, T0)  # supersedes the first
    junk = state.pending_dir(DEP) / f"{'b' * 64}.json"
    junk.write_text(text)
    good, damaged = consent.list_records(T0)
    assert [r["plan_hash"] for r in good] == [doc["plan_hash"]]
    cause = "it can't be read as a pending record"
    assert damaged == [{"deployment": DEP, "plan_hash": "b" * 64, "cause": cause, "refusable": True}]
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, "b" * 64).approvable(now=T0)
    assert e.value.code == "damaged-record"
    assert consent.expire_due(DEP, T0) == 0 and junk.exists()  # younger than TTL: left for the person to refuse


# Salvage T2 fix round 1 (t2-review.md): I1, I2, M1, M2, M6, M7, N2.


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda rec: {**rec, "command": "down"}, "its command isn't its plan's"),
        (lambda rec: {**rec, "plan": {**rec["plan"], "deployment": "other-0a1b2c"}}, "its deployment isn't its plan's"),
    ],
    ids=["command", "deployment"],
)
def test_a_record_whose_command_or_deployment_isn_t_its_plans_is_damaged(edit, why):
    """I1: the top-level command (which decides apply or teardown) and deployment aren't hashed, so a record whose
    own differ from its plan's is damaged: never shown or claimed, and its claim writes nothing. Fix 3, M-a: the
    person can refuse it, by its folder and file name alone (its nonce isn't believed): the file goes, and one
    `consent failed refused` is written under the folder it sits in."""
    doc = sample_doc()
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = edit(consent.write_pending(doc, T0))
    state.atomic_write_json(path, rec)
    assert consent.PendingPlan.at(path).check_record(rec, T0) == why
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    assert (e.value.code, e.value.cause) == ("damaged-record", consent.damaged_cause(why))
    assert read_events(state.events_path(DEP)) == [] and json.loads(path.read_text()) == rec
    consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", now=T0, nonce="")
    (event,) = read_events(state.events_path(DEP))
    assert (event["phase"], event["status"], event["error"]["code"]) == ("consent", "failed", "refused")
    assert event["detail"] == {"plan_hash": doc["plan_hash"], "via": "ui"} and not path.exists()


class Calls:
    """A real target that touches nothing: it notes which entry point a claimed plan reached, with that plan's own
    command (as test_ui's LocalTarget, it fakes no cloud)."""

    name = "sagemaker"

    def __init__(self):
        self.called: list[tuple[str, str]] = []

    def apply(self, plan, approval, emit):
        self.called.append(("apply", plan["command"]))
        return {"command": plan["command"], "deployment": plan["deployment"]}

    def teardown(self, plan, approval, emit):
        self.called.append(("teardown", plan["command"]))
        return {}


def test_run_claimed_runs_its_plans_own_command_whatever_the_record_says():
    """I1: run_claimed takes the command from the plan it applies (the approving process's own render), never from
    the record's top level: a deploy plan under a record that says `down` is applied as a deploy, never torn down."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    lock, pending = consent.ApplyLock(DEP).acquire(), consent.PendingPlan(DEP, doc["plan_hash"])
    approval, claimed = pending.begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    t, em = Calls(), Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    pending.run_claimed(t, {**claimed, "command": "down", "plan": doc}, approval, em, lock, bug=lambda _e: "bug")
    assert t.called == [("apply", "deploy")] and not pending.path.exists()
    consent.ApplyLock(DEP).acquire().release()  # the lock went with the run


@pytest.fixture
def planned():
    """A stand-in target that plans offline (tests/harness/stand_in.py PlannedTarget), registered for one test."""
    from gpubox import targets
    from tests.harness.stand_in import PlannedTarget

    t = PlannedTarget()
    targets.register(t)
    try:
        yield t
    finally:
        targets.unregister("sagemaker")


def _plan_changed_events() -> list[dict]:
    return [
        e
        for e in read_events(state.events_path(DEP))
        if (e["phase"], e["status"], (e.get("error") or {}).get("code")) == ("consent", "failed", "plan-changed")
    ]


def test_rendered_checks_the_records_own_plan_before_it_renders(planned):
    """N2: an edited record's own plan (it no longer has its hash) is plan-changed before any render: nothing is
    read from AWS or the Hub for it. M7: the cause says what it can, the plan's own hash, and no field it can't know."""
    from tests.harness.stand_in import file_plan

    rec = file_plan()
    before = planned.renders
    edited = {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}}
    with pytest.raises(GpuboxError) as e:
        consent.rendered(edited)
    assert (e.value.code, e.value.fix) == ("plan-changed", consent.PLAN_CHANGED_FIX) and planned.renders == before
    h12 = rec["plan_hash"][:12]
    assert e.value.cause == f"the deploy plan your agent filed (plan {h12}) no longer has the hash it was filed under"
    assert _plan_changed_events() == []  # no `via`: nothing to say where it was found, so nothing is written


def test_a_render_that_differs_names_the_fields_and_writes_one_event_per_filing(planned):
    """M7: plan-changed names the top-level hashed fields that differ (gpubox's own names). I2: the first time an
    approving process's render finds it for a filing, one `consent failed plan-changed` event ends the agent's wait
    (via approve or ui, fix "plan again"); finding it again, there or anywhere, writes none. A later filing of the same
    plan is a new one, and gets its own."""
    from tests.harness.stand_in import file_plan

    rec = file_plan()
    planned.fields["price_per_hour"] = {"usd": 9.99, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    planned.fields["requests"] = [{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "update", "request": {}}]
    for via in ("approve", "approve", "ui", None):
        with pytest.raises(GpuboxError) as e:
            consent.rendered(rec, via=via)
    h12 = rec["plan_hash"][:12]
    assert e.value.cause == (
        f"the deploy plan your agent filed (plan {h12}) isn't the plan gpubox renders for it now: its price_per_hour "
        "and requests differ"
    )
    (event,) = _plan_changed_events()
    assert event["detail"] == {"plan_hash": rec["plan_hash"], "via": "approve"}
    assert (event["error"]["cause"], event["error"]["fix"]) == (e.value.cause, "plan again")
    consent.PendingPlan(DEP, rec["plan_hash"]).refuse(via="approve")
    price = planned.fields.pop("price_per_hour")
    planned.fields.pop("requests")
    time.sleep(0.01)  # a later filing: after the event, to the millisecond
    again = file_plan()  # the same plan filed again
    assert again["plan_hash"] == rec["plan_hash"] and again["created_at"] > event["ts"]
    planned.fields["price_per_hour"] = price
    with pytest.raises(GpuboxError) as e:
        consent.rendered(again, via="ui")
    assert e.value.cause.endswith(": its price_per_hour differs")
    assert [x["detail"]["via"] for x in _plan_changed_events()] == ["approve", "ui"]


def test_a_quality_risk_the_project_gained_after_filing_is_plan_changed_with_its_one_event(planned):
    """Merge review consent-1: a plan filed without a quality risk, whose gpubox.toml then gains a setting that
    changes outputs: the approval's render (without the flag the record never had) refuses it at the eval gate, which
    the person must never be told to clear by re-running a gated command (P6). It is plan-changed instead, naming
    quality_risk ("ask your agent to plan again"), with the plan's one event that ends the agent's wait."""
    from gpubox import targets
    from gpubox.contracts import engine_args as knobs
    from tests.harness.stand_in import PlannedTarget, file_plan

    rec = file_plan()
    assert not rec["plan"].get("quality_risk")

    class Gated(PlannedTarget):
        """The stand-in, with gpubox.toml now holding [engine_args] dtype = "float32" (the real gate decides)."""

        def plan(self, ctx):
            knobs.check("vllm", {"dtype": "float32"}, accept_quality_risk=ctx.accept_quality_risk)
            return super().plan(ctx)

    targets.register(Gated())
    for via in ("approve", "ui"):
        with pytest.raises(GpuboxError) as e:
            consent.rendered(rec, via=via)
        assert (e.value.code, e.value.fix) == ("plan-changed", consent.PLAN_CHANGED_FIX)
        assert e.value.cause.endswith(": its quality_risk differs"), e.value.cause
    (event,) = _plan_changed_events()
    assert event["detail"] == {"plan_hash": rec["plan_hash"], "via": "approve"}


def test_the_claim_s_own_plan_changed_writes_the_one_event_too():
    """I2: the claim's check of the record's own plan (intact) writes the plan's one plan-changed event, as a render
    does: a second claim, or a later render, adds none."""
    doc = sample_doc()
    rec = consent.write_pending(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    edited = {**rec, "plan": {**doc, "instance_type": "ml.g6.xlarge"}}
    state.atomic_write_json(path, edited)
    for _ in range(2):
        with pytest.raises(GpuboxError) as e:
            consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", nonce=rec["nonce"])
        assert e.value.code == "plan-changed"
    with pytest.raises(GpuboxError):
        consent.rendered(edited, via="approve")
    (event,) = _plan_changed_events()
    assert event["detail"] == {"plan_hash": doc["plan_hash"], "via": "ui"} and event["error"]["fix"] == "plan again"
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"


def test_a_render_s_refusal_reaches_the_person_escaped_and_capped(planned):
    """M1: a render's own refusal can quote what the record gave it (an instance type, a region, an app dir): the
    error approve and the page show is printable ASCII and at most PROBLEM_SHOWN characters, with its start, its end
    and its length past that, whatever the agent wrote."""
    from tests.harness.stand_in import PlannedTarget, file_plan

    plant = "ml.c7i.xlarge" + chr(0x202E) + "exe.txt" + "A" * 5000
    rec = file_plan(instance_type=plant)

    class Refusing(PlannedTarget):
        """The stand-in, whose render refuses the instance type it was given, quoting it (as the real target does)."""

        def plan(self, ctx):
            raise GpuboxError("preflight", "instance-not-allowed", f"{ctx.app.instance_type} is not allowlisted", plant)

    from gpubox import targets

    targets.register(Refusing())
    with pytest.raises(GpuboxError) as e:
        consent.rendered(rec, via="ui")
    for text in (e.value.cause, e.value.fix):
        assert all(" " <= c <= "~" for c in text) and len(text) <= consent.PROBLEM_SHOWN, len(text)
        assert "\\u{202E}" in text and "characters)" in text
    assert e.value.code == "instance-not-allowed" and _plan_changed_events() == []


def test_a_pending_record_that_isn_t_a_plain_file_is_never_read():
    """M6: pending records are read through safe_read's capped, no-follow read, so a planted link (to /dev/zero), a
    FIFO or a file over the cap is damaged, never followed, waited on or read whole; the sound record beside them
    still lists. M2: approving one is damaged-record (409 on the page), never a crash. Fix 3, M-a: refusing one
    removes the file itself (a link goes, never what it names), with one `consent failed refused` each."""
    doc = sample_doc()
    consent.write_pending(doc, T0)
    pdir = state.pending_dir(DEP)
    (pdir / f"{'a' * 64}.json").symlink_to("/dev/zero")
    os.mkfifo(pdir / f"{'b' * 64}.json")
    with (pdir / f"{'c' * 64}.json").open("wb") as fh:
        fh.truncate(consent.RECORD_CAP + 1)  # sparse: over the cap by its size alone
    (pdir / f"{'d' * 64}.json").write_text("{not json", encoding="utf-8")
    good, damaged = consent.list_records(T0)
    assert [r["plan_hash"] for r in good] == [doc["plan_hash"]]
    assert sorted((d["plan_hash"], d["cause"]) for d in damaged) == [(c * 64, consent.UNREADABLE) for c in "abcd"]
    hashes = [c * 64 for c in "abcd"]
    for h in hashes:
        for decide in (
            lambda h=h: consent.PendingPlan(DEP, h).approvable(now=T0),
            lambda h=h: consent.PendingPlan(DEP, h).begin_apply(via="ui", now=T0, nonce="n"),
            lambda h=h: consent.PendingPlan(DEP, h).load_checked(T0),
        ):
            with pytest.raises(GpuboxError) as e:
                decide()
            assert (e.value.code, e.value.cause) == ("damaged-record", consent.damaged_cause(consent.UNREADABLE)), h
        consent.PendingPlan(DEP, h).refuse(via="ui", now=T0, nonce="n")
        assert not os.path.lexists(pdir / f"{h}.json"), h
    assert consent.RECORD_CAP > 8 * 2**20  # above a 6 MiB smoke body's base64
    events = read_events(state.events_path(DEP))
    assert [(e["error"]["code"], e["detail"]["plan_hash"]) for e in events] == [("refused", h) for h in hashes]
    assert [r["plan_hash"] for r in consent.list_records(T0)[0]] == [doc["plan_hash"]] and Path("/dev/zero").exists()


# Salvage T2 fix round 2 (t2-rereview-1.md): R1, R2, Nit 1.

CORRUPT = "{not json\n"  # a complete line that isn't JSON: the agent can write one into its deployment's events
EVENT_LOGGED = "couldn't write the plan-changed event"


def test_a_corrupt_events_file_never_turns_plan_changed_into_an_error(planned, capsys):
    """R1: the plan-changed event's check and write never raise. With a line in the events file that isn't JSON,
    a render (approve's, the page's) and the claim still refuse plan-changed. Fix 3: the check reads no events (its
    filing's own mark: M-b, Nit a), so the one event is appended after that line, and nothing goes wrong to log."""
    from tests.harness.stand_in import file_plan

    rec = file_plan()
    edited = {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}}
    state.atomic_write_json(consent.PendingPlan(DEP, rec["plan_hash"]).path, edited)
    state.events_path(DEP).write_text(CORRUPT, encoding="utf-8")
    for find in (
        lambda: consent.rendered(edited, via="approve"),
        lambda: consent.PendingPlan(DEP, rec["plan_hash"]).begin_apply(via="ui", nonce=rec["nonce"]),
        lambda: consent.rendered(edited, via="ui"),
    ):
        with pytest.raises(GpuboxError) as e:
            find()
        assert e.value.code == "plan-changed"
    assert EVENT_LOGGED not in capsys.readouterr().err
    first, *more = state.events_path(DEP).read_text(encoding="utf-8").splitlines(keepends=True)
    assert first == CORRUPT and len(more) == 1
    event = json.loads(more[0])
    assert (event["error"]["code"], event["detail"]) == (
        "plan-changed",
        {"plan_hash": rec["plan_hash"], "via": "approve"},
    )
    marked = consent.PendingPlan(DEP, rec["plan_hash"]).load()
    assert {k: v for k, v in marked.items() if k != consent.CHANGED_MARK} == edited and marked[consent.CHANGED_MARK]


def test_an_event_that_can_t_be_written_is_logged_once_in_one_plain_line(planned, capsys):
    """R1 and Nit b: the deployment's events can't be written at all (its events file is a folder). Every finding
    still refuses plan-changed; the failure is logged once, as one plain line with its traceback ID (gpubox approve's
    terminal gets no traceback); and the filing isn't marked, so a later finding tries the event again."""
    from tests.harness.stand_in import file_plan

    rec = file_plan()
    edited = {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}}
    state.atomic_write_json(consent.PendingPlan(DEP, rec["plan_hash"]).path, edited)
    state.events_path(DEP).mkdir()
    for find in (
        lambda: consent.rendered(edited, via="approve"),
        lambda: consent.PendingPlan(DEP, rec["plan_hash"]).begin_apply(via="ui", nonce=rec["nonce"]),
        lambda: consent.rendered(edited, via="ui"),
    ):
        with pytest.raises(GpuboxError) as e:
            find()
        assert e.value.code == "plan-changed"
    err = capsys.readouterr().err
    (line,) = [x for x in err.splitlines() if x]
    assert EVENT_LOGGED in line and "internal error" in line and "Traceback" not in err, err
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load() == edited  # not marked


@pytest.mark.parametrize(
    "edit",
    [
        lambda rec: {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}},  # no longer has its hash
        lambda rec: {**rec, "command": "down"},  # damaged: its command isn't its plan's
        lambda rec: {**rec, "expires_at": "not a time"},  # damaged: its times aren't gpubox's
    ],
    ids=["plan", "command", "times"],
)
def test_a_re_plan_to_the_same_hash_replaces_a_record_the_agent_edited(edit):
    """R2: the agent edited its pending record (its own plan, or a field check_record refuses), and the approving
    processes refuse it; once the agent plans again (the same plan, so the same hash), that record is replaced: one
    `consent failed superseded` ends the filing, and the new one has a new nonce and a fresh created_at, so approve
    and the page show it afresh. A sound filing planned again is kept as before (its nonce and expiry)."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    state.atomic_write_json(path, edit(rec))
    later = T0 + timedelta(minutes=1)
    again = consent.write_pending(doc, later)
    assert again["nonce"] != rec["nonce"] and again["created_at"] == "2026-10-12T10:01:00.000Z"
    assert json.loads(path.read_text()) == again and consent.PendingPlan.at(path).check_record(again, later) is None
    assert consent.PendingRecord.from_dict(again).intact() and consent.PendingPlan(DEP, doc["plan_hash"]).approvable(
        now=later, nonce=again["nonce"]
    )
    (event,) = read_events(state.events_path(DEP))
    assert (event["phase"], event["status"], event["detail"]) == ("consent", "failed", {"plan_hash": doc["plan_hash"]})
    assert event["error"]["code"] == "superseded"
    assert consent.write_pending(doc, later + timedelta(minutes=1)) == again  # sound: kept, nothing written
    assert len(read_events(state.events_path(DEP))) == 1


def test_a_damaged_record_is_passed_over_by_the_sweeps_and_replaced_by_its_plan():
    """R2: nothing of a damaged record is believed, its times included (effective_status can't read an expires_at
    that isn't a time): a newer plan of the same command doesn't end it, the idle sweep passes it over while its file
    is younger than TTL (here it is, against the test's fixed clock), and one that says it already ended is replaced
    by its plan filed again, with no event for a filing that waited for nothing."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "expires_at": "not a time"})
    newer = sample_doc(instance_type="ml.g6.xlarge")
    assert consent.write_pending(newer, T0 + timedelta(minutes=1))["plan_hash"] != doc["plan_hash"]
    assert consent.expire_due(DEP, T0 + timedelta(hours=2)) == 1  # the newer one; the damaged one is passed over
    assert json.loads(path.read_text())["expires_at"] == "not a time"
    state.atomic_write_json(path, {**rec, "status": "superseded", "command": "down"})
    again = consent.write_pending(doc, T0 + timedelta(hours=3))
    assert (
        again["nonce"] != rec["nonce"]
        and consent.PendingPlan.at(path).check_record(again, T0 + timedelta(hours=3)) is None
    )
    codes = [x["error"]["code"] for x in read_events(state.events_path(DEP))]
    assert codes == ["expired"]


def test_an_unchanged_re_plan_after_plan_changed_keeps_its_filing_and_the_next_finding_is_new(planned):
    """Fix 3, M-b: a render found plan-changed (the stand-in planned another price): its one event, and the filing's
    mark, which the approving side writes and trusts as a hint only. The price came back and the agent planned
    again, unchanged: the record is kept (its nonce and created_at, so the person's card stays good) and only the mark
    goes, so the next render re-checks, and renders the plan to itself. Found plan-changed again after that, it is a
    new finding: its own event."""
    from tests.harness.stand_in import file_plan

    rec = file_plan()
    price = {"usd": 9.99, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    planned.fields["price_per_hour"] = price
    with pytest.raises(GpuboxError) as e:
        consent.rendered(rec, via="ui")
    assert e.value.code == "plan-changed"
    assert consent.PendingPlan(DEP, rec["plan_hash"]).load()[consent.CHANGED_MARK]
    planned.fields.pop("price_per_hour")
    again = file_plan()
    assert again == rec and json.loads(consent.PendingPlan(DEP, rec["plan_hash"]).path.read_text()) == rec
    assert consent.rendered(again, via="ui")["plan_hash"] == rec["plan_hash"]
    planned.fields["price_per_hour"] = price
    with pytest.raises(GpuboxError):
        consent.rendered(again, via="approve")
    vias = [x["detail"]["via"] for x in _plan_changed_events()]
    assert vias == ["ui", "approve"] and not [x for x in read_events(state.events_path(DEP)) if x["phase"] != "consent"]


def test_an_unchanged_re_plan_keeps_its_record_whatever_the_events_hold():
    """Fix 3, M-b: the events are the agent's to write, and planning again reads none of them: with a line in them
    that isn't JSON, five unchanged re-plans keep the one record, its nonce and expiry."""
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    state.events_path(DEP).write_text(CORRUPT, encoding="utf-8")
    nonces = {consent.write_pending(doc, T0 + timedelta(minutes=n))["nonce"] for n in range(1, 6)}
    assert nonces == {rec["nonce"]} and consent.PendingPlan(DEP, doc["plan_hash"]).load() == rec
    assert state.events_path(DEP).read_text(encoding="utf-8") == CORRUPT


def test_a_folder_named_like_a_record_is_listed_damaged_and_never_removed():
    """Fix 3, M-a: a folder named `<hash>.json` in a pending folder isn't a record: it is listed as damaged, its
    refusal says it is a folder (nothing is written, it stays), and the sweep leaves it past its TTL, with no event.
    A file that went is never ended (its mtime can't be read)."""
    h = "f" * 64
    folder = state.pending_dir(DEP) / f"{h}.json"
    folder.mkdir(parents=True)
    assert [(d["plan_hash"], d["cause"]) for d in consent.list_records()[1]] == [(h, consent.UNREADABLE)]
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(DEP, h).refuse(via="ui", nonce="")
    assert (e.value.code, e.value.cause) == ("damaged-record", consent.damaged_cause("it is a folder, not a file"))
    _age(folder, 31)
    assert consent.expire_due(DEP) == 0 and folder.is_dir() and not state.events_path(DEP).exists()
    assert not consent._damaged_ended(state.pending_dir(DEP) / "gone.json", None)


def test_a_filing_in_the_same_millisecond_as_an_event_gets_its_own_event():
    """Fix 3, Nit a: whether a filing's plan-changed is on record is its own mark, never a time compared to the
    millisecond. A record the agent edited is found plan-changed; the agent plans again in that same millisecond (the
    edited record is replaced: a new filing), edits it again, and that new filing gets its own event."""
    doc = sample_doc()
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = consent.write_pending(doc)
    state.atomic_write_json(path, {**rec, "plan": {**doc, "instance_type": "ml.g6.xlarge"}})
    with pytest.raises(GpuboxError):
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", nonce=rec["nonce"])
    (first,) = _plan_changed_events()
    again = consent.write_pending(doc, parse_ts(first["ts"]))  # the same millisecond as that event
    assert again["created_at"] == first["ts"] and again["nonce"] != rec["nonce"]
    state.atomic_write_json(path, {**again, "plan": {**doc, "instance_type": "ml.g6.xlarge"}})
    with pytest.raises(GpuboxError):
        consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", nonce=again["nonce"])
    assert len(_plan_changed_events()) == 2


def _age(path: Path, minutes: float) -> None:
    """The file at `path` as if last written `minutes` ago (its own mtime, never what a link names)."""
    t = time.time() - minutes * 60
    os.utime(path, (t, t), follow_symlinks=False)


def test_a_damaged_record_ends_30_minutes_after_its_file_was_written():
    """Fix 3, M-a: a damaged record is ended by its own identity, after TTL counted from its file's own mtime (none
    of its times are believed): the listing lists it no more, and expire_due removes the file with one `consent
    failed expired` under the folder it sits in (never the deployment it names), for a file named by a plan hash.
    A file named otherwise goes with no event. Younger, it stays, past a re-plan to another hash too."""
    other = "other-0a1b2c"
    doc = sample_doc()
    rec = consent.write_pending(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "deployment": other})  # damaged: it names another deployment
    junk = state.pending_dir(DEP) / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    newer = consent.write_pending(sample_doc(instance_type="ml.g6.xlarge"))  # a re-plan to another hash leaves it
    assert consent.expire_due(DEP) == 0
    assert sorted(d["plan_hash"] for d in consent.list_records()[1]) == sorted([doc["plan_hash"], "junk"])
    for p in (path, junk):
        _age(p, 31)
    assert consent.list_records()[1] == []
    assert consent.expire_due(DEP) == 2 and not path.exists() and not junk.exists()
    (event,) = read_events(state.events_path(DEP))
    assert (event["phase"], event["status"], event["error"]["code"]) == ("consent", "failed", "expired")
    assert event["detail"] == {"plan_hash": doc["plan_hash"]} and not state.events_path(other).exists()
    assert [r["plan_hash"] for r in consent.list_records()[0]] == [newer["plan_hash"]]  # the sound one stays


def test_a_future_mtime_counts_as_now_so_a_damaged_record_still_ends():
    """Fix 4, Nit 1: gpubox never writes a file in the future, so a damaged record's future mtime isn't believed: it
    counts as now at the latest (the file's ctime, which the kernel sets and the agent can't move back), so its 30
    minutes run from no later than when gpubox first saw it. A junk file, which no refusal can name, ends too."""
    doc = sample_doc()
    rec = consent.write_pending(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "deployment": "other-0a1b2c"})  # damaged: it names another deployment
    junk = state.pending_dir(DEP) / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    for p in (path, junk):
        _age(p, -365 * 24 * 60)  # a year ahead
    seen = datetime.now(timezone.utc)
    assert sorted(d["plan_hash"] for d in consent.list_records(seen)[1]) == sorted([doc["plan_hash"], "junk"])
    later = seen + timedelta(minutes=31)
    assert consent.list_records(later)[1] == []
    assert consent.expire_due(DEP, later) == 2 and not path.exists() and not junk.exists()


def test_a_damaged_record_of_a_running_apply_is_neither_refused_nor_expired():
    """Fix 4, N-2: while an apply of the deployment holds its apply lock (from before its consent until after its
    terminal event), a damaged record in its folder (here the claimed record, edited by the agent mid-apply) can't be
    refused: the refusal is `applying`, checked under the pending-dir lock the claim takes, so nothing is written and
    the file stays. The sweep leaves it too, past its TTL. Once the apply is over, the person can refuse it."""
    doc = sample_doc()
    rec = consent.write_pending(doc)
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    lock = consent.ApplyLock(DEP).acquire()
    try:
        _, claimed = consent.PendingPlan(DEP, doc["plan_hash"]).begin_apply(via="ui", nonce=rec["nonce"])
        state.atomic_write_json(path, {**claimed, "deployment": "other-0a1b2c"})  # damaged while it is applied
        before = read_events(state.events_path(DEP))
        with pytest.raises(GpuboxError) as e:
            consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", nonce="")
        assert (e.value.code, e.value.fix) == ("applying", f"follow it with: gpubox events --follow -d {DEP}")
        _age(path, 31)
        assert consent.expire_due(DEP) == 0 and path.exists()
        assert read_events(state.events_path(DEP)) == before
    finally:
        lock.release()
    consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="ui", nonce="")
    last = read_events(state.events_path(DEP))[-1]
    assert not path.exists() and (last["status"], last["error"]["code"]) == ("failed", "refused")


@pytest.mark.parametrize("linked", ["pending", "deployment"])
def test_a_linked_pending_folder_is_refused_and_lists_nothing(linked):
    """Fix 4, Nit 2: a pending folder is opened no-follow, from the deployments folder down, so one that is a link
    (or sits in a deployment folder that is one) is refused: nothing in it is listed under the link's deployment, a
    refusal through it is damaged-record and removes nothing, and the sweep passes it over. The record it points at
    stays the other deployment's own, listed once, under it, and no event is written anywhere."""
    doc = sample_doc()
    rec = consent.write_pending(doc)  # DEP's sound plan
    path = consent.PendingPlan(DEP, doc["plan_hash"]).path
    third, deployments = "third-0a1b2c", state.root() / "deployments"
    if linked == "pending":
        (deployments / third).mkdir()
        (deployments / third / "pending").symlink_to(state.pending_dir(DEP), target_is_directory=True)
    else:
        (deployments / third).symlink_to(deployments / DEP, target_is_directory=True)
    good, damaged = consent.list_records()
    assert [r["plan_hash"] for r in good] == [doc["plan_hash"]] and damaged == []
    with pytest.raises(GpuboxError) as e:
        consent.PendingPlan(third, doc["plan_hash"]).refuse(via="ui", nonce="")
    assert e.value.code == "damaged-record" and "link" in e.value.cause, e.value.cause
    _age(path, 31)
    assert consent.expire_due(third, datetime.now(timezone.utc) + timedelta(minutes=31)) == 0
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load() == rec and not state.events_path(DEP).exists()


def test_past_the_cap_a_problem_keeps_gpubox_s_own_escapes_single():
    """Nit 1: a refusal gpubox already escaped (app-dir-moved writes its path with shown()), past PROBLEM_SHOWN, is
    cut as the text it is: its escapes stay single and are never split, and the raw ones are escaped once."""
    from gpubox.escape import shown

    text = "the app dir /a" + shown(chr(0x202E)) + "b moved" + "x" * 1000 + chr(0x202E) + "end"
    out = consent.problem_text(text)
    assert out.startswith("the app dir /a\\u{202E}b moved") and out.endswith(f"\\u{{202E}}end ({len(text)} characters)")
    assert "\\\\" not in out and len(out) <= consent.PROBLEM_SHOWN and all(" " <= c <= "~" for c in out)
    short = "the app dir /a" + shown(chr(0x202E)) + "b moved"
    assert consent.problem_text(short) == short


class Crashes(Calls):
    """A target whose apply hits a bug (a KeyError), after it emits `events` (none: before its first phase)."""

    def __init__(self, events=(), gone=False):
        super().__init__()
        self.events, self.gone = events, gone

    def apply(self, plan, approval, emit):
        self.teardown(plan, approval, emit)

    def teardown(self, plan, approval, emit):
        for phase in self.events:
            emit.emit(phase, "started", {})
        if self.gone:
            consent.PendingPlan(DEP, plan["plan_hash"]).consume()  # the record can't be made pending again
        raise KeyError("boom")


def _claim_and_crash(target, command="down"):
    doc = sample_doc(command=command)
    rec = consent.write_pending(doc, T0)
    lock, pending = consent.ApplyLock(DEP).acquire(), consent.PendingPlan(DEP, doc["plan_hash"])
    approval, claimed = pending.begin_apply(via="ui", now=T0, nonce=rec["nonce"])
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(KeyError):
        pending.run_claimed(target, {**claimed, "plan": doc}, approval, em, lock, bug=lambda _e: "bug")
    failed = read_events(state.events_path(DEP))[-1]
    return pending, rec, failed


def test_a_bug_before_any_phase_leaves_the_plan_waiting_and_says_nothing_changed():
    pending, rec, failed = _claim_and_crash(Crashes())
    assert failed["status"] == "failed" and failed["error"]["code"] == "internal-error"
    assert "Nothing changed in AWS" in failed["error"]["fix"] and "gpubox status" in failed["error"]["fix"]
    assert json.loads(pending.path.read_text()) == rec  # pending again, with its nonce
    pending.begin_apply(via="ui", now=T0, nonce=rec["nonce"])  # approvable once more
    consent.ApplyLock(DEP).acquire().release()  # the lock went with the run


def test_a_bug_after_a_phase_started_uses_the_plan_up_and_says_something_may_have_changed():
    pending, _rec, failed = _claim_and_crash(Crashes(events=("bundle",)))
    assert "Something may have changed" in failed["error"]["fix"] and "gpubox status" in failed["error"]["fix"]
    assert not pending.path.exists()  # a partial apply needs a new consent


def test_a_plan_that_cannot_be_made_pending_again_is_used_up():
    pending, _rec, failed = _claim_and_crash(Crashes(gone=True))
    assert "Something may have changed" in failed["error"]["fix"] and not pending.path.exists()


def test_a_deploy_that_crashed_before_any_phase_is_used_up():
    """Only a down is reopened: a second deploy could duplicate what the first made before its first event."""
    pending, _rec, failed = _claim_and_crash(Crashes(), command="deploy")
    assert "Something may have changed" in failed["error"]["fix"] and not pending.path.exists()
