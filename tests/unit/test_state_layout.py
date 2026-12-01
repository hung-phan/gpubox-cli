"""The state folder, ~/.gpubox, as main lays it out (interfaces doc 5.4; P6 salvage, section 2's state.py row):
index.json and deployments/<id>/ with its events, ledger, plan.json, deployed.json, lock and pending/, every folder
0700. Plus what P6 keeps: last_deploy (deployed.json, Task 17 review M-6), a replanned expired plan announced once,
and app-dir-moved naming both paths escaped."""

import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpubox import consent, ndjson, state
from gpubox.errors import GpuboxError
from tests.harness.helpers import DEP, sample_doc


def mode(p) -> int:
    return stat.S_IMODE(Path(p).stat().st_mode)


def test_each_record_lives_in_its_deployment_folder(gpubox_home):
    d = gpubox_home / ".gpubox" / "deployments" / DEP
    assert state.events_path(DEP) == d / "events.ndjson"
    assert state.ledger_path(DEP) == d / "ledger.ndjson"
    assert state.plan_path(DEP) == d / "plan.json"
    assert state.receipt_path(DEP) == d / "receipt.json"
    assert state.deployed_path(DEP) == d / "deployed.json"
    assert state.lock_path(DEP) == d / "lock"
    assert state.pending_dir(DEP) == d / "pending"
    for p in (gpubox_home / ".gpubox", gpubox_home / ".gpubox" / "deployments", d, d / "pending"):
        assert mode(p) == 0o700, p
    assert not state.lock_path(DEP).exists()  # a path, not a lock taken


def test_the_root_is_made_private_again(gpubox_home):
    state.ensure_root().chmod(0o755)
    assert state.ensure_root() == gpubox_home / ".gpubox" and mode(state.root()) == 0o700


def test_last_plan_and_last_deploy_read_what_the_apply_wrote(gpubox_home):
    assert state.last_plan(DEP) is None and state.last_deploy(DEP) is None
    assert not (gpubox_home / ".gpubox").exists()  # reading creates nothing
    state.atomic_write_json(state.plan_path(DEP), {"command": "stop"})
    state.atomic_write_json(state.deployed_path(DEP), {"bundle": {"Sha256": "a" * 64}})
    assert state.last_plan(DEP) == {"command": "stop"}
    assert state.last_deploy(DEP) == {"bundle": {"Sha256": "a" * 64}}
    assert mode(state.deployed_path(DEP)) == 0o600


def test_a_replanned_expired_plan_is_announced_then_pending_again(gpubox_home):
    """The same plan written again after its 30 minutes is announced expired once, then pending again with a fresh
    expiry, in deployments/<id>/pending/."""
    doc = sample_doc()
    t0 = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)
    consent.write_pending(doc, now=t0)
    rec = consent.write_pending(doc, now=t0 + timedelta(minutes=31))
    assert (rec["status"], rec["created_at"]) == ("pending", "2026-10-12T10:31:00.000Z")
    failed = [(e["phase"], e["status"], e["error"]["code"]) for e in ndjson.read(state.events_path(DEP))]
    assert failed == [("consent", "failed", "expired")]
    assert consent.PendingPlan(DEP, doc["plan_hash"]).path.parent == state.pending_dir(DEP)


def test_the_app_dir_moved_cause_shows_both_paths_escaped(gpubox_home, tmp_path):
    """Task 3 fix round: the paths come from the index and the plan's --dir, so they go through escape.shown."""
    indexed = tmp_path / ("caf" + chr(0xE9))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(indexed)})
    with pytest.raises(GpuboxError) as e:
        state.indexed_app_dir(DEP, tmp_path / ("x" + chr(0x202E)))
    assert e.value.code == "app-dir-moved"
    assert f"'{tmp_path}/caf\\u{{00E9}}'" in e.value.cause and f"'{tmp_path}/x\\u{{202E}}'" in e.value.cause
    assert chr(0xE9) not in e.value.cause and chr(0x202E) not in e.value.cause


def test_an_index_entry_without_an_app_dir_is_bad_config(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized"})
    with pytest.raises(GpuboxError) as e:
        state.indexed_app_dir(DEP)
    assert e.value.code == "bad-config" and DEP in e.value.cause


def test_status_records_a_changed_state(gpubox_home):
    """persist is the only writer in `gpubox status`: a `state` event when the state changed (for the states events
    carry), and the index entry when it differs from what the index holds; a state the index already has writes
    nothing."""
    from gpubox.targets.sagemaker import status

    state.put_deployment(DEP, {"target": "sagemaker", "state": "deploying", "app_dir": ""})
    status.persist(DEP, {"state": "serving"}, "deploying")
    assert (state.get_deployment(DEP) or {}).get("state") == "serving"
    assert [e["detail"]["state"] for e in ndjson.read(state.events_path(DEP)) if e["phase"] == "state"] == ["serving"]
    status.persist(DEP, {"state": "failed"}, "serving")  # not an events state: the index only
    assert (state.get_deployment(DEP) or {}).get("state") == "failed"
    assert [e["phase"] for e in ndjson.read(state.events_path(DEP))] == ["state"]
    index_file = gpubox_home / ".gpubox" / "index.json"
    index, events = index_file.read_bytes(), state.events_path(DEP).read_bytes()
    status.persist(DEP, {"state": "failed"}, "failed")  # unchanged: nothing written
    assert (index_file.read_bytes(), state.events_path(DEP).read_bytes()) == (index, events)
