import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox.ledger import Ledger, LedgerError

DEP = "gliner2-base-v1-3fa9c2"
REPO = Path(__file__).resolve().parents[2]
HEADER = {
    "deployment": DEP,
    "target": "sagemaker",
    "account": "123456789012",
    "region": "us-east-1",
    "plan_hash": "a" * 64,
}
ARN = f"arn:aws:sagemaker:us-east-1:123456789012:endpoint/gpubox-{DEP}"


def test_first_line_must_be_a_header(tmp_path):
    with pytest.raises(LedgerError, match="header"):
        Ledger(tmp_path / "l").append("intent", resource_kind="model", name="m")


def test_header_needs_its_target_fields(tmp_path):
    with pytest.raises(LedgerError, match="account"):
        Ledger(tmp_path / "l").append("header", deployment=DEP, target="sagemaker", plan_hash="a" * 64)
    with pytest.raises(LedgerError, match="only sagemaker, bedrock, eks and cluster"):
        Ledger(tmp_path / "l").append("header", deployment=DEP, target="nope", plan_hash="a" * 64)


def test_a_bedrock_header_needs_account_and_region(tmp_path):
    """M2a: a Bedrock deployment's ledger holds its inference profile (W1)."""
    no_region = {k: v for k, v in HEADER.items() if k != "region"}
    with pytest.raises(LedgerError, match="region"):
        Ledger(tmp_path / "a").append("header", **{**no_region, "target": "bedrock"})
    led = Ledger(tmp_path / "l")
    led.append("header", **{**HEADER, "target": "bedrock"})
    assert led.records()[0]["target"] == "bedrock"


def test_an_eks_header_needs_the_whole_cluster_pin(tmp_path):
    """M4 ruling 25: the plan's identity check compares all five, so the header records all five."""
    pin = {
        "context": "c",
        "cluster_arn": "k3d-x",
        "cluster_server": "https://127.0.0.1:6443",
        "cluster_ca_sha256": "ab" * 32,
        "namespace": "n",
    }
    for gone in ("cluster_server", "cluster_ca_sha256"):
        with pytest.raises(LedgerError, match=gone):
            Ledger(tmp_path / gone).append(
                "header",
                deployment=DEP,
                target="eks",
                plan_hash="a" * 64,
                **{k: v for k, v in pin.items() if k != gone},
            )
    Ledger(tmp_path / "l").append("header", deployment=DEP, target="eks", plan_hash="a" * 64, **pin)


def test_only_one_header(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    with pytest.raises(LedgerError, match="already has a header"):
        led.append("header", **HEADER)


def test_lifecycle_replay_and_ordering(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    led.append("plan", plan_hash="a" * 64, command="deploy")
    with pytest.raises(LedgerError, match="without an intent"):
        led.append("created", resource_kind="endpoint", name=f"gpubox-{DEP}", arn=ARN)
    led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("created", resource_kind="endpoint", name=f"gpubox-{DEP}", arn=ARN)
    led.append("intent", resource_kind="inference-component", name=f"gpubox-{DEP}")
    led.append(
        "blob",
        bucket="gpubox-123456789012-us-east-1",
        prefix="weights/fastino--gliner2-base-v1/f963/",
        content_hash="b" * 64,
    )
    led.append("setting", key="idle", value="on")
    st = led.replay()
    assert {(r.resource_kind, r.status) for r in st.live()} == {
        ("endpoint", "created"),
        ("inference-component", "intent"),
    }
    assert st.resources["endpoint", f"gpubox-{DEP}"].ref == {"arn": ARN}
    assert st.settings == {"idle": "on"} and len(st.blobs) == 1 and st.plans[0]["command"] == "deploy"
    with pytest.raises(LedgerError, match="is live"):
        led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("deleted", resource_kind="endpoint", name=f"gpubox-{DEP}")
    with pytest.raises(LedgerError, match="without a live record"):
        led.append("deleted", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")  # recreate after a delete is allowed
    assert led.replay().resources["endpoint", f"gpubox-{DEP}"].status == "intent"


def test_torn_tail_is_ignored_and_healed(tmp_path):
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append("header", **HEADER)
    with Path(led.path).open("ab") as fh:
        fh.write(b'{"v":1,"kind":"inte')
    assert [r["kind"] for r in led.records()] == ["header"]
    led.append("intent", resource_kind="model", name=f"gpubox-{DEP}-0a1b2c3d")
    assert [r["kind"] for r in led.records()] == ["header", "intent"]
    assert led.path.read_bytes().count(b"\n") == 2


def test_sigkill_mid_append_then_heal(tmp_path):
    path = tmp_path / "ledger.ndjson"
    p = subprocess.Popen([sys.executable, "-m", "tests.unit.ledger_child", str(path)], cwd=REPO)
    deadline = time.time() + 60
    while (not path.exists() or path.read_bytes().count(b"\n") < 60) and time.time() < deadline:
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL)
    p.wait(10)
    led = Ledger(path)
    recs = led.records()
    assert recs[0]["kind"] == "header" and len(recs) >= 60
    assert all(r.status in {"intent", "created"} for r in led.replay().resources.values())
    led.append("setting", key="idle", value="on")
    assert len(led.records()) == len(recs) + 1 and led.replay().settings == {"idle": "on"}


def test_a_hold_ends_with_its_scalable_target(tmp_path):
    """N5 nits: start's hold (min copies 1) is a setting on the scalable target. Deleting the target (down, or a
    changed-app redeploy, which deletes it and makes a new one at min copies 0) ends the hold, so the folded state
    says `released` however the deleting path was written, and a new target doesn't bring a stale hold back."""
    from gpubox.ledger import HOLD_KEY

    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    target = f"inference-component/gpubox-{DEP}"
    led.append("intent", resource_kind="scalable-target", name=target)
    led.append("created", resource_kind="scalable-target", name=target)
    assert not led.replay().holds()
    for value in ("held", "held-update", "release-failed"):  # held-update: an update in place's (Task 17A)
        led.append("setting", key=HOLD_KEY, value=value)
        assert led.replay().holds(), value
    led.append("deleted", resource_kind="scalable-target", name=target)
    assert led.replay().settings[HOLD_KEY] == "released" and not led.replay().holds()
    led.append("intent", resource_kind="scalable-target", name=target)
    led.append("created", resource_kind="scalable-target", name=target)
    assert not led.replay().holds()  # the new target starts at min copies 0
    led.append("setting", key=HOLD_KEY, value="held")
    model = f"gpubox-{DEP}-0a1b2c3d"
    led.append("intent", resource_kind="model", name=model)
    led.append("created", resource_kind="model", name=model)
    led.append("deleted", resource_kind="model", name=model)  # another kind ends nothing
    assert led.replay().holds()


def test_a_train_header_names_its_target_and_a_finished_run_starts_a_new_generation(gpubox_home):
    """M1c Task 8: record_plan writes the plan's own target in the header (status, logs and down read a training
    run's by it), and a train over a finished generation (a complete `down`: every resource `deleted`) starts a new
    one, as a deploy does: ledger.1.ndjson keeps the first run's, and the new header is the second run's plan."""
    from gpubox import state
    from gpubox.targets.sagemaker.writer import LedgeredWriter
    from tests.harness.helpers import TRAIN_PLAN, sample_doc

    dep = TRAIN_PLAN["deployment"]
    led = Ledger(state.ledger_path(dep))
    LedgeredWriter(None, led).record_plan(TRAIN_PLAN)
    assert (led.replay().header or {})["target"] == "sagemaker-training"
    job = next(r["name"] for r in TRAIN_PLAN["requests"] if r["kind"] == "training-job")
    for kind in ("intent", "created", "deleted"):  # the run, then its down
        led.append(kind, resource_kind="training-job", name=job)
    first = led.records()
    LedgeredWriter(None, led).record_plan({**TRAIN_PLAN, "plan_hash": "2" * 64})
    assert Ledger(state.dep_dir(dep) / "ledger.1.ndjson").records() == first
    header = led.replay().header or {}
    assert [r["kind"] for r in led.records()] == ["header"]
    assert (header["target"], header["plan_hash"], header["command"]) == ("sagemaker-training", "2" * 64, "train")
    deploy = Ledger(state.ledger_path(DEP))
    LedgeredWriter(None, deploy).record_plan(sample_doc())
    assert (deploy.replay().header or {})["target"] == "sagemaker"  # a deploy's stays sagemaker
