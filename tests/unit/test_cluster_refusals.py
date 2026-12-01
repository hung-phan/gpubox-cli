"""The cluster target's refusals that need no AWS call: a foreign name, a stale approval, a moved chart, a wait out."""

import subprocess
from types import SimpleNamespace

import boto3
import pytest

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.plan import plan_hash
from gpubox.targets.cluster import spec, steps
from gpubox.targets.cluster.target import ClusterTarget

DEP = "hyperpod-3f9a1c"


def _emit():
    return Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)


def test_not_owned_names_the_kind_and_name():
    e = steps._not_owned("stack", "gpubox-x")
    assert (e.code, "stack named gpubox-x" in str(e)) == ("not-owned", True)


def test_an_approval_for_another_plan_or_a_changed_plan_is_refused(gpubox_home):
    plan = {"deployment": DEP, "command": "create", "region": "us-east-1", "account": "0" * 12, "resources": []}
    plan["plan_hash"] = plan_hash(plan)
    with pytest.raises(GpuboxError, match="another plan"):
        ClusterTarget()._approved(plan, SimpleNamespace(deployment=DEP, plan_hash="1" * 64), _emit())
    tampered = {**plan, "region": "us-west-2"}
    with pytest.raises(GpuboxError, match="don't match its hash") as e:
        ClusterTarget()._approved(tampered, SimpleNamespace(deployment=DEP, plan_hash=plan["plan_hash"]), _emit())
    assert e.value.emitted


def test_a_moved_hyperpod_chart_tag_is_refused(gpubox_home):
    doc = {"region": "us-east-1", "name": "hyperpod", "hyperpod": True}
    c = steps.Create(
        boto3.Session(region_name="us-east-1"),
        DEP,
        doc,
        Ledger(gpubox_home / "l.jsonl"),
        _emit(),
        bucket="b",
        profile=None,
        body="{}",
    )
    src = c.work / "hyperpod-cli"
    src.mkdir(parents=True)
    git = ["git", "-C", str(src), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    with pytest.raises(GpuboxError, match="isn't the pinned commit") as e:
        c._charts()
    assert e.value.code == "hyperpod-step-failed"


def test_delete_waits_out_and_skips_what_the_ledger_never_made(gpubox_home):
    d = steps.Delete(boto3.Session(region_name="us-east-1"), DEP, "hyperpod", Ledger(gpubox_home / "l.jsonl"), _emit())
    with pytest.raises(GpuboxError, match="wasn't gone") as e:
        d._wait(-1, lambda: False, "the stack")
    assert e.value.code == "delete-timeout"
    assert d._cluster() is None and ("hyperpod-cluster", spec.names(DEP)["hyperpod"]) not in d.live


def test_a_stack_without_its_prometheus_workspace_and_an_ssm_wait_out_are_refused(gpubox_home, monkeypatch):
    monkeypatch.delenv(spec.ADDONS_SWITCH, raising=False)
    doc = {"region": "us-east-1", "name": "hyperpod", "hyperpod": [["ml.m5.xlarge", 1]]}
    c = steps.Create(
        boto3.Session(region_name="us-east-1"),
        DEP,
        doc,
        Ledger(gpubox_home / "l.jsonl"),
        _emit(),
        bucket="b",
        profile=None,
        body="{}",
    )
    with pytest.raises(GpuboxError, match="no Prometheus workspace"):
        c._observability()  # a stack from before --hyperpod: its outputs have no AmpWorkspaceArn
    monkeypatch.setattr(steps, "SSM_WAIT_S", 0)  # the 10 min wait, already out: no describe is made
    c.out = {"SsmInstanceId": "mi-0"}
    with pytest.raises(GpuboxError) as e:
        c._ssm()
    assert e.value.code == "hyperpod-ssm-offline"
