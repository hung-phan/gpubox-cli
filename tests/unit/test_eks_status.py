"""EKS status's pure parts (M4 plan Task 6), over RayService and pod dicts shaped as the APIs return them (the shapes
test_eks_rayservice builds), and the CLI's workers line. The k3d tier reads a real RayService: tests/integration/k3d."""

import json

import pytest

from gpubox import consent, state
from gpubox.errors import GpuboxError
from gpubox.invoke import eks as invoke_eks
from gpubox.targets.eks import rayservice
from gpubox.targets.eks.status import busy_of, counts, hyperpod_part, state_of, status
from gpubox.targets.eks.target import EksTarget
from gpubox.views import status_lines
from tests.unit.test_eks_rayservice import live_rayservice, pod, rs_ok

NAMES = ["app"]
CRASH = pod(
    "p",
    containers=[
        {
            "name": "ray-head",
            "state": {"waiting": {"reason": "CrashLoopBackOff"}},
            "lastState": {"terminated": {"exitCode": 1, "reason": "Error"}},
        }
    ],
)


@pytest.mark.parametrize(
    ("rs", "pods", "busy", "want"),
    [
        (None, [], None, "not-deployed"),
        (rs_ok(), [], "deploying", "deploying"),
        (rs_ok(), [], "updating", "updating"),
        (live_rayservice(active={"app": {"status": "DEPLOY_FAILED", "message": "boom"}}), [], None, "failed"),
        (live_rayservice(active={"app": {"status": "UNHEALTHY"}}), [], None, "failed"),
        (rs_ok(), [CRASH], None, "failed"),
        (live_rayservice(active={"app": {"status": "DEPLOYING"}}), [], None, "creating"),
        (live_rayservice(active={"app": {"status": "RUNNING"}}, ready="False"), [], None, "creating"),
        (live_rayservice(active={"app": {"status": "RUNNING"}}, observed=0), [], None, "creating"),
        (rs_ok(), [], None, "serving"),
    ],
)
def test_state_of(rs, pods, busy, want):
    assert state_of(rs, pods, NAMES, busy=busy, counts=(1, 1)) == want


@pytest.mark.parametrize(
    ("desired", "ready", "state"),
    [(0, 0, "scaled-to-zero"), (0, 1, "scaled-to-zero"), (1, 0, "waking"), (1, 1, "serving"), (40, 39, "serving")],
)
def test_workers_decide_the_state_once_serve_runs(desired, ready, state):
    """Ruling 29: the RayService stays Ready at zero (the head's proxy is a Serve endpoint, B1(f)), so rs_ok() is
    Ready in every row; a terminating worker still counts ready for a while, and desired 0 decides."""
    assert state_of(rs_ok(), [], NAMES, busy=None, counts=(desired, ready)) == state


def test_a_missing_count_is_zero_and_a_cluster_with_no_state_wakes():
    assert counts({"state": "ready"}) == (0, 0)  # every count is omitempty (B1(e))
    assert counts({"state": "ready", "desiredWorkerReplicas": 1}) == (1, 0)
    assert counts({}) is None and counts(None) is None  # not reconciled yet: never read as zero
    assert state_of(rs_ok(), [], NAMES, busy=None, counts=counts({})) == "waking"


def test_zero_copies_refuses_before_any_forward():
    e = invoke_eks.at_zero((0, 0), "start")
    assert e is not None and (e.cls, e.code) == ("invoke", "zero-copies") and "gpubox idle off" in e.fix
    assert "start" not in e.fix  # gpubox start lands in Task 3
    assert invoke_eks.at_zero((0, 0), "traffic") is None
    assert [getattr(invoke_eks.at_zero(w, "start"), "code", None) for w in ((1, 0), None)] == ["waking", "waking"]
    assert invoke_eks.at_zero((1, 1), "start") is None
    assert invoke_eks.at_zero((40, 39), "start") is None  # one worker restarting: the 39 serve (spike 2026-11-10)


HEALTH = "A replica's health check failed. This deployment will be UNHEALTHY until the replica recovers."


@pytest.mark.parametrize(
    ("message", "workers", "want"),
    [
        (HEALTH, (40, 39), "serving"),
        (HEALTH, (1, 0), "failed"),
        ("The replica's constructor raised", (40, 39), "failed"),
    ],
)
def test_one_replica_restarting_serves_and_a_real_failure_still_fails(message, workers, want):
    """Spike 2026-11-10: Serve marked the app UNHEALTHY while 1 of 40 replicas restarted, and status said failed with
    a redeploy fix while 39 served. With a worker up a failed health check is serving; with none, or another cause,
    failed."""
    rs = live_rayservice(active={"app": {"status": "UNHEALTHY", "message": message}})
    assert state_of(rs, [], NAMES, busy=None, counts=workers) == want


def test_the_status_line_names_the_workers_and_the_namespace():
    doc = {"deployment": "app-a1b2c3", "state": "serving", "namespace": "team-a", "workers": {"ready": 1, "desired": 1}}
    assert status_lines(doc) == ["app-a1b2c3: serving, workers 1 of 1 ready in team-a"]


def test_a_closed_port_is_unreachable_and_a_silent_one_is_a_timeout():
    """invoke.eks.post on real loopback sockets: nothing listening refuses the connect; a listener that never
    answers runs into the read timeout."""
    import socket

    from gpubox.errors import GpuboxError
    from gpubox.invoke.eks import post

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(GpuboxError) as e:
        post(port, "/predict", b"{}", {})
    assert e.value.code == "unreachable"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(GpuboxError) as e:
            post(s.getsockname()[1], "/predict", b"{}", {}, read_s=0.3)
    assert e.value.code == "timeout"


def test_status_before_any_deploy_reads_no_cluster(gpubox_home):
    """No ledger header yet: the index's state, and no kubectl call."""
    assert status("d-new") == {"v": 1, "deployment": "d-new", "target": "eks", "state": "initialized"}


def test_status_serving_is_not_built_on_eks(gpubox_home):
    with pytest.raises(GpuboxError) as e:
        EksTarget().status("d-new", serving=True)
    assert (e.value.code, e.value.fix) == ("not-implemented", "it lands in M4b")


def test_busy_names_the_apply_that_holds_the_lock(gpubox_home):
    """While an apply holds the deployment's lock (a real flock), busy is `deploying` for a deploy's plan and
    `updating` for any other command's; with no lock, None."""
    dep = "d-busy"
    path = state.events_path(dep)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert busy_of(dep) is None
    lock = consent.ApplyLock(dep).acquire()
    try:
        for command, want in (("deploy", "deploying"), ("down", "updating")):
            e = {
                "v": 1,
                "ts": "2026-10-23T00:00:00.000Z",
                "deployment": dep,
                "phase": "plan",
                "status": "started",
                "detail": {"command": command},
            }
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(e) + "\n")
            assert busy_of(dep) == want
    finally:
        lock.release()
    assert busy_of(dep) is None


HP_ARN = "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"


def test_the_hyperpod_entry_validates_and_prints_after_the_workers():
    from gpubox.events import validate_doc

    hp = {"cluster": "team-hp", "group": "gpu-a, gpu-b", "type": "ml.g5.xlarge", "nodes": {"Running": 1}}
    doc = {
        "v": 1,
        "deployment": "app-a1b2c3",
        "target": "eks",
        "state": "serving",
        "namespace": "team-a",
        "workers": {"ready": 1, "desired": 1},
        "hyperpod": hp,
    }
    validate_doc("status", doc)
    assert status_lines(doc) == [
        "app-a1b2c3: serving, workers 1 of 1 ready in team-a",
        "hyperpod team-hp: group gpu-a, gpu-b (ml.g5.xlarge), nodes Running 1",
    ]
    unread = {**doc, "hyperpod": {"unread": "no AWS credentials"}}
    validate_doc("status", unread)
    assert status_lines(unread)[1] == "hyperpod: not read (no AWS credentials)"
    none = {**doc, "hyperpod": {**hp, "nodes": {}}}
    assert status_lines(none)[1].endswith("nodes none")


def test_hyperpod_part_reads_only_with_the_headers_arn():
    rs = {
        "spec": {
            "rayClusterConfig": {
                "workerGroupSpecs": [
                    {"template": {"spec": {"nodeSelector": {"node.kubernetes.io/instance-type": "ml.g5.xlarge"}}}}
                ]
            }
        }
    }
    assert hyperpod_part({"context": "c"}, rs) is None  # plain EKS: no AWS call
    part = hyperpod_part({"hyperpod_arn": HP_ARN}, rs)  # the unit tier has no credentials: the real botocore path
    assert list(part or {}) == ["unread"]


def test_no_hyperpod_read_without_a_live_worker_type():
    """Task 5 review: a gone RayService, or a worker that names no instance type, makes no AWS read and no line."""
    no_type = {"spec": {"rayClusterConfig": {"workerGroupSpecs": [{"template": {"spec": {"nodeSelector": {}}}}]}}}
    assert hyperpod_part({"hyperpod_arn": HP_ARN}, None) is None
    assert hyperpod_part({"hyperpod_arn": HP_ARN}, no_type) is None


def test_a_copy_over_nodes_counts_as_ready_from_its_one_proxy_node():
    # 4 copies over 2 nodes each: 4 replica nodes and the ingress's have a proxy, so 5 of 8 pass KubeRay's probe
    st = {"state": "ready", "desiredWorkerReplicas": 8, "readyWorkerReplicas": 5}
    assert counts(st, 2) == (8, 8) and counts(st) == (8, 5)
    assert counts({**st, "readyWorkerReplicas": 3}, 2) == (8, 6)  # a copy's proxy node down: the other 3 serve
    assert rayservice.all_ready(counts(st, 2)) and invoke_eks.at_zero(counts(st, 2), "start") is None
    assert state_of(rs_ok(), [], NAMES, busy=None, counts=counts({**st, "readyWorkerReplicas": 3}, 2)) == "serving"
