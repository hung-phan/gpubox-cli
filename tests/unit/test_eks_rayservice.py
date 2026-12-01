"""The EKS deploy's pure parts (M4 plan Task 5), over pods, events and RayService statuses shaped as the Kubernetes and
KubeRay APIs return them (D-kuberay section 1, the k3d spike's S5 answer): the interpreters, the ledger's record and
its resumed intent/created sequence on a real ledger in a temp HOME, kubectl's forwarding line, the consent step's
refusals before any cluster call, and the deploy's last line."""

import pytest

from gpubox import state
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger, LedgerError, LedgerState, Resource
from gpubox.phases import Phases
from gpubox.plan import plan_hash
from gpubox.targets.eks import portforward, rayservice, render, workload
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.target import EksTarget
from gpubox.targets.eks.view import EksView

DEP = "app-a1b2c3"
FIELDS = {
    "context": "ctx",
    "cluster_arn": "k3d-x",
    "cluster_server": "https://127.0.0.1:6443",
    "cluster_ca_sha256": "ab" * 32,
    "namespace": "ns",
}
LABELS = {"app.kubernetes.io/managed-by": "gpubox", "gpubox/app": "a", "gpubox/deployment": DEP}
# kubectl's S5 message for a made-up file (three ANSI-coloured lines, the hint last)
HF_MESSAGE = (
    "\x1b[31mError: File not found in repository.\x1b[0m\n\x1b[33mURL: https://huggingface.co/x/resolve/"
    "0123/no-such-file.json\x1b[0m\n\x1b[2mHint: set HF_DEBUG=1 as environment variable for full traceback."
    "\x1b[0m\n"
)


def cm(name: str, bundle: str = "b1") -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "labels": LABELS, "annotations": {"gpubox/bundle": bundle}},
        "data": {},
    }


def rs_manifest(spec: str = "s1") -> dict:
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayService",
        "metadata": {"name": f"gpubox-{DEP}", "labels": LABELS, "annotations": {"gpubox/spec-sha256": spec}},
    }


PLAN = {
    "deployment": DEP,
    "command": "deploy",
    "plan_hash": "1" * 64,
    **FIELDS,
    "requests": [
        {
            "kind": "configmap",
            "name": f"gpubox-{DEP}-code",
            "action": "create",
            "api": "kubectl:apply",
            "request": cm(f"gpubox-{DEP}-code"),
        },
        {
            "kind": "rayservice",
            "name": f"gpubox-{DEP}",
            "action": "create",
            "api": "kubectl:apply",
            "request": rs_manifest(),
            "live": None,
        },
    ],
}


def pod(
    name: str,
    *,
    init: dict | None = None,
    containers: list[dict] | None = None,
    annotations: dict | None = None,
    phase: str = "Running",
    conditions: list[dict] | None = None,
    deleting: bool = False,
) -> dict:
    meta = {"name": name, "labels": LABELS, "annotations": annotations or {"gpubox/bundle": "b1"}}
    if deleting:
        meta["deletionTimestamp"] = "2026-10-22T00:00:00Z"
    status = {
        "phase": phase,
        "conditions": conditions or [{"type": "PodScheduled", "status": "True"}],
        "containerStatuses": containers or [{"name": "ray-worker", "state": {"running": {}}}],
    }
    if init is not None:
        status["initContainerStatuses"] = [init]
    return {"metadata": meta, "status": status}


def ev(reason: str, message: str) -> dict:
    return {"reason": reason, "message": message, "lastTimestamp": "2026-10-22T00:00:00Z"}


def live_rayservice(
    *, generation: int = 1, observed: int = 1, ready: str = "True", spec: str = "s1", active=None, pending=None
) -> dict:
    status: dict = {"observedGeneration": observed, "conditions": [{"type": "Ready", "status": ready}]}
    for key, apps in (("activeServiceStatus", active), ("pendingServiceStatus", pending)):
        if apps is not None:
            status[key] = {"rayClusterName": f"gpubox-{DEP}-x", "applicationStatuses": apps}
    return {
        "metadata": {
            "name": f"gpubox-{DEP}",
            "uid": "u-rs",
            "generation": generation,
            "annotations": {"gpubox/spec-sha256": spec},
        },
        "status": status,
    }


def rs_ok() -> dict:
    return live_rayservice(active={"app": {"status": "RUNNING"}})


def code_ok() -> dict:
    return cm(f"gpubox-{DEP}-code")


def failure(pods: list[dict], **kw) -> GpuboxError:
    e = rayservice.pod_failure(pods, **kw)
    assert e is not None
    return e


def why(*args) -> str:
    found = rayservice.proven(*args)
    assert found is not None
    return found


# ---- pod_failure -----------------------------------------------------------------------------------------------


def test_a_failed_weights_fetch_fails_at_once_from_last_state():
    pods = [
        pod(
            "worker",
            init={
                "name": "gpubox-weights",
                "state": {"waiting": {"reason": "CrashLoopBackOff"}},
                "lastState": {
                    "terminated": {"exitCode": 1, "message": "huggingface_hub.errors.EntryNotFoundError: 404"}
                },
            },
        )
    ]
    e = failure(pods)
    assert (e.cls, e.code) == ("ship", "weights-fetch-failed") and "404" in e.cause


def test_the_real_fetch_message_loses_its_colour_and_url_and_keeps_the_error():
    """S5's real message: no ANSI codes, its URL scrubbed (it names the repo's resolve path), its lines one line."""
    init = {
        "name": "gpubox-weights",
        "state": {"terminated": {"exitCode": 1, "reason": "Error", "message": HF_MESSAGE}},
    }
    e = failure([pod("worker", init=init)])
    assert e.code == "weights-fetch-failed" and "\x1b" not in e.cause and "\\u" not in e.cause
    assert e.cause.startswith("the weights fetch exited 1: Error: File not found in repository. URL: <url>")
    assert "Hint" not in e.cause
    trace = {
        "exitCode": 1,
        "message": 'Traceback (most recent call last):\n  File "x.py", line 1, in <module>\n'
        "    raise mapped_exc(message) from exc\nhttpx.ConnectError: [Errno -3] Temporary failure in name "
        "resolution\n",
    }
    e = failure(
        [
            pod(
                "worker",
                init={
                    "name": "gpubox-weights",
                    "state": {"waiting": {"reason": "CrashLoopBackOff"}},
                    "lastState": {"terminated": trace},
                },
            )
        ]
    )
    assert e.cause == (
        "the weights fetch exited 1: raise mapped_exc(message) from exc httpx.ConnectError: [Errno -3] "
        "Temporary failure in name resolution"
    )
    assert "huggingface.co" in e.fix and "gpubox down" in e.fix


def test_a_completed_fetch_and_running_containers_are_no_failure():
    done = {"name": "gpubox-weights", "state": {"terminated": {"exitCode": 0, "reason": "Completed"}}}
    assert rayservice.pod_failure([pod("worker", init=done), pod("head")]) is None


def test_a_bad_image_name_fails_at_once_and_a_failing_pull_after_five_minutes():
    bad = [
        pod(
            "w",
            containers=[
                {
                    "name": "ray-worker",
                    "state": {"waiting": {"reason": "InvalidImageName", "message": "couldn't parse"}},
                }
            ],
        )
    ]
    assert failure(bad).code == "image-pull"
    backoff = [pod("w", containers=[{"name": "ray-worker", "state": {"waiting": {"reason": "ImagePullBackOff"}}}])]
    assert rayservice.pulling(backoff) and not rayservice.pulling([pod("w")])
    assert rayservice.pod_failure(backoff, pull_s=299) is None
    e = failure(backoff, pull_s=rayservice.PULL_S)
    assert (e.cls, e.code) == ("container", "image-pull") and "ImagePullBackOff" in e.cause


def test_a_crash_loop_names_the_last_exit():
    looping = {
        "name": "ray-worker",
        "state": {"waiting": {"reason": "CrashLoopBackOff"}},
        "lastState": {"terminated": {"reason": "OOMKilled", "exitCode": 137}},
    }
    e = failure([pod("w", containers=[looping])])
    assert (e.cls, e.code) == ("container", "crash-loop") and "OOMKilled with exit code 137" in e.cause


# ---- scheduling ------------------------------------------------------------------------------------------------


def test_scheduled_counts_the_pods_that_are_placed():
    unplaced = [{"type": "PodScheduled", "status": "False", "reason": "Unschedulable"}]
    assert rayservice.scheduled([pod("h"), pod("w")], 2)
    assert not rayservice.scheduled([pod("h"), pod("w", conditions=unplaced)], 2)
    assert not rayservice.scheduled([pod("h"), pod("w", deleting=True)], 2)
    assert not rayservice.scheduled([pod("h")], 2)


def head(**kw) -> dict:
    p = pod("gpubox-x-head-abc", **kw)
    p["metadata"]["labels"] = {**LABELS, "ray.io/node-type": "head"}
    return p


def test_a_head_with_no_worker_pod_by_the_deadline_names_the_autoscaler():
    """M4b ruling 27: KubeRay makes the worker only when the head's autoscaler asks; a NetworkPolicy that blocks the
    head's egress to the API server leaves no worker pod and no event (k3d: test_a_head_with_no_egress_names_the_autoscaler)."""
    up = [{"name": "ray-head", "state": {"running": {}}}, {"name": "autoscaler", "state": {"running": {}}}]
    e = rayservice.unschedulable([], [head(containers=up)])
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "never asked for one" in e.cause
    assert "egress" in e.fix and "kubectl logs gpubox-x-head-abc -c autoscaler" in e.fix
    exits = [
        {"name": "ray-head", "state": {"running": {}}},
        {
            "name": "autoscaler",
            "restartCount": 3,
            "state": {"waiting": {"reason": "CrashLoopBackOff"}},
            "lastState": {"terminated": {"exitCode": 1, "reason": "Error"}},
        },
    ]
    e = rayservice.unschedulable([], [head(containers=exits)])  # k3d: no egress, so it can't reach the API server
    assert e.code == "unschedulable" and "never asked for one (it keeps exiting)" in e.cause and "egress" in e.fix
    both = [
        {"name": "autoscaler", "restartCount": 3, "state": {"waiting": {"reason": "CrashLoopBackOff"}}},
        {
            "name": "ray-head",
            "restartCount": 4,
            "state": {"waiting": {"reason": "CrashLoopBackOff"}},
            "lastState": {"terminated": {"exitCode": 1, "reason": "Error"}},
        },
    ]
    e = rayservice.unschedulable([], [head(containers=both)])  # the autoscaler exits because GCS in ray-head does
    assert (e.cls, e.code) == ("container", "crash-loop") and "container ray-head" in e.cause, e
    pulling = [{"name": "ray-head", "state": {"waiting": {"reason": "ErrImagePull", "message": "denied"}}}]
    assert rayservice.unschedulable([], [head(containers=pulling)]).code == "image-pull"  # the head's own failure first
    unplaced = [{"type": "PodScheduled", "status": "False"}]
    assert "Kubernetes gave no reason" in rayservice.unschedulable([], [head(conditions=unplaced)]).cause
    assert "Kubernetes gave no reason" in rayservice.unschedulable([], [head(), pod("w")]).cause  # a worker exists


def test_a_scheduled_head_that_keeps_restarting_is_named_not_an_old_failed_scheduling():
    """test-cluster try 3: the head waited for a node (FailedScheduling), got one, then its ray-head kept exiting; the
    deadline said "weren't scheduled" from the stale event."""
    old = [{"reason": "FailedScheduling", "message": "0/1 nodes are available: 1 Insufficient cpu."}]
    restarting = [
        {
            "name": "ray-head",
            "restartCount": 5,
            "state": {"running": {}},
            "lastState": {"terminated": {"reason": "OOMKilled", "exitCode": 137}},
        },
        {"name": "autoscaler", "state": {"running": {}}},
    ]
    e = rayservice.unschedulable(old, [head(containers=restarting)])
    assert (e.cls, e.code) == ("container", "crash-loop") and "5 restarts" in e.cause and "OOMKilled" in e.cause, e
    unplaced = [{"type": "PodScheduled", "status": "False"}]
    # still waiting: it says
    assert "Insufficient cpu" in rayservice.unschedulable(old, [head(conditions=unplaced)]).cause


def test_unschedulable_names_the_arch_selector():
    events = [ev("FailedScheduling", "0/3 nodes are available: 3 node(s) didn't match Pod's node affinity/selector")]
    e = rayservice.unschedulable(events)
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "amd64" in e.fix


@pytest.mark.parametrize(
    ("events", "hint"),
    [
        ([ev("Scheduled", "ok"), ev("FailedScheduling", "0/1 nodes are available: 1 Insufficient memory.")], "8Gi"),
        ([ev("FailedScheduling", "0/2 nodes are available: 2 node(s) had untolerated taint {gpu: true}")], "taints"),
        (
            [
                ev(
                    "FailedToCreateWorkerPod",
                    'Failed to create worker Pod ns/x, pods "x" is forbidden: exceeded quota: q',
                )
            ],
            "ResourceQuota",
        ),
        ([], "ask your cluster admin why no node takes the pods"),
    ],
)
def test_unschedulable_reads_the_newest_reason_or_the_refused_create(events, hint):
    e = rayservice.unschedulable(events)
    assert hint in e.fix
    assert ("gave no reason" in e.cause) == (not events)


def test_ec2_refusing_the_node_beats_the_schedulers_own_message():
    """The probe of 2026-11-26: EC2 had no p4d in the zone, so Karpenter was refused again and again, and the
    scheduler's newer message named the one CPU node's taint. The taint was a symptom, and the fix for it is wrong."""
    events = [
        ev("FailedScheduling", "0/1 nodes are available: 1 node(s) had untolerated taint {gpubox/pool: cpu}"),
        ev(
            rayservice.NO_CAPACITY,
            "NodeClaim gpubox-gpu-8cpf5 nominated for this pod failed to launch: creating nodeclaim, creating "
            "instance, insufficient capacity, with fleet error(s), InsufficientInstanceCapacity: ...",
        ),
    ]
    e = rayservice.unschedulable(events)
    assert (e.cls, e.code) == ("capacity", "unschedulable")
    assert "EC2 has no instance of that type" in e.fix and "--capacity-reservation" in e.fix
    assert "insufficient capacity" in e.cause and "taint" not in e.fix


# ---- foreign objects -------------------------------------------------------------------------------------------


def test_a_gpubox_named_object_not_in_the_ledger_is_foreign():
    live = {("configmap", "gpubox-a-code"): {"metadata": {"uid": "u-1", "labels": {}}}}
    assert rayservice.foreign([cm("gpubox-a-code")], live, LedgerState(), "a") == "gpubox-a-code"


def test_only_the_ledgers_own_uid_or_a_killed_applys_labelled_intent_is_ours():
    name = "gpubox-a-code"
    labelled = {("configmap", name): {"metadata": {"uid": "u-1", "labels": LABELS}}}
    st = LedgerState(resources={("configmap", name): Resource("configmap", name, "created", {"uid": "u-1"})})
    assert rayservice.foreign([cm(name)], labelled, st, DEP) is None
    st.resources["configmap", name].ref = {"uid": "u-0"}  # made again by someone else under the same name
    assert rayservice.foreign([cm(name)], labelled, st, DEP) == name
    st.resources["configmap", name] = Resource("configmap", name, "intent")
    assert rayservice.foreign([cm(name)], labelled, st, DEP) is None  # adopted
    assert (
        rayservice.foreign([cm(name)], {("configmap", name): {"metadata": {"uid": "u-1", "labels": {}}}}, st, DEP)
        == name
    )
    assert rayservice.foreign([cm(name)], {("configmap", name): None}, LedgerState(), DEP) is None


# ---- Serve and the RayService ----------------------------------------------------------------------------------


def test_every_named_application_must_run():
    rs = {
        "status": {
            "pendingServiceStatus": {
                "applicationStatuses": {
                    "app": {"status": "RUNNING"},
                    "second": {"status": "DEPLOY_FAILED", "message": "ImportError: x"},
                }
            }
        }
    }
    with pytest.raises(GpuboxError) as e:
        rayservice.serve_state(rs, ["app", "second"])
    assert e.value.code == "serve-deploy-failed" and "ImportError" in e.value.cause


def test_serve_state_reads_pending_over_active_and_waits_for_every_name():
    assert rayservice.serve_state(rs_ok(), ["app"]) == "running"
    assert rayservice.serve_state(rs_ok(), ["app", "second"]) == "deploying"  # not there yet
    newer = live_rayservice(active={"app": {"status": "RUNNING"}}, pending={"app": {"status": "DEPLOYING"}})
    assert rayservice.serve_state(newer, ["app"]) == "deploying"
    with pytest.raises(GpuboxError, match="UNHEALTHY"):
        rayservice.serve_state(
            live_rayservice(active={"app": {"status": "UNHEALTHY", "message": "replica died"}}), ["app"]
        )
    failed = {
        "status": "DEPLOY_FAILED",
        "message": "Failed to update the deployments ['App'].",
        "serveDeploymentStatuses": {
            "App": {
                "status": "DEPLOY_FAILED",
                "message": "The replica's constructor raised:\nTraceback ...\nKeyError: 'x'",
            },
            "Other": {"status": "HEALTHY", "message": "fine"},
        },
    }
    with pytest.raises(GpuboxError) as e:
        rayservice.serve_state(live_rayservice(active={"app": failed}), ["app"])
    assert e.value.cause.endswith("['App']. App: The replica's constructor raised: Traceback ... KeyError: 'x'")


def test_ready_needs_the_condition_on_the_reconciled_generation():
    assert rayservice.ready(rs_ok())
    assert not rayservice.ready(live_rayservice(generation=2, observed=1))
    assert not rayservice.ready(live_rayservice(ready="False"))
    assert not RayServiceView(None).reconciled and rayservice.identity(None) is None
    assert rayservice.identity(rs_ok()) == {"uid": "u-rs", "generation": 1, "spec_sha256": "s1"}


def test_the_proof_names_what_differs():
    """M4b ruling 30: the spec hash on the reconciled generation and the ConfigMap's bundle; no pod is read (the
    smoke's bundle header proves the replicas)."""
    assert rayservice.proven(rs_ok(), code_ok(), PLAN) is None
    assert "spec-sha256" in why(live_rayservice(spec="s2"), code_ok(), PLAN)
    assert "reconciled" in why(live_rayservice(generation=2), code_ok(), PLAN)
    assert "ConfigMap" in why(rs_ok(), cm("x", bundle="b2"), PLAN)
    assert "ConfigMap" in why(rs_ok(), None, PLAN)


def test_running_needs_every_container_of_both_pods():
    waiting = [{"name": "ray-worker", "state": {"waiting": {"reason": "PodInitializing"}}}]
    assert rayservice.running([pod("h"), pod("w")], 2)
    assert not rayservice.running([pod("h"), pod("w", containers=waiting)], 2)
    assert not rayservice.running([pod("h"), {"metadata": {}, "status": {}}], 2)


def test_a_failure_once_the_rayservice_exists_says_what_still_runs():
    note = rayservice.still_runs(DEP)
    e = note(note(GpuboxError("health", "timeout", "Serve didn't start", "fix")))
    assert e.cause.count("still run") == 1 and f"gpubox down -d {DEP}" in e.cause


def test_apply_check_refuses_before_any_write_and_notes_only_its_own_live_rayservice():
    """Review M5 and M6, before any kubectl call (the Kube is never run): a foreign RayService's refusal says nothing
    still runs of this deployment's; an unchanged plan whose ConfigMap vanished since is plan-changed, not a ledger
    write and an apply-unseen."""
    kube, code, rs = Kube("ctx", "ns"), f"gpubox-{DEP}-code", f"gpubox-{DEP}"
    phases = Phases(None)
    with pytest.raises(GpuboxError) as e:
        rayservice.check(
            kube,
            PLAN,
            PLAN["requests"],
            {("configmap", code): None, ("rayservice", rs): {"metadata": {"uid": "u-x"}}},
            LedgerState(),
            phases,
        )
    assert e.value.code == "foreign-object" and phases.on_failure is None
    reqs = [{**r, "action": "none"} for r in PLAN["requests"]]
    reqs[1]["live"] = rayservice.identity(rs_ok())
    st = LedgerState(resources={("rayservice", rs): Resource("rayservice", rs, "created", {"uid": "u-rs"})})
    with pytest.raises(GpuboxError) as e:
        rayservice.check(
            kube, {**PLAN, "requests": reqs}, reqs, {("configmap", code): None, ("rayservice", rs): rs_ok()}, st, phases
        )
    assert (e.value.code, e.value.cause) == ("plan-changed", f"{code} is gone since the plan, which reuses it")
    assert phases.on_failure is not None


# ---- the ledger ------------------------------------------------------------------------------------------------


def test_record_writes_the_eks_header_then_plan_records_and_rotates_a_finished_generation(gpubox_home):
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, PLAN)
    (h,) = led.records()
    assert (
        h["kind"] == "header"
        and {k: h[k] for k in FIELDS} == FIELDS
        and (h["target"], h["command"]) == ("eks", "deploy")
    )
    led.append("intent", resource_kind="configmap", name="gpubox-a-code")
    workload.record(led, {**PLAN, "plan_hash": "2" * 64})  # over a live generation
    assert [r["kind"] for r in led.records()] == ["header", "intent", "plan"]
    led.append("deleted", resource_kind="configmap", name="gpubox-a-code")  # a complete down
    workload.record(led, {**PLAN, "plan_hash": "3" * 64})
    assert [r["kind"] for r in led.records()] == ["header"] and led.records()[0]["plan_hash"] == "3" * 64
    assert [r["kind"] for r in Ledger(state.ledger_path(DEP).with_name("ledger.1.ndjson")).records()] == [
        "header",
        "intent",
        "plan",
        "deleted",
    ]


def test_a_resumed_intent_created_sequence_raises_no_ledger_error(gpubox_home):
    """A deploy killed after the ConfigMap's `created` and the RayService's `intent`, then resumed twice: each resume
    writes only what before() says, so no record breaks the ledger's rules."""
    led, code, rs = Ledger(state.ledger_path(DEP)), f"gpubox-{DEP}-code", f"gpubox-{DEP}"
    workload.record(led, PLAN)
    led.append("intent", resource_kind="configmap", name=code)
    led.append("created", resource_kind="configmap", name=code, uid="u-cm")
    led.append("intent", resource_kind="rayservice", name=rs)  # SIGKILL here
    live = {code: {"metadata": {"uid": "u-cm"}}, rs: {"metadata": {"uid": "u-rs"}}}
    for _resume in range(2):
        st = led.replay()
        for kind, name in (("configmap", code), ("rayservice", rs)):
            steps = rayservice.before(st.resources.get((kind, name)), live[name])
            for step in steps:
                led.append(step, resource_kind=kind, name=name)
            if steps:
                led.append("created", resource_kind=kind, name=name, uid=live[name]["metadata"]["uid"], adopted=True)
    assert {k: (r.status, r.ref) for k, r in led.replay().resources.items()} == {
        ("configmap", code): ("created", {"uid": "u-cm"}),
        ("rayservice", rs): ("created", {"uid": "u-rs"}),
    }
    assert rayservice.before(led.replay().resources["configmap", code], None) == ["deleted", "intent"]  # gone outside
    with pytest.raises(LedgerError):  # what before() spares the resume
        led.append("intent", resource_kind="configmap", name=code)


# ---- the port-forward ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "port"),
    [
        ("Forwarding from 127.0.0.1:41235 -> 8000\n", 41235),
        ("Forwarding from [::1]:41235 -> 8000", None),
        ("Handling connection for 41235", None),
        ("Forwarding from 0.0.0.0:41235 -> 8000", None),
    ],
)
def test_parse_port_reads_only_the_ipv4_loopback_line(line, port):
    assert portforward.parse_port(line) == port


def test_only_the_serve_port_is_forwarded():
    with (
        pytest.raises(ValueError, match="8000"),
        portforward.forward(Kube("ctx", "ns"), "gpubox-a-serve-svc", port=8265),
    ):
        pass


# ---- consent and the result ------------------------------------------------------------------------------------


def _approved(plan: dict, approval: Approval) -> GpuboxError:
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        EksTarget().apply(plan, approval, em)
    assert e.value.emitted
    (failed,) = [x for x in read_events(state.events_path(DEP)) if x["status"] == "failed"]
    assert (failed["phase"], failed["error"]["code"]) == ("consent", e.value.code)
    return e.value


def test_consent_refuses_another_plans_approval_and_an_edited_plan_before_any_cluster_call(gpubox_home):
    plan = {**PLAN, "plan_hash": plan_hash(PLAN)}
    assert _approved(plan, Approval(DEP, "9" * 64, "fixture", "now")).cause == "the approval is for another plan"
    state.events_path(DEP).unlink()
    edited = {**plan, "namespace": "other"}
    assert "match its hash" in _approved(edited, Approval(DEP, plan["plan_hash"], "fixture", "now")).cause


def test_apply_refuses_what_m4a_doesnt_apply_yet():
    with pytest.raises(GpuboxError) as e:
        EksTarget().apply({**PLAN, "command": "train"}, None, None)
    assert e.value.code == "not-implemented"


@pytest.mark.parametrize("idle", ["on", "off"])
def test_the_deploy_says_where_it_serves_and_what_keeps_billing(capsys, idle):
    _done(
        Globals(),
        EksView(),
        {"command": "deploy", "deployment": DEP, "target": "eks", "namespace": "ns", "context": "ctx", "idle": idle},
    )
    words = {
        "on": "workers scale to zero after 20 idle minutes",
        "off": "one worker and the head stay up until gpubox idle on, stop or down",
    }[idle]
    out = capsys.readouterr().out.strip()
    assert out.startswith(f"{DEP} serves in ns on ctx ({words}") and out.endswith(
        f"; other pods in the cluster can call it). Try: gpubox invoke -d {DEP} --data '<json>'; gpubox down removes "
        "it."
    )
    _done(Globals(), EksView(), {"command": "idle", "deployment": DEP, "target": "eks", "idle": idle})
    assert capsys.readouterr().out.strip().startswith(f"{DEP}: idle {idle} done; {words}")


@pytest.mark.parametrize(
    ("why", "says"),
    [
        ("0/3 nodes are available: 1 Insufficient nvidia.com/gpu, 2 Insufficient cpu.", "no node has a free GPU"),
        ("0/1 nodes are available: 1 node(s) didn't match Pod's node affinity/selector.", "[eks] node_selector"),
        ("0/2 nodes are available: 2 node(s) had untolerated taint {gpu-mixed-workload: }.", "[eks] tolerations"),
    ],
)
def test_a_gpu_workers_scheduling_failure_names_the_gpu_pool_and_the_eks_keys(why, says):
    """M4b ruling 34: the fix names the GPU node pool and [eks] node_selector and tolerations; the deadline in the
    cause is the deploy's own (schedule_s)."""
    e = rayservice.unschedulable([{"reason": "FailedScheduling", "message": why}], [head(), pod("w")], schedule_s=120)
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "scheduled in 2 min" in e.cause
    assert says in e.fix and "GPU node pool" in e.fix and "[eks] tolerations" in e.fix, e.fix


@pytest.mark.parametrize("reason", ["ContainerCreating", "PodInitializing"])
def test_a_head_still_starting_at_the_deadline_says_so_and_never_blames_the_autoscaler(reason):
    """Fix round 1: the head of a GPU deploy pulls the Ray CUDA image (k3d's first test_k3d_gpu run: the head still
    in ContainerCreating at 2 min, Kubernetes' Pulling event on it), and only a running head's autoscaler asks for
    the worker."""
    waiting = [{"name": n, "state": {"waiting": {"reason": reason}}} for n in ("ray-head", "autoscaler")]
    pulling = [ev("Scheduled", "Successfully assigned gpubox-test/gpubox-x-head-abc"), ev("Pulling", "Pulling image")]
    e = rayservice.unschedulable(pulling, [head(containers=waiting)], schedule_s=120)
    assert (e.cls, e.code) == ("capacity", "unschedulable"), e
    assert f"in 2 min: the head pod is still starting ({reason} and pulling its image)" in e.cause, e.cause
    assert "pre-pull" in e.fix and "deploy again in a few minutes" in e.fix
    assert not any(w in f"{e.cause} {e.fix}" for w in ("autoscaler never", "NetworkPolicy", "egress")), e
    assert (
        "(not started)" in rayservice.unschedulable([], [head(containers=[{"name": "autoscaler", "state": {}}])]).cause
    )


def test_the_hints_state_the_plans_own_worker_size():
    """Fix round 1: a GPU deploy's fixes name its worker's requests, not the CPU worker's 2 CPU and 8Gi."""
    from gpubox import instances

    res = render.worker_resources(instances.load()["ml.g6.12xlarge"], 4)
    rs = {
        "spec": {
            "rayClusterConfig": {"workerGroupSpecs": [{"template": {"spec": {"containers": [{"resources": res}]}}}]}
        }
    }
    for why in ("0/1 nodes are available: 1 Insufficient memory.", "exceeded quota: q", "something else"):
        e = rayservice.unschedulable([{"reason": "FailedScheduling", "message": why}], [head(), pod("w")], rs=rs)
        assert "the worker 36 CPU, 144Gi and 4 nvidia.com/gpu" in e.fix, e.fix
    assert "the worker 2 CPU, 8Gi)" in rayservice.unschedulable([ev("FailedScheduling", "Insufficient cpu")]).fix


def test_the_affinity_hint_names_the_node_health_label():
    """M4c ruling 43: on HyperPod the affinity line says first that no Schedulable node matches."""
    worker = {"containers": [{"resources": render.worker_resources(None, 0)}]}
    hyperpod_rs = {
        "spec": {
            "rayClusterConfig": {
                "workerGroupSpecs": [{"template": {"spec": {**worker, "affinity": render.HEALTH_AFFINITY}}}]
            }
        }
    }
    plain_rs = {"spec": {"rayClusterConfig": {"workerGroupSpecs": [{"template": {"spec": worker}}]}}}
    events = [ev("FailedScheduling", "0/3 nodes are available: 3 node(s) didn't match Pod's node affinity/selector.")]
    e = rayservice.unschedulable(events, [], schedule_s=1, rs=hyperpod_rs)
    assert e.fix.startswith("no Schedulable node (sagemaker.amazonaws.com/node-health-status) matches"), e.fix
    assert "node-health-status" not in rayservice.unschedulable(events, [], schedule_s=1, rs=plain_rs).fix
    quota = [ev("FailedScheduling", "exceeded quota: q")]  # only the affinity line gets it
    assert "node-health-status" not in rayservice.unschedulable(quota, [], schedule_s=1, rs=hyperpod_rs).fix


def _rs_with(head_affinity=None, worker_affinity=None, env=None):
    def spec(aff):
        s = {"containers": [{"resources": render.worker_resources(None, 0), "env": env or []}]}
        return {**s, "affinity": aff} if aff is not None else s

    return {
        "spec": {
            "rayClusterConfig": {
                "headGroupSpec": {"template": {"spec": spec(head_affinity)}},
                "workerGroupSpecs": [{"template": {"spec": spec(worker_affinity)}}],
            }
        }
    }


AFFINITY_MISS = [
    ev("FailedScheduling", "0/3 nodes are available: 3 node(s) didn't match Pod's node affinity/selector.")
]


def test_the_health_fix_needs_hyperpods_affinity_itself_not_its_label_anywhere():
    """Task 3 review minors 1-2: the affinity hint is named, and HyperPod is the templates' exact affinity, not the
    label's text somewhere in the RayService (an env value, say)."""
    assert rayservice.AFFINITY.search(AFFINITY_MISS[0]["message"])
    assert any(p is rayservice.AFFINITY for p, _ in rayservice.HINTS)
    on_head = rayservice.unschedulable(
        AFFINITY_MISS, [], schedule_s=1, rs=_rs_with(head_affinity=render.HEALTH_AFFINITY)
    )
    assert on_head.fix.startswith("no Schedulable node"), on_head.fix
    env = [{"name": "X", "value": render.HEALTH}]
    assert not rayservice.unschedulable(AFFINITY_MISS, [], schedule_s=1, rs=_rs_with(env=env)).fix.startswith(
        "no Schedulable"
    )
    other = {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [
                    {"matchExpressions": [{"key": render.HEALTH, "operator": "In", "values": ["Unschedulable"]}]}
                ]
            }
        }
    }
    assert not rayservice.unschedulable(AFFINITY_MISS, [], schedule_s=1, rs=_rs_with(other, other)).fix.startswith(
        "no Sch"
    )


def test_hyperpods_health_check_taint_says_wait_not_tolerate():
    """Task 3 review minor 5: HyperPod taints a node under its deep health check; tolerating it is the wrong fix."""
    hp = _rs_with(render.HEALTH_AFFINITY, render.HEALTH_AFFINITY)
    checking = [
        ev(
            "FailedScheduling",
            "0/2 nodes are available: 2 node(s) had untolerated taint "
            "{sagemaker.amazonaws.com/node-health-status: Unschedulable}. preemption: 0/2 nodes are available",
        )
    ]
    e = rayservice.unschedulable(checking, [], schedule_s=1, rs=hp)
    assert "health-check" in e.fix and "wait" in e.fix and "tolerations" not in e.fix, e.fix
    mixed = [
        ev(
            "FailedScheduling",
            "0/2 nodes are available: 1 node(s) had untolerated taint "
            "{sagemaker.amazonaws.com/node-health-status: Unschedulable}, 1 node(s) had untolerated taint "
            "{team: a}.",
        )
    ]
    assert "[eks] tolerations" in rayservice.unschedulable(mixed, [], schedule_s=1, rs=hp).fix
    team = [ev("FailedScheduling", "0/1 nodes are available: 1 node(s) had untolerated taint {team: a}.")]
    assert "[eks] tolerations" in rayservice.unschedulable(team, [], schedule_s=1, rs=hp).fix


def test_a_crash_loop_says_what_the_runtime_said():
    """M4c try 2: "StartError with exit code 128" alone left the person stuck; the runtime's message says why."""
    said = (
        "failed to create containerd task: failed to create shim task: OCI runtime create failed: "
        "nvidia-container-cli: initialization error: nvml error: driver not loaded: unknown " + "x" * 600
    )
    looping = {
        "name": "ray-head",
        "state": {"waiting": {"reason": "CrashLoopBackOff"}},
        "lastState": {"terminated": {"reason": "StartError", "exitCode": 128, "message": said}},
    }
    e = failure([pod("h", containers=[looping])])
    assert (e.cls, e.code) == ("container", "crash-loop") and "StartError with exit code 128" in e.cause
    assert "nvidia-container-cli: initialization error" in e.cause and len(e.cause) < 520, e.cause
    assert "gpubox logs" in e.fix and "comes to EKS" not in e.fix


def test_a_pod_with_no_sandbox_network_is_a_container_failure_not_capacity():
    """hyperpod try 3: the pods were scheduled but VPC CNI failed every sandbox create; that's the node's CNI, so the
    error names the pod and its node, never capacity/unschedulable."""
    h = head()
    h["spec"] = {"nodeName": "hyperpod-i-0123456789abcdef0"}
    box = {
        "reason": "FailedCreatePodSandBox",
        "involvedObject": {"name": "gpubox-x-head-abc"},
        "message": 'Failed to create pod sandbox: plugin type="aws-cni" failed (add): failed to setup network policy',
    }
    e = rayservice.unschedulable([box], [h], schedule_s=900)
    assert (e.cls, e.code) == ("container", "pod-sandbox"), e
    assert "gpubox-x-head-abc on node hyperpod-i-" in e.cause and "15 min" in e.cause and "aws-node" in e.fix
    assert rayservice.unschedulable([box], [head()]).cause.startswith("pod gpubox-x-head-abc on node unknown")


def test_a_dry_run_in_a_missing_namespace_names_it():
    """2026-11-02 (S3 spike): the cluster's dry run said `namespaces "<ns>" not found` and the fix sent the person to
    their admin; it now names the namespace and how to make it. Trial 15: the scrubbed cause showed a gpubox-...
    namespace as <name>, so the cause is gpubox's own words with the real name."""
    from gpubox.targets.eks.rayservice import dry_run_refused

    e = dry_run_refused(
        'could not diff the manifests: Error from server (NotFound): namespaces "<name>" not found', "gpubox-test"
    )
    assert e.code == "dry-run-refused" and e.cause == "the cluster's dry run found no namespace gpubox-test"
    assert "kubectl create namespace gpubox-test" in e.fix and "[eks] namespace" in e.fix
    other = dry_run_refused("admission webhook denied the request", "team-a")
    assert "ask your cluster admin" in other.fix and other.cause == "admission webhook denied the request"


def test_the_idle_off_line_counts_each_deployments_own_floor(tmp_path, capsys):
    """F1 (the real EKS idle rerun, 2026-11-04): idle off's line reads the applied RayService, so Slow's own min 2 and
    App's [scale] 1 say up to 3 workers, not the defaults' one; a plan.json that can't be read keeps the defaults' words."""
    from gpubox.targets.eks.plan.lifecycle import idle_request
    from tests.unit.test_eks_idle import rendered, two

    rs = idle_request(
        rendered(tmp_path, files={"config.yaml": two(", autoscaling_config: {min_replicas: 2, max_replicas: 3}")})[-1],
        "off",
    )
    state.atomic_write_json(state.plan_path(DEP), {"requests": [{"kind": "rayservice", "request": rs}]})
    _done(Globals(), EksView(), {"command": "idle", "deployment": DEP, "target": "eks", "idle": "off"})
    assert (
        capsys.readouterr().out.strip()
        == f"{DEP}: idle off done; up to 3 workers and the head stay up until gpubox idle on, stop or down."
    )
    state.plan_path(DEP).write_text("x")
    _done(Globals(), EksView(), {"command": "idle", "deployment": DEP, "target": "eks", "idle": "off"})
    assert "one worker and the head" in capsys.readouterr().out
