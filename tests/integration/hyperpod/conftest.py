"""The HyperPod tier (M4c Task 7, rulings 46-48; M4d Task 11): one private HyperPod EKS cluster per test run (human,
2026-10-26), made by `gpubox cluster create` and deleted by `gpubox cluster delete`, in the SageMaker test account,
us-east-1 only (tests/harness/hyperpod_frame.py). It runs only with GPUBOX_TEST_HYPERPOD=1: `make test-cluster`
(GPUBOX_TEST_CLUSTER=auto) makes a plain EKS Auto Mode cluster with the gpubox-gpu pool and runs test_auto;
`make test-cluster-hyperpod` makes it with the 2 x ml.m5.xlarge group and no add-on (the ml.g5.xlarge group joins by UpdateCluster only for the
GPU module), and
runs the add-on ladder, then the HyperPod CPU and GPU modules on it. The session holds `.integration/locks/hyperpod.lock` exclusive and the
kept stack's `stack-users.lock` shared (aws_stack: create needs the gpubox stack, S3 mode its bucket); the GPU session
takes `gpu.lock` exclusive before the create (the g5 counts toward the shared GPU cap) and holds it until the cluster
is gone. The `frame` fixture builds the cluster and always tears it down: the harness's part, gpubox cluster delete,
then the reaper for the run; the Makefile's verify sweep follows. On any abnormal exit (the driver killed, the terminal closed), the main session's first action
is `python -m tests.reaper.reap --run <run> --apply`, then `--verify`. Every module here sets
`pytestmark = pytest.mark.network`, so the offline guard leaves its AWS files and switches alone."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
from typing import TYPE_CHECKING

import pytest

from gpubox.targets.cluster import spec
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.integration.aws import t2
from tests.spike.conftest import aws_stack  # noqa: F401  the kept gpubox stack and bucket, stack-users.lock shared

if TYPE_CHECKING:
    from pathlib import Path

FRAME_JSON = testenv.REPO / "docs" / "spikes" / "hp" / "frame.json"  # in git: no account, ARN, profile or ID


def record(section: str, answer: dict, path: Path = FRAME_JSON) -> None:
    """`answer` into `path` (docs/spikes/hp/frame.json) under `section`, refused if it holds an account ID, an ARN, the
    profile, or an AWS resource ID (the file is in git)."""
    text = json.dumps(answer, sort_keys=True)
    secret = [v for v in (testenv.get("GPUBOX_AWS_PROFILE"), testenv.get("GPUBOX_AWS_ACCOUNT")) if v]
    ids = re.search(r"\d{12}|arn:|\b(?:i|vpc|subnet|sg|eni|vpce)-[0-9a-f]{8,}\b", text)
    assert ids is None and not [v for v in secret if v in text], f"{section}: unredacted evidence"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    doc[section] = answer
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# the ladder before the rungs need its add-ons; the edges (a resumed create) before the GPU module adds the g5 group
ORDER = ("test_auto", "test_ladder", "test_hp_cpu", "test_edges", "test_refusals", "test_hp_gpu")


def pytest_collection_modifyitems(items):
    """The modules in ORDER on the session's one cluster (stable within each)."""
    items.sort(key=lambda i: next((n for n, m in enumerate(ORDER) if f"/{m}.py" in i.nodeid), len(ORDER)))


def mode() -> str:
    """The session's cluster: `auto` (make test-cluster: plain Auto Mode) or `hyperpod` (make test-cluster-hyperpod)."""
    return testenv.get("GPUBOX_TEST_CLUSTER", "hyperpod")


def skip_reason() -> str | None:
    """Why the tier doesn't run here, before any AWS call: no switch, a missing tool or .env value, another region."""
    if testenv.get("GPUBOX_TEST_HYPERPOD") != "1":
        return (
            "the HyperPod tier runs only with GPUBOX_TEST_HYPERPOD=1 (make test-cluster or make test-cluster-hyperpod)"
        )
    if gone := [t for t in hf.TOOLS if shutil.which(t) is None]:
        return f"the HyperPod tier needs {', '.join(gone)} on PATH"
    if reason := testenv.missing(testenv.T2_NEEDS):
        return reason
    if testenv.get("GPUBOX_AWS_REGION", hf.REGION) != hf.REGION or testenv.get("AWS_REGION", hf.REGION) != hf.REGION:
        return f"the HyperPod tier runs in {hf.REGION} only: set GPUBOX_AWS_REGION and AWS_REGION to it"
    return None


@pytest.fixture(scope="session")
def frame(request, tmp_path_factory):
    """This session's frame (the cpu group), up; torn down on every exit path (Frame.down ends in the reaper). The
    locks a later fixture takes on `held` (gpu_frame's gpu.lock) are released only after that."""
    if reason := skip_reason():
        pytest.skip(reason)
    locks = testenv.locks_dir()
    with (locks / "hyperpod.lock").open("a", encoding="utf-8") as lock, contextlib.ExitStack() as held:
        testenv.wait_flock(lock, "hyperpod.lock", "another HyperPod session has its frame up")
        request.getfixturevalue("aws_stack")
        gpu = testenv.get("GPUBOX_TEST_HYPERPOD_GPU") == "1"
        if (
            gpu
        ):  # before the create: the GPU session's GPU (the p4d, hyperpod_frame's gpu and AUTO_GPU) counts from then
            held.enter_context(t2.hold(locks, [(t2.GPU_LOCK, t2.EXCLUSIVE)]))
        from gpubox.targets.cluster import spec

        ladder = mode() == "hyperpod" and testenv.get(spec.ADDONS_SWITCH) == "none"
        f = hf.Frame(tmp_path_factory.mktemp("hyperpod"), gpu=gpu, hyperpod=mode() == "hyperpod", ladder=ladder)
        f.held = held
        try:
            f.up()
            yield f
        finally:
            try:
                f.down()
            finally:  # the bootstrap order's and the deletes' seconds, and the run's answers (Task 7 Step 7)
                section = "auto" if not f.hyperpod else "run1+2" if f.gpu else "run1"
                record(section, {"times": f.times, "facts": f.facts})


@pytest.fixture(scope="session")
def gpu_frame(frame):
    """The same cluster, created with its GPU group (and gpu.lock held) when GPUBOX_TEST_HYPERPOD_GPU=1 (make
    test-cluster-hyperpod)."""
    if not (frame.gpu and frame.hyperpod):
        pytest.skip("the HyperPod GPU rung runs only with GPUBOX_TEST_HYPERPOD_GPU=1 (make test-cluster-hyperpod)")
    if not frame.gpu_group:  # the ladder's session: the g5 joins only now, so it never bills through the ladder
        frame._timed("add_gpu", frame.add_gpu)
    return frame


@pytest.fixture(scope="session")
def hp_frame(frame):
    """The session's cluster when it has HyperPod groups (make test-cluster-hyperpod)."""
    if not frame.hyperpod:
        pytest.skip("a HyperPod module: make test-cluster-hyperpod")
    return frame


@pytest.fixture(scope="session")
def auto_frame(frame):
    """The session's cluster when it is plain Auto Mode (make test-cluster)."""
    if frame.hyperpod:
        pytest.skip("the plain Auto Mode module: make test-cluster")
    return frame


def policy_endpoints(frame) -> list[dict] | str:
    """The VPC CNI's PolicyEndpoints (networking.k8s.aws), read as admin: each one's namespace, name, pod selector size
    and selected pods; "absent" when the CRD isn't there."""
    try:
        items = frame._kubectl("get", "policyendpoints.networking.k8s.aws", "--all-namespaces")["items"]
    except RuntimeError as e:
        return "absent" if "doesn't have a resource type" in str(e) else f"unread: {str(e)[-300:]}"
    out = []
    for p in items:
        spec, sel = p.get("spec") or {}, (p.get("spec") or {}).get("podSelector") or {}
        out.append(
            {
                "namespace": p["metadata"].get("namespace"),
                "name": p["metadata"]["name"],
                "selector_size": len(sel.get("matchLabels") or {}) + len(sel.get("matchExpressions") or []),
                "pods": len(spec.get("podSelectorEndpoints") or []),
                "ingress": len(spec.get("ingress") or []),
                "egress": len(spec.get("egress") or []),
            }
        )
    return out


def why(app, *select: str) -> dict:
    """On a failure, before the down (scrubbed; each read on its own, so one refusal keeps the rest): the selected
    pods' events and where they landed (try 2's sandbox failure), and Karpenter's NodePools, NodeClaims and the
    default NodeClass with their events (try 2's GPU probe that got no NodeClaim)."""
    from tests.spike import m4e_probe as mp

    NS = kh.NAMESPACE

    def read(*args: str) -> dict:
        try:
            return app.frame._kubectl(*args)
        except Exception as e:  # evidence for a failure already under way
            return {"items": [], "error": f"{' '.join(args)}: {type(e).__name__} {e}"[:400]}

    got = {
        a: read("get", *a.split())
        for a in (
            "events --all-namespaces",
            "pods --all-namespaces",
            "nodes",
            "nodepools",
            "nodeclaims",
            "nodeclass default",
        )
    }
    events, pods = got["events --all-namespaces"]["items"], read("get", "pods", f"--namespace={NS}", *select)["items"]
    karp = [*got["nodepools"]["items"], *got["nodeclaims"]["items"], got["nodeclass default"]]

    def previous(pod: dict, container: str) -> str:  # the restarted container's last words
        f = app.frame
        try:
            return kh._run(
                [
                    kh.KUBECTL,
                    f"--kubeconfig={f.cluster.kubeconfig}",
                    f"--context={f.cluster.admin_context}",
                    "logs",
                    pod["metadata"]["name"],
                    f"--container={container}",
                    "--previous",
                    "--tail=40",
                    f"--namespace={NS}",
                ],
                env=f.env,
            ).stdout.decode(errors="replace")
        except Exception as e:  # evidence for a failure already under way
            return f"{type(e).__name__} {e}"[:400]

    logs = {
        f"{(p['metadata'].get('labels') or {}).get('ray.io/node-type')}/{c['name']}": previous(p, c["name"])
        for p in pods
        for c in (p.get("status") or {}).get("containerStatuses") or []
        if c.get("restartCount")
    }
    # a claim that failed to launch is deleted at once (try 3: ten nominated, none left): its events outlive it
    claims = sorted(
        {
            (str(e.get("reason")), str(e.get("message")))
            for e in events
            if (e.get("involvedObject") or {}).get("kind") == "NodeClaim"
            and str(e["involvedObject"].get("name", "")).startswith(f"{spec.POOL}-")
        }
    )

    # a restarted head's earlier Ray sessions, kept in its ray-tmp emptyDir (try 4: ray_client_server exited 1, so
    # Ray killed the head): each Ray process's .err tail, newest sessions last
    def sessions(pod: dict) -> str:
        f = app.frame
        sh = (
            "ls -la /tmp/ray /tmp/ray/session_latest/logs 2>&1 | tail -n 40; for s in /tmp/ray/session_2*; do for l in $s/logs/ray_client_server*.err $s/logs/ray_client_server*.out "
            '$s/logs/raylet.err $s/logs/gcs_server.err; do [ -s $l ] && echo "== $l" && tail -n 15 $l; done; '
            "done 2>/dev/null | tail -n 120"
        )
        try:
            return kh._run(
                [
                    kh.KUBECTL,
                    f"--kubeconfig={f.cluster.kubeconfig}",
                    f"--context={f.cluster.admin_context}",
                    "exec",
                    pod["metadata"]["name"],
                    "--container=ray-head",
                    f"--namespace={NS}",
                    "--",
                    "sh",
                    "-c",
                    sh,
                ],
                env=f.env,
                timeout=60,
            ).stdout.decode(errors="replace")
        except Exception as e:  # evidence for a failure already under way
            return f"{type(e).__name__} {e}"[:400]

    ray_sessions = {
        p["metadata"]["name"][-5:]: sessions(p)
        for p in pods
        if (p["metadata"].get("labels") or {}).get("ray.io/node-type") == "head"
        and any(c.get("restartCount") for c in (p.get("status") or {}).get("containerStatuses") or [])
    }

    # every head's own view (hyperpod try 8: no worker pod in 15 min, and nothing kept to say why): the autoscaler's
    # log tail, then `ray status` and `serve status` from the head
    def head_view(pod: dict) -> dict:
        f = app.frame
        base = [
            kh.KUBECTL,
            f"--kubeconfig={f.cluster.kubeconfig}",
            f"--context={f.cluster.admin_context}",
            f"--namespace={NS}",
        ]
        out = {}
        # main hyperpod try 1: the LLM head's node thrashed (load 43 on 4 CPUs, IO and memory pressure 65-90% full):
        # the node's memory, the pressure files and the cgroup's memory, read first, as they are quick
        sh_pressure = (
            "grep -E 'MemTotal|MemAvailable|^Cached|Shmem:|Dirty' /proc/meminfo; cat /proc/loadavg; "
            "for r in cpu io memory; do echo $r $(head -1 /proc/pressure/$r) $(tail -1 /proc/pressure/$r); "
            "done; cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current; grep -E '^(anon|file|shmem"
            "|workingset_refault_file|pgmajfault) ' /sys/fs/cgroup/memory.stat; df -h /tmp/ray / | tail -2"
        )
        sh_dashboard = (
            # main hyperpod try 3: a missing log made the loop exit 1, and the read lost its output: list, then true
            "cd /tmp/ray/session_latest/logs && ls; for f in ray_process_exit.log dashboard.log dashboard.err "
            "dashboard_agent*.log dashboard_agent*.err; do [ -s $f ] && echo == $f && tail -n 40 $f; done 2>/dev/null; true"
        )
        for key, args in (
            ("pressure", ["exec", pod["metadata"]["name"], "--container=ray-head", "--", "sh", "-c", sh_pressure]),
            ("autoscaler", ["logs", pod["metadata"]["name"], "--container=autoscaler", "--tail=60"]),
            # RAY_LOG_TO_STDERR puts the dashboard's and its agent's logs on the head container's
            # stream, not in session_latest/logs (reproduced locally, 2026-10-29)
            ("head_log", ["logs", pod["metadata"]["name"], "--container=ray-head", "--tail=-1"]),
            # main hyperpod try 2: the LLM head's dashboard (8265) and agent (52365) never listened, so
            # KubeRay could not submit the Serve app; their own logs say why
            ("dashboard", ["exec", pod["metadata"]["name"], "--container=ray-head", "--", "sh", "-c", sh_dashboard]),
            (
                "ray_status",
                [
                    "exec",
                    pod["metadata"]["name"],
                    "--container=ray-head",
                    "--",
                    "sh",
                    "-c",
                    "ray status -v 2>&1 | tail -n 60; serve status 2>&1 | tail -n 40",
                ],
            ),
        ):
            try:
                text = kh._run(base + args, env=f.env, timeout=90).stdout.decode(errors="replace")
                if key == "head_log":  # main try 4: the agent's repeats filled the tail; the start shows the head die
                    lines = text.splitlines()
                    # try 1 on llm-head: the dashboard's traceback has no "(dashboard)" prefix; keep 30 lines past an ERROR
                    err = {j for i, x in enumerate(lines) if " ERROR " in x for j in range(i, i + 30)}
                    text = "\n".join(
                        lines[:120]
                        + [
                            x
                            for j, x in enumerate(lines[120:], 120)
                            if j in err or "(dashboard)" in x or "exit" in x.lower()
                        ]
                    )
                out[key] = text[-6000:]
            except Exception as e:  # evidence for a failure already under way
                out[key] = f"{type(e).__name__} {e}"[:400]
        return out

    heads = {
        p["metadata"]["name"][-5:]: head_view(p)
        for p in pods
        if (p["metadata"].get("labels") or {}).get("ray.io/node-type") == "head"
    }
    # VPC CNI on the failing pods' nodes (hyperpod try 3's sandbox failure): aws-node's containers, then their log tails
    nodes = {(p.get("spec") or {}).get("nodeName") for p in pods} - {None}
    cni = [
        p
        for p in read("get", "pods", "--namespace=kube-system", "--selector=k8s-app=aws-node")["items"]
        if (p.get("spec") or {}).get("nodeName") in nodes
    ]

    def tail(pod: dict, container: str) -> str:
        f = app.frame
        try:
            return kh._run(
                [
                    kh.KUBECTL,
                    f"--kubeconfig={f.cluster.kubeconfig}",
                    f"--context={f.cluster.admin_context}",
                    "logs",
                    pod["metadata"]["name"],
                    f"--container={container}",
                    "--tail=40",
                    "--namespace=kube-system",
                ],
                env=f.env,
            ).stdout.decode(errors="replace")
        except Exception as e:  # evidence for a failure already under way
            return f"{type(e).__name__} {e}"[:400]

    aws_node = [
        {
            "containers": [
                {
                    "name": c.get("name"),
                    "ready": c.get("ready"),
                    "restarts": c.get("restartCount"),
                    "state": sorted(c.get("state") or {}),
                }
                for c in (p.get("status") or {}).get("containerStatuses") or []
            ],
            "logs": {c: tail(p, c) for c in ("aws-node", "aws-eks-nodeagent")},
        }
        for p in cni
    ]
    return mp.scrub(
        {
            "pods": mp.pod_facts(pods, events),
            "previous_logs": logs,
            "aws_node": aws_node,
            "ray_sessions": ray_sessions,
            "heads": heads,
            "all_nodes": [
                {
                    "type": (n["metadata"].get("labels") or {}).get("node.kubernetes.io/instance-type"),
                    "pool": (n["metadata"].get("labels") or {}).get("karpenter.sh/nodepool"),
                    "taints": sorted(t.get("key", "") for t in (n.get("spec") or {}).get("taints") or []),
                    "deleting": bool(n["metadata"].get("deletionTimestamp")),
                }
                for n in got["nodes"]["items"]
            ],  # try 8: a Pending pod has no node of its own
            "pool_claim_events": [{"reason": r, "message": m} for r, m in claims],
            "nodes": mp.node_facts(pods, got["nodes"]["items"], got["pods --all-namespaces"]["items"], events),
            "karpenter": mp.karpenter_facts([o for o in karp if o.get("kind")], events),
            "policy_endpoints": policy_endpoints(app.frame),
            "errors": [g["error"] for g in got.values() if "error" in g],
        }
    )
