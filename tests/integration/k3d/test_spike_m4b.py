"""The M4b k3d spike (M4b plan Task 1): hand-written manifests on the local k3d cluster with the real KubeRay operator
answer B1-B6, the facts rulings 26-32 rest on. Each test writes its answer into docs/spikes/m4/k3d-m4b.json (no
account ID, no token); docs/spikes/m4/k3d-results.md ("The M4b spike") reads them.

One RayService, in one `gpubox-test` that the harness makes and deletes (a module fixture), carries B1 to B5 in order:
B1 applies it, B2 edits it, B3 moves it to a new cluster, B5 deletes and applies it again. On a KubeRay other than
1.7.0 (GPUBOX_TEST_K3D_KUBERAY) only B1 and B5 run, and they answer B6. Run with
`GPUBOX_SPIKE=1 PYTEST_ADDOPTS="-k spike_m4b" make test-k3d`."""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from typing import TYPE_CHECKING

import httpx
import pytest

from gpubox import ids
from tests.harness import kube_harness as kh, testenv
from tests.integration.k3d import test_spike_m4 as m4

if TYPE_CHECKING:
    import subprocess

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(testenv.get("GPUBOX_SPIKE") != "1", reason="the M4b k3d spike runs only with GPUBOX_SPIKE=1"),
]

EVIDENCE = m4.EVIDENCE.with_name("k3d-m4b.json")
NAME, NS, APP = m4.NAME, m4.NS, m4.APP
V170 = kh.KUBERAY_VERSION == "1.7.0"
only_170 = pytest.mark.skipif(not V170, reason="B6 reruns only B1 and B5 on another KubeRay")
RAY_TMP = "/tmp/ray"  # noqa: S108  the product's emptyDir mount path inside the pod
LOGS = f"{RAY_TMP}/session_latest/logs"
TOKEN_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"
MARKER = "gpubox-spike-marker"
JSON_LINE = json.dumps({"gpubox": MARKER})
WORKER, RAY = "ray.io/node-type=worker", "ray.io/node-type"
DENIED = re.compile(r"(?<!,)\b40[13]\b|Unauthorized|Forbidden")  # not a log timestamp's milliseconds (06,403)
ACTED = re.compile(r"(Adding|Removing) \d+ node")
# The echo app: the skeleton's App, its predict answering ver.V, so a code change shows in the answer (MOQ: B2(i))
DEPLOYMENT = """import json
import sys

import ver
from ray import serve


@serve.deployment(max_ongoing_requests=MOQ, max_queued_requests=3, ray_actor_options={"num_cpus": 1})
class App:
    async def __call__(self, request) -> dict:
        return self.predict(await request.body())

    def predict(self, body: bytes) -> dict:
        print("gpubox-spike-marker", flush=True)
        print(json.dumps({"gpubox": "gpubox-spike-marker"}), file=sys.stderr, flush=True)
        return {"v": ver.V}


app = App.bind()
"""
V1 = {"deployment.py": DEPLOYMENT.replace("MOQ", "3"), "ver.py": 'V = "v1"\n'}
V2 = {"deployment.py": DEPLOYMENT.replace("MOQ", "4"), "ver.py": 'V = "v2"\n'}
# Ruling 27's autoscalerOptions and ruling 28's projected token, mounted in the autoscaler only
AUTOSCALER = {
    "idleTimeoutSeconds": 60,
    "upscalingMode": "Default",
    "resources": {"requests": {"cpu": "500m", "memory": "512Mi"}, "limits": {"memory": "512Mi"}},
    "securityContext": m4.HARDENED,
    "volumeMounts": [{"name": "autoscaler-token", "mountPath": TOKEN_DIR, "readOnly": True}],
}
TOKEN = {
    "name": "autoscaler-token",
    "projected": {
        "sources": [
            {"serviceAccountToken": {"path": "token", "expirationSeconds": 3607}},
            {"configMap": {"name": "kube-root-ca.crt", "items": [{"key": "ca.crt", "path": "ca.crt"}]}},
            {"downwardAPI": {"items": [{"path": "namespace", "fieldRef": {"fieldPath": "metadata.namespace"}}]}},
        ]
    },
}
TOLERATIONS = [{"key": "gpubox-spike", "operator": "Exists", "effect": "NoSchedule"}]
STDERR = [{"name": "RAY_LOG_TO_STDERR", "value": "1"}]
COUNTS = (
    "desiredWorkerReplicas",
    "readyWorkerReplicas",
    "availableWorkerReplicas",
    "minWorkerReplicas",
    "maxWorkerReplicas",
    "state",
)
# What the next apply renders; each edit changes it, and B5 applies it again as it is
S: dict = {"files": V1, "bundle": "1", "env": [], "tolerations": None, "placement": None, "round_trip": False}
# What the live worker group holds beyond the manifest (B1's a_ssa_unchanged_reapply): scaleStrategy from KubeRay's
# finalizer Update, numOfHosts and priority from CRD defaults; B5 renders it. The 1.6 CRD has no `priority`, and strict
# field validation refuses it there
ROUND_TRIP = {"numOfHosts": 1, "scaleStrategy": {}, **({"priority": 0} if V170 else {})}


def record(key: str, answer: dict) -> None:
    doc: dict = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    target = doc if V170 else doc.setdefault("B6", {})
    if not V170:
        target["kuberay"] = kh.KUBERAY_VERSION
    target[key] = answer
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def serve_config(bundle: str) -> str:
    scaling = {
        "min_replicas": 0,
        "initial_replicas": 1,
        "max_replicas": 1,
        "target_ongoing_requests": 2,
        "downscale_to_zero_delay_s": 60,
    }  # 60 s, not ruling 27's 900, keeps the spike short
    return json.dumps(
        {
            "applications": [
                {
                    "name": "app",
                    "route_prefix": "/",
                    "import_path": "deployment:app",
                    "runtime_env": {"env_vars": {"GPUBOX_BUNDLE": bundle}},
                    "deployments": [{"name": "App", "autoscaling_config": scaling}],
                }
            ]
        }
    )


def template(role: str, cpu: str, memory: str) -> dict:
    """The product's pod shape (ManifestRenderer.template: code and ray-tmp mounts, preStop, hardened), with ruling 28's
    token volume on the head and the edits B2 and B3 make."""
    ray: dict = {
        "name": f"ray-{role}",
        "image": m4.IMAGE,
        "env": [{"name": "PYTHONPATH", "value": APP}, *S["env"]],
        "securityContext": m4.HARDENED,
        "lifecycle": {"preStop": {"exec": {"command": ["ray", "stop"]}}},
        "resources": {"requests": {"cpu": cpu, "memory": memory}, "limits": {"memory": memory}},
        "volumeMounts": [
            {"name": "code", "mountPath": APP, "readOnly": True},
            {"name": "ray-tmp", "mountPath": RAY_TMP},
        ],
    }
    items = [{"key": k, "path": k} for k in sorted(S["files"])]
    spec: dict = {
        "automountServiceAccountToken": False,
        "containers": [ray],
        "volumes": [
            {"name": "code", "configMap": {"name": f"{NAME}-code", "items": items}},
            {"name": "ray-tmp", "emptyDir": {}},
        ],
    }
    meta = {}
    if role == "head":
        spec["volumes"].append(TOKEN)
    else:
        ray["readinessProbe"] = m4.READINESS
        if S["tolerations"]:
            spec["tolerations"] = S["tolerations"]
        if S["placement"]:
            meta["annotations"] = {"gpubox/placement-sha256": S["placement"]}
    return {"metadata": meta, "spec": spec}


def objects() -> dict:
    rs = {
        "apiVersion": "ray.io/v1",
        "kind": "RayService",
        "metadata": {"name": NAME},
        "spec": {
            "upgradeStrategy": {"type": "NewCluster"},
            "serveConfigV2": serve_config(S["bundle"]),
            "rayClusterConfig": {
                "rayVersion": m4.RAY_VERSION,
                "enableInTreeAutoscaling": True,
                "autoscalerOptions": AUTOSCALER,
                "headGroupSpec": {
                    "rayStartParams": {"num-cpus": "0", "num-gpus": "0"},
                    "template": template("head", "1", "4Gi"),
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "cpu",
                        "replicas": 0,
                        "minReplicas": 0,
                        "maxReplicas": 1,
                        "rayStartParams": {},
                        "template": template("worker", "2", "8Gi"),
                        **(ROUND_TRIP if S["round_trip"] else {}),
                    }
                ],
            },
        },
    }
    cm = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": f"{NAME}-code"}, "data": S["files"]}
    return {"apiVersion": "v1", "kind": "List", "items": [cm, rs]}


def apply(c: kh.Cluster, **change) -> float:
    """One server-side apply of the ConfigMap and the RayService with `change`; when it returned. It forces
    conflicts: KubeRay's finalizer Update takes over the atomic workerGroupSpecs (B1's a_ssa_unchanged_reapply)."""
    S.update(change)
    m4.kube(
        c,
        "apply",
        "--server-side=true",
        "--field-manager=gpubox-spike",
        "--force-conflicts=true",
        "--filename=-",
        input=json.dumps(objects()).encode(),
    )
    return time.monotonic()


def differ(live, mine, path: str = "") -> list[str]:
    """The paths where the server's object differs from the manifest."""
    if isinstance(live, dict) and isinstance(mine, dict):
        return [p for k in sorted(set(live) | set(mine)) for p in differ(live.get(k), mine.get(k), f"{path}.{k}")]
    if isinstance(live, list) and isinstance(mine, list) and len(live) == len(mine):
        return [p for i, (a, b) in enumerate(zip(live, mine, strict=True)) for p in differ(a, b, f"{path}[{i}]")]
    return [] if live == mine else [f"{path}: live {json.dumps(live)[:120]}, manifest {json.dumps(mine)[:120]}"]


def since(t0: float) -> float:
    return round(time.monotonic() - t0, 1)


def serving(c: kh.Cluster) -> tuple[str | None, str | None]:
    """The RayService's active and pending RayCluster names."""
    st = m4.get(c, "rayservice", NAME).get("status") or {}
    return (st.get("activeServiceStatus") or {}).get("rayClusterName"), (st.get("pendingServiceStatus") or {}).get(
        "rayClusterName"
    )


def clusters(c: kh.Cluster) -> dict[str, dict]:
    return {rc["metadata"]["name"]: rc for rc in m4.get(c, "rayclusters")["items"]}


def counts(c: kh.Cluster, cluster: str | None) -> dict:
    st = (clusters(c).get(cluster or "") or {}).get("status") or {}
    return {k: st.get(k) for k in COUNTS}


def live(c: kh.Cluster, selector: str) -> list[dict]:
    return [
        p for p in m4.get(c, "pods", f"--selector={selector}")["items"] if not p["metadata"].get("deletionTimestamp")
    ]


def node(c: kh.Cluster, role: str) -> str | None:
    """The active cluster's live head or worker pod, by name; None when there is none."""
    found = live(c, f"ray.io/cluster={serving(c)[0]},ray.io/node-type={role}")
    return found[0]["metadata"]["name"] if found else None


def run(c: kh.Cluster, pod: str, container: str, *argv: str) -> subprocess.CompletedProcess[bytes]:
    return kh.kubectl(c, "exec", pod, f"--container={container}", "--", *argv, namespace=NS, check=False)


def serve(c: kh.Cluster) -> dict:
    """The Serve REST API's view of App, read on the active head: its replicas, max_ongoing_requests, log files."""
    r = run(
        c,
        node(c, "head") or "",
        "ray-head",
        "curl",
        "-s",
        "--max-time",
        "5",
        "http://localhost:8265/api/serve/applications/",
    )
    try:
        dep = json.loads(r.stdout)["applications"]["app"]["deployments"]["App"]
    except (ValueError, KeyError, TypeError):
        return {"error": (r.stdout + r.stderr).decode(errors="replace")[-200:]}
    reps = dep.get("replicas") or []
    return {
        "replicas": {x["replica_id"]: x["state"] for x in reps},
        "moq": dep["deployment_config"].get("max_ongoing_requests"),
        "log_files": [x.get("log_file_path") for x in reps],
    }


def mounted(c: kh.Cluster, pod: str | None, container: str) -> str | None:
    """The version in the pod's mounted ver.py."""
    m = re.search(r'V = "(\w+)"', run(c, pod, container, "cat", f"{APP}/ver.py").stdout.decode()) if pod else None
    return m.group(1) if m else None


def post(c: kh.Cluster, timeout: float = 10) -> dict:
    """One POST through a fresh port-forward of the Serve Service: its status (or error), version and seconds."""
    start = time.monotonic()
    try:
        with m4.forward(c) as (port, _), httpx.Client(trust_env=False, timeout=timeout) as client:
            r = client.post(f"http://127.0.0.1:{port}/", content=b"spike")
        out = {
            "status": r.status_code,
            "v": r.json().get("v") if r.is_success else None,
            "body": None if r.is_success else r.text[:200],
        }
    except (RuntimeError, httpx.HTTPError) as e:
        out = {"status": type(e).__name__, "v": None, "body": str(e)[:200]}
    return {**out, "s": since(start)}


def first_2xx(c: kh.Cluster, budget: float = 600) -> dict:
    """POSTs (client timeout: what is left of `budget`) until one answers 2xx: seconds to it, and the tries."""
    start, tries = time.monotonic(), []
    while (left := budget - (time.monotonic() - start)) > 0:
        tries.append(post(c, timeout=left))
        if tries[-1]["v"] is not None:
            return {"first_2xx_s": since(start), "tries": len(tries), "first": tries[:3]}
        time.sleep(1)
    return {"first_2xx_s": None, "tries": len(tries), "first": tries[:3], "last": tries[-1:]}


def endpoints(c: kh.Cluster) -> list[str]:
    slices = m4.get(c, "endpointslices", f"--selector=kubernetes.io/service-name={NAME}-serve-svc")["items"]
    return sorted(
        f"{e['targetRef']['name']} ready={(e.get('conditions') or {}).get('ready')}"
        for s in slices
        for e in s.get("endpoints") or []
    )


def brief(o: dict) -> dict:
    meta = o["metadata"]
    return {
        "name": meta["name"],
        "labels": meta.get("labels"),
        "ownerReferences": [
            {k: r.get(k) for k in ("kind", "name", "controller")} for r in meta.get("ownerReferences") or []
        ],
        **{k: o[k] for k in ("rules", "subjects", "roleRef") if k in o},
    }


def upgrade(c: kh.Cluster, budget: float = 900, **change) -> dict:
    """Apply `change` and follow KubeRay's NewCluster upgrade: seconds to a pending cluster (and the conditions then),
    to the switch, and to the old cluster's deletion. At `budget` it returns what it saw."""
    old = serving(c)[0]
    t0 = apply(c, **change)
    out: dict = {"old": old}
    ready: set = set()

    def step() -> bool:
        doc = m4.get(c, "rayservice", NAME)
        st = doc.get("status") or {}
        ready.add(m4.condition(doc, "Ready").get("status"))
        pending = (st.get("pendingServiceStatus") or {}).get("rayClusterName")
        if pending and "pending_s" not in out:
            out.update(
                pending=pending,
                pending_s=since(t0),
                conditions={x["type"]: x["status"] for x in st.get("conditions") or []},
            )
        active = (st.get("activeServiceStatus") or {}).get("rayClusterName")
        if active != old and "switch_s" not in out:
            out.update(active=active, switch_s=since(t0))
        if "switch_s" in out and old not in clusters(c):
            out["old_deleted_s"] = since(t0)
        return "old_deleted_s" in out or time.monotonic() - t0 > budget

    m4.wait(c, step, budget + 120, "the NewCluster upgrade", every=2)
    return {**out, "ready_seen": sorted(ready, key=str)}


@pytest.fixture(scope="module")
def spike_ns(k3d_cluster):
    """`gpubox-test` for the whole module (deleted after it, UID and labels checked)."""
    c, run_id = k3d_cluster, kh.new_run()
    uid = kh.create_namespace(c, run_id)
    try:
        yield c
    finally:
        kh.delete_namespace(c, uid, run_id)


def test_b1_the_autoscaler_its_token_and_scale_to_zero(spike_ns):
    c = spike_ns
    stages: dict = {}
    answer: dict = {"kuberay": kh.KUBERAY_VERSION, "e_raycluster_status": stages}
    t0 = apply(c)

    hold = {"head": ""}  # the head pod, once there is one: the finally reads its token and autoscaler log

    def up() -> bool:
        active, pending = serving(c)
        cl = active or pending
        if not hold["head"] and (heads := live(c, "ray.io/node-type=head")):
            hold["head"] = heads[0]["metadata"]["name"]
        if cl and "applied" not in stages:
            stages["applied"] = counts(c, cl)
        if "worker_running_s" not in answer and any(p["status"].get("phase") == "Running" for p in live(c, WORKER)):
            answer["worker_running_s"] = since(t0)
            stages["worker_running"] = counts(c, cl)
        return m4.ready(c)

    try:
        m4.wait(c, up, 1800, "the RayService Ready", every=2)
        answer["c_ready_s"] = since(t0)
        cl = serving(c)[0] or ""
        head = hold["head"]
        stages["ready"] = counts(c, cl)
        answer["e_status_keys"] = sorted(clusters(c)[cl].get("status") or {})
        hp = m4.get(c, "pod", head)
        answer["a_made_by_kuberay"] = {
            kind: [
                brief(o)
                for o in m4.get(c, kind)["items"]
                if cl in [r["name"] for r in o["metadata"].get("ownerReferences") or []]
            ]
            for kind in ("serviceaccounts", "roles", "rolebindings")
        }
        answer["a_head_pod"] = {
            "serviceAccountName": hp["spec"].get("serviceAccountName"),
            "automountServiceAccountToken": hp["spec"].get("automountServiceAccountToken"),
            "mounts": {
                x["name"]: [f"{m['name']}:{m['mountPath']}" for m in x.get("volumeMounts") or []]
                for x in hp["spec"]["containers"]
            },
        }
        # the product's apply: server-side, never --force-conflicts, of the unchanged manifest
        held = m4.get(c, "rayservice", NAME)
        plain = kh.kubectl(
            c,
            "apply",
            "--server-side=true",
            "--field-manager=gpubox-spike",
            "--filename=-",
            namespace=NS,
            input=json.dumps(objects()).encode(),
            check=False,
        )
        answer["a_ssa_unchanged_reapply"] = {
            "exit": plain.returncode,
            "stderr": plain.stderr.decode(errors="replace").strip()[:400],
            "finalizers": held["metadata"].get("finalizers"),
            "worker_groups_live_vs_manifest": differ(
                held["spec"]["rayClusterConfig"]["workerGroupSpecs"],
                objects()["items"][1]["spec"]["rayClusterConfig"]["workerGroupSpecs"],
            ),
        }

        # (d): after the last call, to 0 replicas (Serve) and to the worker pod's deletion (the autoscaler)
        answer["d_last_call"] = post(c)
        t1 = time.monotonic()
        stages["after_call"] = counts(c, cl)

        def zero() -> bool:
            sv = serve(c)
            if "replicas" in sv and "RUNNING" not in sv["replicas"].values() and "d_zero_s" not in answer:
                answer["d_zero_s"] = since(t1)
                stages["zero_replicas"] = counts(c, cl)
            return "d_zero_s" in answer and not m4.get(c, "pods", f"--selector={WORKER}")["items"]

        m4.wait(c, zero, 900, "the worker deleted at zero", every=5)
        answer["d_worker_deleted_s"] = since(t1)
        stages["worker_deleted"] = counts(c, cl)

        # (f): at zero, then a POST that wakes it (client timeout 600 s), sampling the cluster's counts meanwhile
        doc = m4.get(c, "rayservice", NAME)
        at_zero: dict = {
            "ready": {k: m4.condition(doc, "Ready").get(k) for k in ("status", "reason", "message")},
            "endpoints": endpoints(c),
        }
        waking: list[dict] = []
        ready: set = set()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            woke = pool.submit(first_2xx, c)
            while not woke.done():
                now = counts(c, cl)
                if not waking or waking[-1] != now:
                    waking.append(now)
                ready.add(m4.condition(m4.get(c, "rayservice", NAME), "Ready").get("status"))
                time.sleep(2)
        at_zero |= {"post": woke.result(), "counts_while_waking": waking, "ready_while_waking": sorted(ready, key=str)}
        answer["f_at_zero"] = at_zero
        stages["woken"] = counts(c, cl)
    finally:
        if head := hold["head"]:
            answer["b_token_test_exit"] = {
                x: run(c, head, x, "test", "-e", f"{TOKEN_DIR}/token").returncode for x in ("ray-head", "autoscaler")
            }
        log = m4.kube(c, "logs", head, "--container=autoscaler", check=False).splitlines() if head else []
        answer["b_autoscaler_log"] = {
            "lines": len(log),
            "denied": [ln[:300] for ln in log if DENIED.search(ln)][:5],
            "actions": [ln[:300] for ln in log if ACTED.search(ln)][:6],
        }
        record("B1", answer)
    token = answer["b_token_test_exit"]
    assert token["ray-head"] != 0 and token["autoscaler"] == 0 and not answer["b_autoscaler_log"]["denied"]
    assert answer["f_at_zero"]["post"]["first_2xx_s"] is not None


@only_170
def test_b2_a_code_edit_in_place(spike_ns):
    c = spike_ns
    cl = serving(c)[0] or ""
    answer: dict = {"a_before": {"cluster": cl, "uid": clusters(c)[cl]["metadata"]["uid"]}}
    initial = set(serve(c).get("replicas") or {})
    known: set = set(initial)
    head, worker = node(c, "head"), node(c, "worker")
    found: dict = {}
    failures: dict = {}
    timeline: list[dict] = []
    t0 = apply(c, files=V2, bundle="2")

    def step() -> bool:
        nonlocal worker
        st = m4.get(c, "rayservice", NAME).get("status") or {}
        app = ((st.get("activeServiceStatus") or {}).get("applicationStatuses") or {}).get("app") or {}
        dep = (app.get("serveDeploymentStatuses") or {}).get("App") or {}
        for s, m in ((app.get("status"), app.get("message")), (dep.get("status"), dep.get("message"))):
            if s in {"DEPLOY_FAILED", "UNHEALTHY"}:
                failures.setdefault(f"{s}: {(m or '')[:300]}", since(t0))
        if pending := (st.get("pendingServiceStatus") or {}).get("rayClusterName"):
            found.setdefault("pending_seen", pending)
        worker = worker or node(c, "worker")
        sv, reply = serve(c), post(c)
        running = {r for r, s in (sv.get("replicas") or {}).items() if s == "RUNNING"}
        row = {
            "app": app.get("status"),
            "deployment": dep.get("status"),
            "replicas": sv.get("replicas"),
            "moq": sv.get("moq"),
            "head": mounted(c, head, "ray-head"),
            "worker": mounted(c, worker, "ray-worker"),
            "reply": reply["v"] or reply["status"],
        }
        t = since(t0)
        found["samples"] = found.get("samples", 0) + 1
        if not timeline or {k: v for k, v in timeline[-1].items() if k != "t"} != row:
            timeline.append({"t": t, **row})
        if "second_apply_s" not in found:
            known.update(sv.get("replicas") or {})
            if running - initial and "b_restart_s" not in found:
                found.update(b_restart_s=t, i_moq_after_restart=sv.get("moq"))
            if "b_restart_s" in found and reply["v"] and "c_served_after_restart" not in found:
                found["c_served_after_restart"] = reply["v"]
            for side in ("head", "worker"):
                if row[side] == "v2":
                    found.setdefault(f"d_{side}_v2_s", t)
            if "d_head_v2_s" in found and "d_worker_v2_s" in found:
                apply(c, bundle="3")
                found["second_apply_s"] = since(t0)
            return False
        if running - known and "e_second_restart_s" not in found:
            found.update(e_second_restart_s=t, i_moq_after_second_restart=sv.get("moq"))
        if "e_second_restart_s" in found and reply["v"]:
            found["e_served_after_second_restart"] = reply["v"]
            return True
        return False

    try:
        m4.wait(c, step, 900, "B2's in-place edit served v2", every=0.5)
    finally:
        cl = serving(c)[0]
        answer |= {
            **found,
            "a_after": {"cluster": cl, "uid": (clusters(c).get(cl or "") or {}).get("metadata", {}).get("uid")},
            "sample_period_s": round(since(t0) / max(found.get("samples", 1), 1), 1),
            "h_failures": failures,
            "timeline": timeline,
        }
        record("B2", answer)

    # (f): a new file changes the volume's items, so the pod templates: a NewCluster upgrade
    answer["f_new_file"] = upgrade(c, files={**V2, "extra.py": "X = 1\n"})
    record("B2", answer)
    # (g): tolerations alone are muted in KubeRay's hash; the placement annotation carries them into it
    alone = upgrade(c, budget=60, tolerations=TOLERATIONS)
    live_worker = clusters(c)[serving(c)[0] or ""]["spec"]["workerGroupSpecs"][0]["template"]["spec"]
    alone["active_worker_tolerations"] = live_worker.get("tolerations")
    placement = ids.content_hash(
        {"tolerations": TOLERATIONS, "priorityClassName": None, "minReplicas": 0, "maxReplicas": 1}
    )
    answer["g_tolerations"] = {"without_annotation": alone, "with_annotation": upgrade(c, placement=placement)}
    record("B2", answer)
    assert answer["a_before"]["uid"] == answer["a_after"]["uid"]
    assert "switch_s" in answer["f_new_file"] and "switch_s" in answer["g_tolerations"]["with_annotation"]


def replica_output(c: kh.Cluster) -> dict:
    """A call (it wakes a worker at zero), then where predict's print and its JSON stderr line show: the worker's
    container log, Ray's log files, and ruling 32's `tail -c 1M` of the replica logs."""
    reply = first_2xx(c)
    worker = node(c, "worker") or ""
    start = time.monotonic()  # the worker's readiness after the wake, within the replica's 60 s before zero
    while (ok := m4.condition(m4.get(c, "pod", worker), "Ready").get("status") == "True") is False and since(
        start
    ) < 90:
        time.sleep(2)
    probes = [
        e for e in m4.get(c, "events")["items"] if e["involvedObject"]["name"] == worker and e["reason"] == "Unhealthy"
    ]
    log = m4.kube(c, "logs", worker, "--container=ray-worker", check=False).splitlines()
    marked = [ln[:300] for ln in log if MARKER in ln]
    # ruling 32's fallback read (tail -c 1M) of each file Ray writes a replica's output to: those with the marker,
    # their first marked line; and the Serve replica log's first lines, its format
    found = (
        run(
            c,
            worker,
            "ray-worker",
            "sh",
            "-c",
            f"cd {LOGS} && for f in worker-*.out worker-*.err "
            f'serve/replica_*.log; do n=$(tail -c 1M "$f" | grep -c {MARKER}); [ "$n" -gt 0 ] && echo "$f|$n|'
            f'$(tail -c 1M "$f" | grep -m1 {MARKER})"; done; for f in serve/replica_*.log; do head -2 "$f" | '
            'sed "s#^#FORMAT|$f|#"; done',
        )
        .stdout.decode()
        .splitlines()
    )
    files = {
        f: {"tail_1m_marker_lines": int(n), "line": line[:300]}
        for f, n, line in (ln.split("|", 2) for ln in found if not ln.startswith("FORMAT|"))
    }
    return {
        "reply_first_2xx_s": reply["first_2xx_s"],
        "container_log_lines": len(log),
        "container_log": {
            "print": any(JSON_LINE not in ln for ln in marked),
            "json_stderr": any(JSON_LINE in ln for ln in marked),
            "lines": marked[:4],
        },
        "files_with_marker": files,
        "serve_log_files": serve(c).get("log_files"),
        "ruling_32_replica_log_read_shows_marker": any(f.startswith("serve/") for f in files),
        "replica_log_format": [ln.split("|", 2)[2][:300] for ln in found if ln.startswith("FORMAT|")],
        "worker_ready_after_2xx_s": since(start) if ok else None,
        "probe_failures": sum(e.get("count") or 1 for e in probes),
        "probe_failure_last_lines": sorted({e["message"].strip().splitlines()[-1][:200] for e in probes}),
    }


@only_170
def test_b3_logs(spike_ns):
    c = spike_ns
    answer: dict = {"default": replica_output(c)}
    record("B3", answer)
    moved = upgrade(c, env=STDERR)  # an env in the pod templates: a NewCluster upgrade
    answer["with_env"] = {"upgrade": moved}
    if "switch_s" not in moved:  # the env broke the new cluster: back to the old shape for B4 and B5
        answer["with_env"]["reverted"] = upgrade(c, env=[])
    else:
        cl, head = serving(c)[0], node(c, "head") or ""
        answer["with_env"] |= replica_output(c)
        pods = live(c, f"ray.io/cluster={cl}")
        answer["with_env"] |= {
            "restarts": {
                p["metadata"]["labels"][RAY]: {
                    s["name"]: s["restartCount"] for s in p["status"].get("containerStatuses") or []
                }
                for p in pods
            },
            "dashboard_api_version_http": run(
                c,
                head,
                "ray-head",
                "curl",
                "-s",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "--max-time",
                "5",
                "http://localhost:8265/api/version",
            ).stdout.decode(),
            "head_container_log_lines": len(m4.kube(c, "logs", head, "--container=ray-head", check=False).splitlines()),
        }
    record("B3", answer)
    assert "switch_s" in moved


@only_170
def test_b4_the_aws_cli_in_ray_cpu(spike_ns):
    c = spike_ns
    head = node(c, "head") or ""
    which = run(c, head, "ray-head", "sh", "-c", "command -v aws").stdout.decode().strip()
    version = run(c, head, "ray-head", "sh", "-c", "aws --version 2>&1").stdout.decode().strip()
    module = run(c, head, "ray-head", "sh", "-c", "python -m awscli --version 2>&1").stdout.decode().strip()
    aws = ["aws"] if which else ["python", "-m", "awscli"]
    # no credentials, IMDS off, and no egress at all: it stops at credential resolution, and nothing can reach AWS
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": f"{NAME}-aws", "labels": {"gpubox-spike": "aws"}},
        "spec": {
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "initContainers": [
                {
                    "name": "gpubox-weights",
                    "image": m4.IMAGE,
                    "securityContext": m4.HARDENED,
                    "command": [
                        *aws,
                        "s3",
                        "cp",
                        "--recursive",
                        "--only-show-errors",
                        "--no-progress",
                        "s3://gpubox-spike-nonexistent-000000000000/x/",
                        "/gpubox/model",
                    ],
                    "env": [{"name": "AWS_EC2_METADATA_DISABLED", "value": "true"}],
                    "terminationMessagePolicy": "FallbackToLogsOnError",
                    "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "512Mi"}},
                    "volumeMounts": [{"name": "model", "mountPath": "/gpubox/model"}],
                }
            ],
            "containers": [
                {
                    "name": "main",
                    "image": m4.IMAGE,
                    "command": ["true"],
                    "securityContext": m4.HARDENED,
                    "resources": {"requests": {"cpu": "50m", "memory": "64Mi"}},
                }
            ],
            "volumes": [{"name": "model", "emptyDir": {}}],
        },
    }
    deny = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": f"{NAME}-aws"},
        "spec": {"podSelector": {"matchLabels": {"gpubox-spike": "aws"}}, "policyTypes": ["Egress"]},
    }
    m4.kube(
        c,
        "create",
        "--filename=-",
        input=json.dumps({"apiVersion": "v1", "kind": "List", "items": [deny, pod]}).encode(),
    )

    def terminated() -> dict:
        s = (m4.get(c, "pod", f"{NAME}-aws")["status"].get("initContainerStatuses") or [{}])[0]
        return (s.get("state") or {}).get("terminated") or {}

    t0 = time.monotonic()
    try:
        term = m4.wait(c, terminated, 300, "the aws init container terminated", every=1)
        assert isinstance(term, dict)
    finally:
        m4.kube(c, "delete", "pod", f"{NAME}-aws", "--wait=false")
        m4.kube(c, "delete", "networkpolicy", f"{NAME}-aws", "--wait=false")
    message = re.sub(r"\x1b\[[0-9;]*m", "", term.get("message") or "").strip().splitlines()
    record(
        "B4",
        {
            "which_aws": which,
            "aws_version": version,
            "python_m_awscli_version": module,
            "command": aws,
            "exit_code": term.get("exitCode"),
            "reason": term.get("reason"),
            "message": message[-5:],
            "container_s": (m4.stamp(term["finishedAt"]) - m4.stamp(term["startedAt"])).total_seconds(),
            "observed_s": since(t0),
        },
    )
    assert term.get("exitCode") not in {None, 0}


def test_b5_stop_by_delete(spike_ns):
    c = spike_ns
    uid = m4.get(c, "rayservice", NAME)["metadata"]["uid"]
    rv = m4.get(c, "configmap", f"{NAME}-code")["metadata"]["resourceVersion"]
    seen: dict = {}
    t0 = time.monotonic()
    m4.kube(c, "delete", "rayservice", NAME, "--wait=false")

    def gone() -> bool:
        if (
            "not_found_s" not in seen
            and not m4.kube(c, "get", "rayservice", NAME, "--ignore-not-found=true", "--output=name").strip()
        ):
            seen["not_found_s"] = since(t0)
        if "clusters_gone_s" not in seen and not clusters(c):
            seen["clusters_gone_s"] = since(t0)
        return "not_found_s" in seen and not m4.get(c, "pods", f"--selector={RAY}")["items"]

    m4.wait(c, gone, 600, "the RayService and its pods gone", every=1)
    seen["no_pods_s"] = since(t0)
    t1 = apply(c, round_trip=True)
    m4.wait(c, lambda: m4.ready(c), 1800, "the RayService Ready again", every=2)
    seen["ready_after_apply_s"] = since(t1)
    # the product's apply (server-side, never forced), dry run, of a changed worker group: with ROUND_TRIP rendered,
    # KubeRay's finalizer Update leaves workerGroupSpecs as applied, so nothing else owns it
    held = m4.get(c, "rayservice", NAME)
    body = objects()
    group = body["items"][1]["spec"]["rayClusterConfig"]["workerGroupSpecs"]
    group[0]["template"]["spec"]["tolerations"] = TOLERATIONS
    probe = kh.kubectl(
        c,
        "apply",
        "--server-side=true",
        "--field-manager=gpubox-spike",
        "--dry-run=server",
        "--filename=-",
        namespace=NS,
        input=json.dumps(body).encode(),
        check=False,
    )
    seen["round_trip"] = {
        "finalizers": held["metadata"].get("finalizers"),
        "worker_groups_live_vs_manifest": differ(
            held["spec"]["rayClusterConfig"]["workerGroupSpecs"],
            objects()["items"][1]["spec"]["rayClusterConfig"]["workerGroupSpecs"],
        ),
        "changed_group_dry_run_exit": probe.returncode,
        "stderr": probe.stderr.decode(errors="replace").strip()[:300],
    }
    new = m4.get(c, "rayservice", NAME)["metadata"]["uid"]
    after = m4.get(c, "configmap", f"{NAME}-code")["metadata"]["resourceVersion"]
    record("B5", {**seen, "new_uid": new != uid, "configmap_resource_version_unchanged": after == rv})
    assert new != uid and after == rv
