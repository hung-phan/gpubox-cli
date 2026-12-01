"""The pre-M4 k3d spike (M4 plan Task 1, Step 6): hand-written manifests on the local k3d cluster with the real KubeRay
operator answer S1-S9, the facts rulings 2, 5, 15, 16 and 17 rest on. Each test writes its answer into
docs/spikes/m4/k3d.json (no account ID, no token); docs/spikes/m4/k3d-results.md reads them.

One RayService serves the questions S1-S8 (a module fixture: a deploy takes minutes), in `gpubox-test` made and deleted
by the harness's own create_namespace and delete_namespace; S9 runs first, on k3d_ns. Run with
`GPUBOX_SPIKE=1 make test-k3d`."""

from __future__ import annotations

import contextlib
import json
import re
import select
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from gpubox.engines import images
from tests.harness import kube_harness as kh, testenv

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(testenv.get("GPUBOX_SPIKE") != "1", reason="the M4 k3d spike runs only with GPUBOX_SPIKE=1"),
]

EVIDENCE = Path(__file__).resolve().parents[3] / "docs/spikes/m4/k3d.json"
NS = kh.NAMESPACE
NAME = "spike"
IMAGE = images.engine("ray-cpu").uri
RAY_VERSION = "2.59.0"
APP, WEIGHTS = "/gpubox/app", "/gpubox/weights"
TINY = ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535")  # a test fixture model
FILES = ("config.json", "vocab.txt")
BUNDLE = {"gpubox/bundle": "spike-1"}
HARDENED = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
HF_ENV = [
    {"name": n, "value": "1"}
    for n in ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_PROGRESS_BARS")
]
# KubeRay's own BasePythonHealthCommand (utils/constant.go:343 at v1.7.1), for the two URLs ruling 5 names
PYTHON_PROBE = "python -c \"import urllib.request; r=urllib.request.urlopen('{}', timeout=2); exit(0 if b'success' in r.read() else 1)\""
READINESS = {
    "exec": {
        "command": [
            "bash",
            "-c",
            " && ".join(
                PYTHON_PROBE.format(u)
                for u in ("http://localhost:52365/api/healthz", "http://localhost:8000/-/healthz")
            ),
        ]
    },
    "initialDelaySeconds": 10,
    "timeoutSeconds": 2,
    "periodSeconds": 5,
    "successThreshold": 1,
    "failureThreshold": 1,
}  # KubeRay's numbers for a RayService worker (pod.go:822-845)
DEPLOYMENT = """from gpubox_serve.x import VERSION
from ray import serve
from starlette.requests import Request


@serve.deployment(ray_actor_options={"num_cpus": 1})
class Echo:
    async def __call__(self, request: Request) -> dict:
        return {"echo": (await request.body()).decode(), "version": VERSION}


app = Echo.bind()
"""
SS = shutil.which("ss") or "ss"
STUCK = {"CrashLoopBackOff", "ImagePullBackOff"}  # a pod that only retries: the wait for Ready stops at once
SERVE_CONFIG = "applications:\n  - name: app\n    route_prefix: /\n    import_path: deployment:app\n"


def record(key: str, answer: dict) -> None:
    doc = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {}
    doc[key] = answer
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def code(version: str = "v1") -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": f"{NAME}-code", "annotations": BUNDLE},
        "data": {"config.yaml": SERVE_CONFIG, "deployment.py": DEPLOYMENT, "x.py": f'VERSION = "{version}"\n'},
    }


CODE_VOLUME = {
    "name": "code",
    "configMap": {
        "name": f"{NAME}-code",
        "items": [
            {"key": "config.yaml", "path": "config.yaml"},
            {"key": "deployment.py", "path": "deployment.py", "mode": 0o755},
            {"key": "x.py", "path": "gpubox_serve/x.py"},
        ],
    },
}


def fetch(files: tuple[str, ...]) -> dict:
    """Ruling 15's init container: huggingface_hub's own CLI on the same image, no token, into an emptyDir."""
    return {
        "name": "gpubox-weights",
        "image": IMAGE,
        "env": HF_ENV,
        "securityContext": HARDENED,
        "command": ["hf", "download", TINY[0], *files, "--revision", TINY[1], "--local-dir", WEIGHTS],
        "terminationMessagePolicy": "FallbackToLogsOnError",
        "resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "512Mi"}},
        "volumeMounts": [{"name": "weights", "mountPath": WEIGHTS}],
    }


def template(role: str, cpu: str, memory: str, *, probe: bool = False, weights: bool = False) -> dict:
    ray: dict = {
        "name": f"ray-{role}",
        "image": IMAGE,
        "env": [{"name": "PYTHONPATH", "value": APP}],
        "securityContext": HARDENED,
        "resources": {"requests": {"cpu": cpu, "memory": memory}, "limits": {"memory": memory}},
        "volumeMounts": [{"name": "code", "mountPath": APP, "readOnly": True}],
    }
    spec: dict = {"automountServiceAccountToken": False, "containers": [ray], "volumes": [CODE_VOLUME]}
    if probe:
        ray["readinessProbe"] = READINESS
    if weights:
        ray["volumeMounts"].append({"name": "weights", "mountPath": WEIGHTS, "readOnly": True})
        spec["volumes"] = [CODE_VOLUME, {"name": "weights", "emptyDir": {}}]
        spec["initContainers"] = [fetch(FILES)]
    return {"metadata": {"annotations": BUNDLE}, "spec": spec}


def rayservice() -> dict:
    """Head on CPU with no replicas (ruling 16's sizes), one CPU worker with gpubox's probe and weights fetch, and
    one bare worker (num-cpus 0: no replica lands there) that shows the probes KubeRay renders itself."""
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayService",
        "metadata": {"name": NAME},
        "spec": {
            "upgradeStrategy": {"type": "NewCluster"},
            "serveConfigV2": SERVE_CONFIG,
            "rayClusterConfig": {
                "rayVersion": RAY_VERSION,
                "headGroupSpec": {
                    "rayStartParams": {"num-cpus": "0", "num-gpus": "0"},
                    "template": template("head", "1", "4Gi"),
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "cpu",
                        "replicas": 1,
                        "minReplicas": 1,
                        "maxReplicas": 1,
                        "rayStartParams": {},
                        "template": template("worker", "2", "8Gi", probe=True, weights=True),
                    },
                    {
                        "groupName": "plain",
                        "replicas": 1,
                        "minReplicas": 1,
                        "maxReplicas": 1,
                        "rayStartParams": {"num-cpus": "0"},
                        "template": template("worker", "500m", "2Gi"),
                    },
                ],
            },
        },
    }


def kube(c: kh.Cluster, *args: str, input: bytes | None = None, check: bool = True) -> str:  # noqa: A002  kubectl's
    return kh.kubectl(c, *args, namespace=NS, input=input, check=check).stdout.decode()


def get(c: kh.Cluster, *args: str) -> dict:
    return json.loads(kube(c, "get", *args, "--output=json"))


def pod(c: kh.Cluster, selector: str) -> dict:
    items = get(c, "pods", f"--selector={selector}")["items"]
    assert len(items) == 1, f"{selector}: {[p['metadata']['name'] for p in items]}"
    return items[0]


HEAD, CPU, PLAIN = "ray.io/node-type=head", "ray.io/group=cpu", "ray.io/group=plain"


def sh(c: kh.Cluster, selector: str, script: str) -> str:
    p = pod(c, selector)
    return kube(
        c,
        "exec",
        p["metadata"]["name"],
        f"--container={p['spec']['containers'][0]['name']}",
        "--",
        "bash",
        "-c",
        script,
    )


def condition(doc: dict, kind: str) -> dict:
    return next((x for x in (doc.get("status") or {}).get("conditions") or [] if x["type"] == kind), {})


def statuses(p: dict) -> list[dict]:
    return (p["status"].get("initContainerStatuses") or []) + (p["status"].get("containerStatuses") or [])


def diagnose(c: kh.Cluster) -> str:
    """The pods' phases and container states, and the last warning events: what a wait that timed out names."""
    lines = []
    for p in get(c, "pods")["items"]:
        states = [(s["name"], s.get("state"), s.get("lastState")) for s in statuses(p)]
        lines.append(f"{p['metadata']['name']} {p['status'].get('phase')} {states}")
    events = [e for e in get(c, "events")["items"] if e.get("type") == "Warning"][-8:]
    lines += [f"{e['involvedObject']['name']}: {e['reason']}: {e['message'][:300]}" for e in events]
    return "\n".join(lines)


def wait(c: kh.Cluster, done: Callable[[], object], seconds: float, what: str, every: float = 5) -> object:
    end = time.monotonic() + seconds
    while not (got := done()):
        if time.monotonic() > end:
            pytest.fail(f"{what}: not after {seconds} s\n{diagnose(c)}")
        time.sleep(every)
    return got


def ready(c: kh.Cluster) -> bool:
    """The RayService's Ready condition; a pod stuck retrying fails the wait at once, naming it."""
    stuck = [
        f"{p['metadata']['name']}/{s['name']}: {w}"
        for p in get(c, "pods")["items"]
        for s in statuses(p)
        if (w := ((s.get("state") or {}).get("waiting") or {}).get("reason")) in STUCK
    ]
    if stuck:
        pytest.fail(f"stuck: {stuck}\n{diagnose(c)}")
    return condition(get(c, "rayservice", NAME), "Ready").get("status") == "True"


@contextlib.contextmanager
def forward(c: kh.Cluster) -> Generator[tuple[int, str]]:
    """`kubectl port-forward --address 127.0.0.1` of the Serve Service's port: (the local port, kubectl's line)."""
    argv = kh.kubectl_argv(c, "port-forward", "--address=127.0.0.1", f"svc/{NAME}-serve-svc", ":8000", namespace=NS)
    child = subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=kh.child_env(c.kubeconfig.parent)
    )
    try:
        assert child.stdout is not None
        ready, _, _ = select.select([child.stdout], [], [], 30)
        line = child.stdout.readline().decode().strip() if ready else ""
        m = re.fullmatch(r"Forwarding from 127\.0\.0\.1:(\d+) -> 8000", line)
        if m is None:
            child.terminate()
            raise RuntimeError(f"port-forward: {line!r} {child.communicate(timeout=10)[1].decode()[-500:]}")
        yield int(m.group(1)), line
    finally:
        child.terminate()
        child.wait(timeout=10)


def call(port: int, body: bytes = b"hello") -> dict:
    with httpx.Client(trust_env=False, timeout=10) as client:  # never a proxy from the environment for 127.0.0.1
        r = client.post(f"http://127.0.0.1:{port}/", content=body)
    r.raise_for_status()
    return r.json()


def first_call_seconds(c: kh.Cluster) -> float:
    """Seconds until a call through a fresh port-forward first answers (right after Ready)."""
    start = time.monotonic()
    while True:
        try:
            with forward(c) as (port, _):
                call(port)
            return round(time.monotonic() - start, 1)
        except (RuntimeError, httpx.HTTPError):
            if time.monotonic() - start > 300:
                raise
            time.sleep(1)


@pytest.fixture(scope="module")
def deployed(k3d_cluster):
    """The spike's RayService, Ready, in a fresh `gpubox-test` (deleted after the module, UID and labels checked)."""
    c, run = k3d_cluster, kh.new_run()
    uid = kh.create_namespace(c, run)
    try:
        start = time.monotonic()
        for doc in (code(), rayservice()):
            kube(c, "create", "--filename=-", input=json.dumps(doc).encode())
        wait(c, lambda: ready(c), 1800, "the RayService Ready", every=2)
        ready_s, ready_at = round(time.monotonic() - start, 1), time.monotonic()
        forward_s = first_call_seconds(c)
        # the head's own Serve proxy makes the RayService Ready before the worker's first readiness probe has run
        wait(c, lambda: condition(pod(c, CPU), "Ready").get("status") == "True", 300, "the CPU worker Ready", every=1)
        yield {
            "cluster": c,
            "apply_to_ready_s": ready_s,
            "forward_after_ready_s": forward_s,
            "worker_ready_after_ready_s": round(time.monotonic() - ready_at, 1),
        }
    finally:
        kh.delete_namespace(c, uid, run)


def test_s9_the_namespace_delete_carries_a_uid_precondition_and_a_leftover_is_refused_then_reaped(k3d_ns):
    c, run = k3d_ns
    uid = (kh.namespace_doc(c) or {})["metadata"]["uid"]
    wrong = kh.delete_if_uid(c, "00000000-0000-0000-0000-000000000000", check=False)
    survived = (kh.namespace_doc(c) or {}).get("status", {}).get("phase")
    with pytest.raises(kh.Refused, match="--reap-leftover"):  # another run of the harness finds it a leftover
        kh.create_namespace(c, kh.new_run())
    with pytest.raises(kh.Refused):  # and another run's delete leaves it alone
        kh.delete_namespace(c, uid, kh.new_run())
    start = time.monotonic()
    assert kh.main(["--reap-leftover", run]) == 0  # the reap: delete_namespace with the run's own labels and UID
    assert kh.namespace_doc(c) is None
    record(
        "S9",
        {
            "wrong_uid_exit": wrong.returncode,
            "wrong_uid_error": wrong.stderr.decode().strip()[-300:],
            "phase_after_wrong_uid": survived,
            "raw_delete_takes_a_body": wrong.returncode != 0 and survived == "Active",
            "reap_seconds": round(time.monotonic() - start, 1),
        },
    )
    assert wrong.returncode != 0 and survived == "Active"


def test_kuberay_install(k3d_cluster):
    c = k3d_cluster
    dep = json.loads(
        kh.kubectl(
            c,
            "get",
            "deployment",
            "kuberay-operator",
            "--output=json",
            namespace=kh.OPERATOR_NAMESPACE_K3D,
            operator=True,
        ).stdout
    )
    ray = dep["spec"]["template"]["spec"]["containers"][0]
    gates = next((a.split("=", 1)[1] for a in ray.get("args", []) if a.startswith("--feature-gates=")), "")
    record(
        "kuberay",
        {
            "chart_version": kh.KUBERAY_VERSION,
            "operator_image": ray["image"],
            "feature_gates": gates,
            "set_keys": "none: the 1.7.0 chart's default featureGates enable RayServiceIncrementalUpgrade "
            "(featureGates[3]); --set featureGates[3].enabled=true replaces the whole list and "
            "helm template fails (nil pointer in templates/role.yaml)",
            "k3s_image": kh.K3S_IMAGE,
        },
    )
    assert "RayServiceIncrementalUpgrade=true" in gates or kh.KUBERAY_VERSION != "1.7.0"


def test_s1_kuberays_generated_ray_start_runs_on_the_dlc(deployed):
    c = deployed["cluster"]
    head = pod(c, HEAD)
    ray = head["spec"]["containers"][0]
    tools = sh(
        c,
        HEAD,
        'for t in wget curl bash python ray hf; do echo "$t=$(command -v $t)"; done; id -u; id -un; '
        "python -c 'import boto3, smart_open, smart_open.s3; print(boto3.__version__, "
        "smart_open.__version__)' 2>&1 | tail -1",
    )
    lines = tools.strip().splitlines()
    found = dict(line.split("=", 1) for line in lines[:6])
    pods = {s: condition(pod(c, s), "Ready").get("status") for s in (HEAD, CPU, PLAIN)}
    record(
        "S1",
        {
            "command": ray.get("command"),
            "args": ray.get("args"),
            "on_path": found,
            "uid": lines[6],
            "user": lines[7],
            "boto3_smart_open": lines[8],
            "pods_ready": pods,
        },
    )
    assert pods[HEAD] == "True" and "ray start" in ray["args"][0]


def test_s2_the_pull_by_digest_through_registries_yaml(deployed):
    c = deployed["cluster"]
    pulled = [e["message"] for e in get(c, "events")["items"] if e["reason"] == "Pulled" and IMAGE in e["message"]]
    took = [m for m in pulled if "Successfully pulled" in m]
    assert took, pulled
    m = re.search(r" in ([0-9hms.]+) \(.*Image size: (\d+) bytes", took[0])
    assert m is not None, took[0]
    seconds = sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"([0-9.]+)([hms])", m.group(1)))
    record(
        "S2",
        {
            "digest": IMAGE.split("@", 1)[1],
            "pull_seconds": round(seconds, 1),
            "image_bytes": int(m.group(2)),
            "other_pulls": [p.split('" ', 1)[-1] for p in pulled if p not in took],
            "k3s_image": kh.K3S_IMAGE,
        },
    )


def test_s3_the_app_imports_from_the_code_configmap_through_pythonpath(deployed):
    c = deployed["cluster"]
    out = sh(
        c,
        CPU,
        f"python -c 'import gpubox_serve.x as x; print(x.VERSION)'; stat -L -c '%n %a' {APP}/config.yaml "
        f"{APP}/deployment.py {APP}/gpubox_serve/x.py; test -x {APP}/deployment.py && echo executable || echo plain",
    )
    with forward(c) as (port, _):
        reply = call(port, b"s3")
    serve = get(c, "rayservice", NAME)["spec"]["serveConfigV2"]
    record(
        "S3", {"exec": out.strip().splitlines(), "reply": reply, "working_dir_in_serve_config": "working_dir" in serve}
    )
    assert reply == {"echo": "s3", "version": "v1"} and "executable" in out


def probe(p: dict | None) -> object:
    if not p:
        return None
    if "httpGet" in p:
        return f"httpGet :{p['httpGet']['port']}{p['httpGet']['path']}"
    return {"exec": p["exec"]["command"], "timeout": p.get("timeoutSeconds"), "failure": p.get("failureThreshold")}


TIMER = """import json, subprocess, sys, time
for name, cmd in json.load(sys.stdin).items():
    for _ in range(5):
        t = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, timeout=30)
        print(name, r.returncode, round(time.monotonic() - t, 3), r.stdout[-80:], r.stderr[-200:])
"""


def stamp(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def unhealthy(c: kh.Cluster, name: str) -> list[str]:
    return sorted(
        {
            e["message"][:400]
            for e in get(c, "events")["items"]
            if e["involvedObject"]["name"] == name and e["reason"] == "Unhealthy"
        }
    )[:5]


def test_s4_the_probes_the_operator_renders_and_gpuboxs_own(deployed):
    c = deployed["cluster"]
    seen: dict = {}
    for name, sel in (("head", HEAD), ("cpu_worker", CPU), ("plain_worker", PLAIN)):
        p = pod(c, sel)
        ray = p["spec"]["containers"][0]
        seen[name] = {
            "readiness": probe(ray.get("readinessProbe")),
            "liveness": probe(ray.get("livenessProbe")),
            "ready": condition(p, "Ready").get("status"),
            "securityContext": ray.get("securityContext"),
        }
    cpu = pod(c, CPU)
    worker = cpu["metadata"]["name"]
    started = cpu["status"]["containerStatuses"][0]["state"]["running"]["startedAt"]
    seen["cpu_worker_started_to_ready_s"] = (
        stamp(condition(cpu, "Ready")["lastTransitionTime"]) - stamp(started)
    ).total_seconds()
    seen["cpu_worker_ready_after_rayservice_ready_s"] = deployed["worker_ready_after_ready_s"]
    seen["plain_worker_probe_failures"] = unhealthy(c, pod(c, PLAIN)["metadata"]["name"])
    seen["cpu_worker_probe_failures"] = unhealthy(c, worker)
    full = READINESS["exec"]["command"]
    alone = {
        u: ["python", "-c", PYTHON_PROBE.format(f"http://localhost:{u}")[11:-1]]
        for u in ("52365/api/healthz", "8000/-/healthz")
    }
    timed = kube(
        c,
        "exec",
        worker,
        "--container=ray-worker",
        "--stdin=true",
        "--",
        "python",
        "-c",
        TIMER,
        input=json.dumps({"probe": full, **alone}).encode(),
    )
    seen["cpu_worker_probe_runs"] = timed.strip().splitlines()
    record("S4", seen)
    assert pod(c, CPU)["spec"]["containers"][0]["readinessProbe"]["exec"] == READINESS["exec"]  # kept as gpubox set it
    assert seen["cpu_worker"]["ready"] == "True"


def test_s5_the_weights_fetch_init_container(deployed):
    c = deployed["cluster"]
    worker = pod(c, CPU)
    init = next(s for s in worker["status"]["initContainerStatuses"] if s["name"] == "gpubox-weights")
    files = sh(c, CPU, f"ls -A {WEIGHTS}").split()
    fail = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": f"{NAME}-fetch-fail"},
        "spec": {
            "automountServiceAccountToken": False,
            "restartPolicy": "Always",
            "initContainers": [fetch(("no-such-file.json",))],
            "containers": [
                {
                    "name": "main",
                    "image": IMAGE,
                    "command": ["sleep", "infinity"],
                    "securityContext": HARDENED,
                    "resources": {"requests": {"cpu": "50m", "memory": "64Mi"}},
                }
            ],
            "volumes": [{"name": "weights", "emptyDir": {}}],
        },
    }
    kube(c, "create", "--filename=-", input=json.dumps(fail).encode())

    def terminated() -> dict:
        s = (get(c, "pod", f"{NAME}-fetch-fail")["status"].get("initContainerStatuses") or [{}])[0]
        return (s.get("state") or {}).get("terminated") or (s.get("lastState") or {}).get("terminated") or {}

    term = wait(c, terminated, 300, "the failing fetch terminated")
    assert isinstance(term, dict)
    kube(c, "delete", "pod", f"{NAME}-fetch-fail", "--wait=false")
    message = re.sub(r"\x1b\[[0-9;]*m", "", term.get("message") or "").strip().splitlines()
    record(
        "S5",
        {
            "init_state": init.get("state"),
            "worker_sees": files,
            "fail_exit": term.get("exitCode"),
            "fail_reason": term.get("reason"),
            "fail_message_last_lines": message[-3:],
        },
    )
    assert set(FILES) <= set(files) and term.get("exitCode") not in {None, 0} and term.get("message")


def memory(c: kh.Cluster, selector: str) -> dict:
    current, peak = sh(c, selector, "cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.peak").split()
    return {"current_mib": int(current) // 2**20, "peak_mib": int(peak) // 2**20}


def test_s6_memory_ready_time_configmap_update_and_the_object_store(deployed):
    c = deployed["cluster"]
    idle = {"head": memory(c, HEAD), "cpu_worker": memory(c, CPU)}
    with forward(c) as (port, _):
        call(port, b"s6")
    after = {"head": memory(c, HEAD), "cpu_worker": memory(c, CPU)}
    top = kube(c, "top", "pod", "--containers=true", "--no-headers=true", check=False).strip().splitlines()
    shm: dict = {}
    for name, sel in (("head", HEAD), ("cpu_worker", CPU)):
        logs = kube(c, "logs", pod(c, sel)["metadata"]["name"], f"--container=ray-{name.split('_')[-1]}", check=False)
        shm[name] = [line.strip()[:300] for line in logs.splitlines() if "/dev/shm" in line][:3]  # noqa: S108  Ray's own log line names it
        shm[f"{name}_dev_shm"] = " ".join(sh(c, sel, "df -k /dev/shm | tail -1").split())
    kube(c, "patch", "configmap", f"{NAME}-code", "--type=merge", f"--patch={json.dumps({'data': code('v2')['data']})}")
    start = time.monotonic()
    wait(c, lambda: "v2" in sh(c, CPU, f"cat {APP}/gpubox_serve/x.py"), 300, "the ConfigMap update in the mount", 2)
    record(
        "S6",
        {
            "idle": idle,
            "after_one_call": after,
            "kubectl_top": [" ".join(t.split()) for t in top],
            "apply_to_ready_s": deployed["apply_to_ready_s"],
            "configmap_update_to_mount_s": round(time.monotonic() - start, 1),
            "object_store_log": shm,
        },
    )


def test_s7_port_forward_on_127_0_0_1_only(deployed):
    c = deployed["cluster"]
    with forward(c) as (port, line):
        listening = subprocess.run([SS, "-ltnH"], capture_output=True, text=True, check=True).stdout.splitlines()
        listeners = [ln.split()[3] for ln in listening if ln.split()[3].rsplit(":", 1)[-1] == str(port)]
        reply = call(port, b"s7")
    record(
        "S7",
        {
            "line": line.replace(str(port), "<port>"),
            "listeners": [x.replace(str(port), "<port>") for x in listeners],
            "forward_after_ready_s": deployed["forward_after_ready_s"],
            "reply": reply,
        },
    )
    assert listeners and all(x.startswith("127.0.0.1:") for x in listeners)


def test_s8_only_cluster_ip_services(deployed):
    c = deployed["cluster"]
    services = {s["metadata"]["name"]: s["spec"]["type"] for s in get(c, "svc")["items"]}
    slices = get(c, "endpointslices", f"--selector=kubernetes.io/service-name={NAME}-serve-svc")["items"]
    group = {p["metadata"]["name"]: p["metadata"]["labels"].get("ray.io/group") for p in get(c, "pods")["items"]}
    backing = sorted(
        f"{group.get(e['targetRef']['name'])} ready={(e.get('conditions') or {}).get('ready')}"
        for sl in slices
        for e in sl.get("endpoints") or []
    )
    record("S8", {"services": services, "serve_svc_endpoints": backing})
    assert services and set(services.values()) == {"ClusterIP"}
