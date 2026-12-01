"""M4e Task 11, `make test-cluster`: one plain private EKS Auto Mode cluster made by `gpubox cluster create` (GPU
pools on, no cap; no HyperPod group, no EKS add-on), through the real CLI in `gpubox-test` only, as the confined
runner (the echo apps: the person, on the confined context, from the HOME that made the cluster),
each gated command approved on a pty. In order: the card, status and doctor; no EKS add-on gpubox made (GuardDuty's
own, if the account adds it, aside) but the CloudWatch add-on, ACTIVE and writing logs; the CPU rung (the echo app: plan, deploy, invoke on loopback; both pods
on gpubox's tainted on-demand `gpubox-cpu`), and a `spot = true` echo whose worker lands on `gpubox-cpu-mixed`; both
up at once (each its own RayService), both answering, and between them M4g's replicas (an echo with [scale]
preset auto, min 1, max 2: the head off the serve Service, a second worker on its own node under load, a head pod deleted under
that load with every call answered, then back to one worker), `gpubox cluster delete` refused cluster-in-use naming both,
then both down; an S3-mode CPU model whose head proves DNS (kubernetes.default and its own Service) and holds a
Pod Identity token, and whose worker reads the bucket through Pod Identity; the GPU rung on the gpubox-gpu pool (the
driver probe, the Ray CUDA app on an A100, its [eks] node_selector p4d.24xlarge); the plan's gpu-pool-excludes warning; nothing reachable from outside under
the NAT network (one NAT per AZ alone in its NAT-only subnet), the Auto Mode instances included; and, in the frame's
down, no NAT gateway or Elastic IP left after the delete. The frame's down runs `gpubox cluster delete`, then the reaper. Evidence goes to
docs/spikes/hp/frame.json ("auto_checks") through the conftest's refusing recorder."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from gpubox.engines import images
from gpubox.targets.cluster import spec
from gpubox.targets.eks import portforward, render
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.kube import Kube
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT
from tests.integration.hyperpod.conftest import policy_endpoints, record, why
from tests.integration.hyperpod.steps import (
    CUDA_PREDICT,
    DONE,
    DRIVER_MIN,
    HARDENED,
    _deploy,
    _down,
    _left,
    _plan,
    _rayservice,
)
from tests.integration.hyperpod.test_hp_cpu import (
    CHECK,
    LOAD_S3,
    assert_cloudwatch,
    cloudwatch_facts,
    codes,
    drop_association,
    init,
    namespace,
    not_ok,
    nothing_public,
    pod_identity,
    refresh,
)
from tests.integration.k3d.test_k3d_deploy import MODEL, PREDICT, get

pytestmark = pytest.mark.network

NS, CTX = kh.NAMESPACE, kh.CONFINED_CONTEXT
GPU = hf.AUTO_GPU
ON_GPU = {
    INSTANCE_LABEL: GPU,
    "topology.kubernetes.io/zone": hf.AUTO_GPU_ZONE,
}  # [eks] node_selector: Karpenter makes it
PROBE_S = 1800  # a new p4d node, then the CUDA image's pull through the endpoints
GCS_RECOVER_S = 300  # a head pod deleted under GCS FT: the new head rejoins its workers from the cache
# M4g's replicas: a second worker's node and image pull; then Serve's downscale_delay_s (600 s) and the autoscaler's 60 s
WAKE_S = 900  # a traffic wake at zero: a CPU node and the image pull
CLIENTS = 4  # calls in flight through one forward: the one replica's target (2) and more
BACKPRESSURE = "503 Request dropped due to backpressure"  # Serve's reply past max_queued_requests
SLOW_PREDICT = '    import time\n    time.sleep(1)\n    return {"payload": call.doc}'  # a call stays in flight 1 s
TRACE_S = 1800  # the agent's export, then Application Signals' listing: 15 min by AWS's troubleshooting page; cr try 2: X-Ray had the traces, the listing not at 15 min
GUARDDUTY = "aws-guardduty-agent"  # the account's GuardDuty adds it (research 2026-10-27 section 5): not gpubox's
DNS = """
import json, socket, sys
def dns(h):
    try:
        return bool(socket.getaddrinfo(h, 443))
    except OSError as e:
        return type(e).__name__
print(json.dumps({"kubernetes": dns("kubernetes.default.svc"), "own_service": dns(sys.argv[1])}))
"""


@pytest.fixture(scope="module")
def auto(auto_frame, tmp_path_factory):
    gen = namespace(
        auto_frame, tmp_path_factory.mktemp("auto"), 8 if auto_frame.gpu else 0
    )  # a p4d filled with 1-GPU copies (eks-fill)
    app = next(gen)
    try:
        yield app
    finally:
        record("auto_checks", app.found)
        gen.close()


@pytest.fixture(autouse=True)
def fresh_token(auto):
    refresh(auto)


def on_auto_nodes(app, dep: str) -> list[dict]:
    """Each of the deployment's pods' node labels that say where it runs: Auto Mode, which NodePool, spot or
    on-demand, and the node's architecture."""
    nodes = {n["metadata"]["name"]: n["metadata"]["labels"] for n in app.frame._kubectl("get", "nodes")["items"]}
    pods = app.frame._kubectl("get", "pods", f"--namespace={NS}", f"--selector=gpubox/deployment={dep}")["items"]
    return [
        {
            "role": p["metadata"]["labels"].get("ray.io/node-type"),
            "compute_type": nodes.get(p["spec"].get("nodeName"), {}).get("eks.amazonaws.com/compute-type"),
            "pool": nodes.get(p["spec"].get("nodeName"), {}).get(spec.NODEPOOL),
            "capacity": nodes.get(p["spec"].get("nodeName"), {}).get(spec.CAPACITY),
            "arch": nodes.get(p["spec"].get("nodeName"), {}).get("kubernetes.io/arch"),
        }
        for p in pods
    ]


def test_0_the_card_status_and_doctor(auto):
    f = auto.frame
    card = (f.work / "create.out").read_text(encoding="utf-8")
    for line in (
        spec.CARD_PRIVATE,
        spec.CARD_NAT_DATA,
        spec.CARD_POOLS,
        spec.CARD_SESSION,
        spec.CARD_FETCH_AUTO,
        spec.CARD_TIME,
        spec.CARD_FEE,
        spec.CARD_TRACING,
        f"bills until gpubox cluster delete -d {f.dep}",
        *([spec.CARD_GPU_POOLS] if f.gpu else []),  # a --no-gpu create makes no GPU pools (spec.card)
    ):
        assert line in card, line
    r = f.g.cli("status", "-d", str(f.dep), "--json", timeout=300)
    doc = json.loads(r.stdout)
    assert r.returncode == 0 and (doc["state"], doc["tunnel"]) == ("ready", "up") and "hyperpod" not in doc, doc
    assert doc["auto"]["pools"] == [spec.CPU_POOL, spec.CPU_MIXED, *(spec.GPU_POOLS if f.gpu else [])], doc["auto"]
    r = f.g.cli("doctor", "--context", f.out["EksArn"], "-n", NS, "--json", timeout=300)
    checks = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert r.returncode == 0, not_ok(checks)
    for name in ("tunnel", "cluster-tools"):
        assert checks[name]["status"] == "ok", f"{name}: {checks[name]}; {not_ok(checks)}"
    auto.found["product"] = {
        "status": doc["state"],
        "auto_instances": doc["auto"]["instances"],
        "doctor": {k: checks[k]["status"] for k in ("tunnel", "cluster-tools")},
    }


def test_0a_an_auto_mode_node_pulls_from_ecr_and_runs_the_operator(auto):
    """Spike try 2: an Auto Mode node timed out reaching the ECR endpoints (FrameSg admitted only itself; the nodes sit in
    EKS's cluster security group), and KubeRay's operator ran on a HyperPod node. Now: a pod on gpubox-cpu (its
    toleration) pulls the pinned ray-cpu image (through the NAT since the network change) and runs (its time recorded, and on failure its
    events), and the operator runs on an on-demand gpubox-cpu node (spec.KUBERAY_VALUES)."""
    from tests.spike import m4e_probe as mp

    f = auto.frame
    name = f"auto-pull-{auto.run}"
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "labels": {kh.OWNER_LABEL: kh.OWNER, kh.RUN_LABEL: auto.run}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "nodeSelector": {"kubernetes.io/arch": "amd64", spec.NODEPOOL: spec.CPU_POOL},
            "tolerations": [spec.pool_toleration("cpu")],
            "containers": [
                {
                    "name": "pull",
                    "image": images.in_region(images.engine("ray-cpu"), hf.REGION).uri,
                    "securityContext": HARDENED,
                    "command": ["python", "-c", "print('pulled')"],
                    "resources": {"requests": {"cpu": "100m", "memory": "256Mi"}},
                }
            ],
        },
    }
    kh.kubectl(auto.cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
    start = time.monotonic()
    try:
        while (phase := (got := get(auto.cluster, "pod", name)).get("status", {}).get("phase")) not in DONE:
            if time.monotonic() - start > 900:
                events = f._kubectl("get", "events", f"--namespace={NS}")["items"]
                auto.found["auto_pull_failed"] = mp.scrub(mp.pod_facts([got], events))
                pytest.fail(f"an Auto Mode pod didn't pull the ECR image in 15 min: {auto.found['auto_pull_failed']}")
            time.sleep(10)
    finally:
        kh.kubectl(
            auto.cluster,
            "delete",
            f"pod/{name}",
            "--ignore-not-found=true",
            "--wait=true",
            "--timeout=120s",
            namespace=NS,
        )
    auto.found["auto_pull_s"] = round(time.monotonic() - start, 1)
    assert phase == "Succeeded", got.get("status")
    nodes = {n["metadata"]["name"]: n["metadata"]["labels"] for n in f._kubectl("get", "nodes")["items"]}
    ops = f._kubectl("get", "pods", "--namespace=kuberay-system")["items"]
    on = [
        {
            k: nodes.get(p["spec"].get("nodeName"), {}).get(k)
            for k in ("eks.amazonaws.com/compute-type", spec.NODEPOOL, spec.CAPACITY)
        }
        for p in ops
    ]
    auto.found["kuberay_operator_on"] = on
    assert on and all(list(c.values()) == ["auto", spec.CPU_POOL, "on-demand"] for c in on), on


def test_1_no_eks_add_on_is_installed(auto):
    """The human's ruling: a plain Auto Mode cluster runs with none of vpc-cni, kube-proxy, coredns or the Pod Identity
    agent (the CloudWatch add-on alone, human 2026-10-27); the rungs below prove DNS, pod networking and Pod Identity
    work anyway."""
    addons = auto.frame.s.client("eks").list_addons(clusterName=auto.frame.name)["addons"]
    auto.found["addons"] = sorted(addons)
    assert [a for a in addons if a != GUARDDUTY] == [spec.CLOUDWATCH], addons
    # EKS's network-policy controller is on (spec.NETWORK_POLICY_CONFIGMAP): the namespace's policy has its endpoint
    pe = policy_endpoints(auto.frame)
    auto.found["policy_endpoints"] = pe
    assert pe and pe != "absent", pe


def test_1a_the_cloudwatch_addon_is_active_and_fluent_bit_writes(auto):
    """The CloudWatch add-on on a cluster with only the system pool and gpubox's tainted pools: ACTIVE, the
    application log group gets a stream within about 10 min (its agent's Pod Identity association is the stack's),
    the stack's retention holds, and every add-on pod runs: the DaemonSets on each node, the operator on gpubox-cpu."""
    auto.found["cloudwatch"] = found = cloudwatch_facts(auto.frame)
    assert_cloudwatch(found)
    assert {p[2] for p in found["pods"] if "controller-manager" in p[0]} <= {spec.CPU_POOL}, found


@contextlib.contextmanager
def as_person(auto):
    """gpubox as the person who made the cluster: their HOME (whose index `gpubox cluster delete` reads for
    cluster-in-use, and this process's state reads), on the confined context (KUBECONFIG, inherited)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HOME", str(auto.frame.g.home))
        yield SimpleNamespace(g=auto.frame.g, cluster=auto.cluster)


def _echo(auto, name: str, *, predict: str = BLANK_PREDICT, top: dict | None = None, **eks):
    """An echo app the person inits; yielded, then down on every exit path unless test_2c downed it."""
    with as_person(auto) as p:
        d, dep = init(
            p, name, "--blank", edit={"load": BLANK_LOAD, "predict": predict}, top=top, ship="configmap", **eks
        )
    app = SimpleNamespace(d=d, dep=dep, up=False)
    yield app
    if app.up:
        with as_person(auto) as p:
            rec = _down(p, d, dep)
        assert rec["leftovers"] == [] and _left(auto.cluster, dep) == [], rec


@pytest.fixture(scope="module")
def echo(auto):
    # wake = "traffic": test_2c's invoke comes after the idle window, and wakes it (m4g try 1: at zero, refused)
    yield from _echo(auto, "echo", top={"wake": "traffic", "wake_set": True})


@pytest.fixture(scope="module")
def spot(auto):
    yield from _echo(auto, "echo-spot", top={"wake": "traffic", "wake_set": True}, spot=True)


@pytest.fixture(scope="module")
def scaled(auto):
    """M4g: an echo whose call takes 1 s, one warm replica ([scale] min 1, so the head is off the serve Service)."""
    top = {"idle": "off", "preset": "auto", "scale_min": 1, "scale_max": 1}
    yield from _echo(auto, "echo-scale", predict=SLOW_PREDICT, top=top)


def test_2_the_cpu_rung_on_gpubox_cpu(auto, echo):
    with as_person(auto) as person:
        p = person.g.cli("plan", "--dir", str(echo.d), "--json", timeout=300)
        assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
        doc = json.loads(p.stdout)
        assert not [c for c in codes(doc) if c.startswith("hyperpod")], codes(doc)
        echo.up = True  # from the approval on: the fixture downs it
        evs = _deploy(person, echo.d, echo.dep)
        assert [e for e in evs if e["status"] == "failed"] == []
        where = on_auto_nodes(auto, echo.dep)
        assert where and all(w["compute_type"] == "auto" and w["pool"] == spec.CPU_POOL for w in where), where
        assert all(w["capacity"] == "on-demand" for w in where), where  # spot is opt-in, the workers' alone
        inv = person.g.cli("invoke", "--data", '{"x": 1}', "--dir", str(echo.d), "--json")
        assert inv.returncode == 0 and json.loads(inv.stdout)["body"] == {"payload": {"x": 1}}, inv.stdout.decode()[
            -3000:
        ]
        # M4g: GCS fault tolerance on the stack's cache (test_2a deletes a head under load)
        rs = get(auto.cluster, "rayservice", render.rayservice_name(echo.dep))
        assert rs["spec"]["rayClusterConfig"]["gcsFaultToleranceOptions"]["redisAddress"].startswith("rediss://"), rs[
            "spec"
        ]
    auto.found["echo_nodes"] = where  # echo stays up for test_2c


def test_2a_the_echo_is_one_application_signals_service(auto, echo):
    """[eks] tracing (human 2026-10-29: per workload, on by default): test_2's echo, whose gpubox.toml never names
    tracing, gets the CloudWatch add-on's ADOT SDK on both pods (the operator's init container), and within TRACE_S of
    one invoke Application Signals lists one service named for the deployment in eks:<cluster>/gpubox-test, from the
    runtime's server span. X-Ray's trace summaries are counted, not required (Transaction Search indexes 1%). Read
    only; adds up to TRACE_S, about 2-5 min when the account's discovery is already on."""
    from datetime import datetime, timedelta, timezone

    if not echo.up:
        pytest.skip("needs test_2's deployment up")
    pods = get(auto.cluster, "pod", f"--selector=gpubox/deployment={echo.dep}")["items"]
    injected = {
        p["metadata"]["labels"].get("ray.io/node-type"): any(
            c["name"].startswith("opentelemetry-auto-instrumentation") for c in p["spec"].get("initContainers") or []
        )
        for p in pods
    }
    assert injected == {"head": True, "worker": True}, injected
    start, t0 = datetime.now(timezone.utc) - timedelta(minutes=1), time.monotonic()
    with as_person(auto) as person:
        inv = person.g.cli("invoke", "--data", '{"x": 3}', "--dir", str(echo.d), "--json")
    assert inv.returncode == 0, inv.stdout.decode()[-3000:]
    signals, xray = auto.frame.s.client("application-signals"), auto.frame.s.client("xray")
    services, traces = [], []
    while not services and time.monotonic() - t0 < TRACE_S:
        time.sleep(30)
        now = datetime.now(timezone.utc)
        services = [
            x["KeyAttributes"]
            for p in signals.get_paginator("list_services").paginate(StartTime=start, EndTime=now)
            for x in p["ServiceSummaries"]
            if x["KeyAttributes"].get("Name") == echo.dep
        ]
        # every page: 20 a page, and the shared account lists more (2026-11-01: the echo on page 2, 0 found)
        traces = xray.get_trace_summaries(StartTime=start, EndTime=now, FilterExpression=f'service("{echo.dep}")')[
            "TraceSummaries"
        ]
    auto.found["tracing"] = {
        "injected": injected,
        "services": len(services),
        "trace_summaries": len(traces),
        "seconds": round(time.monotonic() - t0),
    }
    assert [a.get("Environment") for a in services] == [f"eks:{auto.frame.name}/{NS}"], auto.found["tracing"]


@contextlib.contextmanager
def _load(port: int):
    """CLIENTS threads POSTing the echo's /predict through one forward until the block ends: yields their results,
    (monotonic time, answered 200, why not: the status and the body's start, or the error)."""
    stop, out = threading.Event(), []

    def calls() -> None:
        with httpx.Client(trust_env=False, timeout=30) as c:
            while not stop.is_set():
                try:
                    r = c.post(f"http://127.0.0.1:{port}/predict", json={"x": 1})
                    ok, why = r.status_code == 200, f"{r.status_code} {r.text[:200]}"
                except httpx.HTTPError as e:
                    ok, why = False, f"{type(e).__name__} {e}"[:200]
                out.append((time.monotonic(), ok, why))

    threads = [threading.Thread(target=calls, daemon=True) for _ in range(CLIENTS)]
    for t in threads:
        t.start()
    try:
        yield out
    finally:
        stop.set()
        for t in threads:
            t.join(60)


def test_2a_a_head_restart_under_load(auto, scaled):
    """M4g: one warm replica, so the head is off the serve Service (its ray.io/serve label false) and the forward lands
    on the worker; the head pod deleted under CLIENTS calls in flight leaves every call answered (GCS FT on the stack's
    cache). Scaling itself is Ray's (human 2026-10-29: no need to test it); the unit tests check what gpubox renders."""
    with as_person(auto) as person:
        scaled.up = True
        assert [e for e in _deploy(person, scaled.d, scaled.dep) if e["status"] == "failed"] == []
        rs = get(auto.cluster, "rayservice", render.rayservice_name(scaled.dep))
        assert rs["spec"]["excludeHeadPodFromServeSvc"] is True, rs["spec"]
        head = f"--selector=gpubox/deployment={scaled.dep},ray.io/node-type=head"
        (old,) = get(auto.cluster, "pod", head)["items"]
        assert old["metadata"]["labels"].get("ray.io/serve") == "false", old["metadata"]["labels"]
        with portforward.forward(Kube(CTX, NS), render.serve_service(scaled.dep)) as port, _load(port) as calls:
            time.sleep(30)  # calls answered before the restart
            kh.kubectl(auto.cluster, "delete", "pod", old["metadata"]["name"], namespace=NS)  # waits until it is gone
            gone = time.monotonic()
            while time.monotonic() - gone < GCS_RECOVER_S and not [
                p
                for p in get(auto.cluster, "pod", head)["items"]
                if p["metadata"]["uid"] != old["metadata"]["uid"] and p["status"].get("phase") == "Running"
            ]:
                time.sleep(10)
            time.sleep(30)  # calls keep going while the new head rejoins
        during = [(ok, why) for t, ok, why in calls if t >= gone]
        auto.found["head_restart"] = {
            "calls": len(calls),
            "during": len(during),
            "failures": sorted({w for _, ok, w in calls if not ok})[:10],
        }
        # m4g try 2: Serve's own backpressure 503 (max_queued_requests=3, PS4's shed-at-once) is an answer by design
        lost = sorted({w for _, ok, w in calls if not ok and not w.startswith(BACKPRESSURE)})
        assert any(ok for ok, _ in during) and not lost, (len(during), lost)
        rec = _down(person, scaled.d, scaled.dep)
        scaled.up = False
        assert rec["leftovers"] == [] and _left(auto.cluster, scaled.dep) == [], rec


def test_2b_a_spot_worker_on_gpubox_cpu_mixed(auto, spot):
    """[eks] spot = true (human 2026-10-28): the worker goes on gpubox-cpu-mixed (spot or on-demand, Karpenter's
    pick), the head stays on gpubox-cpu on-demand. It stays up for test_2c."""
    with as_person(auto) as person:
        p = person.g.cli("plan", "--dir", str(spot.d), "--json", timeout=300)
        assert p.returncode == 0 and "eks-spot" in codes(json.loads(p.stdout)), p.stdout.decode()[-3000:]
        spot.up = True
        assert [e for e in _deploy(person, spot.d, spot.dep) if e["status"] == "failed"] == []
    where = on_auto_nodes(auto, spot.dep)
    heads, workers = ([w for w in where if w["role"] == r] for r in ("head", "worker"))
    assert [(w["pool"], w["capacity"]) for w in heads] == [(spec.CPU_POOL, "on-demand")], where
    assert workers and all(w["pool"] == spec.CPU_MIXED for w in workers), where
    auto.found["spot_echo_nodes"] = where


def test_2c_two_deployments_at_once_and_delete_refused(auto, echo, spot):
    """Each gpubox deploy --on eks is its own RayService (human 2026-10-28): test_2's echo and test_2b's spot echo up
    together, both answering; gpubox cluster delete refused at its plan, cluster-in-use naming both (never approved,
    so the cluster is safe whatever it answers); then both down, leaving nothing."""
    if not (echo.up and spot.up):
        pytest.skip("needs test_2's and test_2b's deployments up")
    both = [echo, spot]
    names = [render.rayservice_name(a.dep) for a in both]
    assert [get(auto.cluster, "rayservice", n)["metadata"]["name"] for n in names] == names
    with as_person(auto) as person:
        for n, a in enumerate(both):
            # cr try 1: at zero, the traffic wake's first call outlasts invoke's 70 s (a node launch, then the image
            # pull); its answer comes on a later call, as a person's retry ("retry in a minute")
            end = time.monotonic() + WAKE_S
            while (
                inv := person.g.cli("invoke", "--data", json.dumps({"n": n}), "--dir", str(a.d), "--json")
            ).returncode and time.monotonic() < end:
                time.sleep(30)
            assert inv.returncode == 0 and json.loads(inv.stdout)["body"] == {"payload": {"n": n}}, a.dep
        r = person.g.cli("cluster", "delete", "-d", str(auto.frame.dep), "--json", timeout=300)
        out = r.stdout.decode() + r.stderr.decode()
        assert r.returncode != 3 and "cluster-in-use" in out and all(a.dep in out for a in both), out[-3000:]
        for a in reversed(both):
            rec = _down(person, a.d, a.dep)
            a.up = False
            assert rec["leftovers"] == [] and _left(auto.cluster, a.dep) == [], rec
    auto.found["two_at_once"] = {"rayservices": len(names), "delete_refused": "cluster-in-use"}


@pytest.fixture(scope="module")
def ner(auto):
    """The S3-mode CPU model (its own role, which the reaper takes by the harness's marker), `humanize` vendored so the head has
    a ServiceAccount (and a Pod Identity token) of its own."""
    d, dep = init(auto, "ner", MODEL, edit={"load": LOAD_S3, "predict": PREDICT})
    with (d / "requirements.txt").open("a", encoding="utf-8") as fh:
        fh.write("humanize\n")
    pod_identity(auto, d)
    return SimpleNamespace(d=d, dep=dep)


def test_3_dns_and_pod_identity_with_no_add_on(auto, ner):
    try:
        evs = _deploy(auto, ner.d, ner.dep)  # the worker's copy from S3 is Pod Identity's credentials at work
        assert [e for e in evs if e["status"] == "failed"] == []
        inv = auto.g.cli(
            "invoke",
            "--data",
            json.dumps({"inputs": "My name is Clara and I live in Berkeley."}),
            "--dir",
            str(ner.d),
            "--json",
        )
        assert inv.returncode == 0, inv.stdout.decode()[-3000:]
        (head,) = get(auto.cluster, "pod", f"--selector=gpubox/deployment={ner.dep},ray.io/node-type=head")["items"]
        name = head["metadata"]["name"]
        dns = json.loads(
            kh.kubectl(
                auto.cluster,
                "exec",
                name,
                "--container=autoscaler",
                "--",
                "python",
                "-c",
                DNS,
                render.serve_service(ner.dep),
                namespace=NS,
            ).stdout
        )
        assert dns == {"kubernetes": True, "own_service": True}, dns
        out = kh.kubectl(
            auto.cluster, "exec", name, "--container=autoscaler", "--", "python", "-c", CHECK, namespace=NS
        ).stdout.decode()
        answers = [json.loads(line) for line in out.splitlines() if line.startswith("[")]
        # the Pod Identity token is there (EKS Auth answers 401 for it at the Kubernetes API: M4b ruling 36)
        assert [(a[0], a[2]) for a in answers] == [("api", True), ("pi", None)] and answers[1][1] == 401, answers
        auto.found.update(dns=dns, token_pair=answers, ner_nodes=on_auto_nodes(auto, ner.dep))
    except BaseException:
        auto.found["ner_failed"] = why(auto, f"--selector=gpubox/deployment={ner.dep}")
        raise
    finally:
        rec = _down(auto, ner.d, ner.dep)
        assert rec["leftovers"] == [] and _left(auto.cluster, ner.dep) == [], rec
        drop_association(auto, ner.dep)


def test_4_the_gpu_rung_on_the_gpubox_pool(auto):
    if not auto.frame.gpu:
        pytest.skip("the GPU rung runs only with GPUBOX_TEST_HYPERPOD_GPU=1 (make test-cluster)")
    name = f"gpu-probe-{auto.run}"
    one = {"cpu": "100m", "memory": "256Mi", render.GPU: "1"}
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "labels": {kh.OWNER_LABEL: kh.OWNER, kh.RUN_LABEL: auto.run}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "nodeSelector": {"kubernetes.io/arch": "amd64", **ON_GPU, spec.NODEPOOL: spec.POOL},
            "tolerations": [render.GPU_TOLERATION, spec.pool_toleration("gpu")],
            "containers": [
                {
                    "name": "probe",
                    "image": images.in_region(images.engine("ray-cuda"), hf.REGION).uri,
                    "securityContext": HARDENED,
                    "command": ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    "env": [{"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"}],
                    "resources": {"requests": one, "limits": {k: one[k] for k in ("memory", render.GPU)}},
                }
            ],
        },
    }
    kh.kubectl(auto.cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
    start = time.monotonic()
    try:
        while (phase := get(auto.cluster, "pod", name).get("status", {}).get("phase")) not in DONE:
            if time.monotonic() - start > PROBE_S:
                auto.found["gpu_probe_pending"] = why(auto, f"--field-selector=metadata.name={name}")
                pytest.fail(f"the GPU probe is {phase} after {PROBE_S} s: {auto.found['gpu_probe_pending']}")
            time.sleep(10)
        out = kh.kubectl(auto.cluster, "logs", name, namespace=NS).stdout.decode(errors="replace").strip()
    finally:
        kh.kubectl(
            auto.cluster,
            "delete",
            f"pod/{name}",
            "--ignore-not-found=true",
            "--wait=true",
            "--timeout=120s",
            namespace=NS,
        )
    assert phase == "Succeeded" and "," in out, out[-2000:]
    gpu_name, driver = (x.strip() for x in out.splitlines()[0].split(",", 1))
    assert hf.AUTO_GPU_NAME in gpu_name and int(driver.split(".", 1)[0]) >= DRIVER_MIN, (gpu_name, driver)
    auto.found.update(probe_s=round(time.monotonic() - start, 1), gpu_name=gpu_name, driver=driver)
    # The add-on's own pods, now that a GPU node is up. Its dcgm-exporter has no pod at all until one joins, so
    # test_1a passed while nothing watched the GPU, and v8.0.1-eksbuild.1's exporter crash-looped on this very node
    # (2026-11-26). This is the check that would have caught it.
    auto.found["cloudwatch_gpu"] = gpu_found = cloudwatch_facts(auto.frame)
    assert_cloudwatch(gpu_found)
    exporter = [p for p in gpu_found["pods"] if "dcgm" in p[0] and p[2] == spec.POOL]
    # the pinned add-on's exporter, on the GPU node, with no restart at all: the version this replaced never
    # reached Ready there (docs/product-decisions.md, 2026-11-26)
    assert exporter and all(p[3] and not p[4] for p in exporter), gpu_found
    d, dep = init(
        auto,
        "cuda",
        "--blank",
        edit={"load": BLANK_LOAD, "predict": CUDA_PREDICT},
        top={"gpus": 1},
        node_selector=ON_GPU,
        ship="configmap",
    )
    rs = _rayservice(_plan(auto, d))
    assert (
        rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["nodeSelector"][INSTANCE_LABEL] == GPU
    )
    try:
        evs = _deploy(auto, d, dep)
        assert [e for e in evs if e["status"] == "failed"] == []
        inv = auto.g.cli("invoke", "--data", "{}", "--dir", str(d), "--json")
        assert inv.returncode == 0, inv.stdout.decode()[-3000:]
        body = json.loads(inv.stdout)["body"]
        assert body["cuda"] is True and hf.AUTO_GPU_NAME in body["device"], body
        auto.found.update(ray_cuda_device=body["device"], cuda_nodes=on_auto_nodes(auto, dep))
        assert any(w["pool"] == spec.POOL for w in auto.found["cuda_nodes"]), auto.found["cuda_nodes"]
        if testenv.get("GPUBOX_TEST_CAPACITY_RESERVATION"):  # the gpubox-gpu NodeClass names it: reserved first
            assert any(w["role"] != "head" and w["capacity"] == "reserved" for w in auto.found["cuda_nodes"]), (
                auto.found["cuda_nodes"]
            )
    except BaseException:  # try 8: the worker Pending beside the probe's GPU node; the nodes, taints and claims
        auto.found["cuda_failed"] = why(auto, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        rec = _down(auto, d, dep)
        assert rec["leftovers"] == [] and _left(auto.cluster, dep) == [], rec
    end = time.monotonic() + 900  # WhenEmpty, 5m: the GPU node goes once the worker is down; recorded, not asserted
    while time.monotonic() < end and any(
        n["metadata"]["labels"].get("karpenter.sh/nodepool") == spec.POOL
        for n in auto.frame._kubectl("get", "nodes")["items"]
    ):
        time.sleep(30)
    auto.found["gpu_node_gone_s"] = round(time.monotonic() - (end - 900))


def test_4a_the_llm_benchmark_on_one_a100(auto):
    """The cross-target LLM benchmark's EKS Auto Mode leg (plan 2026-11-01-llm-benchmark-across-targets, task 4): the
    SageMaker leg's 8B chat model, `gpubox init`ed on EKS with `gpus = 1` on the GPU pool's p4d (gpubox's default Ray
    LLM image), deployed as the person deploys it, then `gpubox recommend --benchmark` filed by the agent and approved
    on the person's pty. The steps go to docs/spikes/bench/xtarget.json ("eks-auto"); then down."""
    from tests.integration.aws.test_t2_bench_llm import MODEL, record

    if not auto.frame.gpu:
        pytest.skip("the GPU rung runs only with GPUBOX_TEST_HYPERPOD_GPU=1 (make test-cluster)")
    # warm: a filled node keeps all 8 copies (min = k), as SageMaker's instance keeps its 8; demo's scale to zero
    # lets Serve drop idle copies during the sweep's low steps (2026-11-02: one copy left by the 64 step)
    d, dep = init(
        auto,
        "bench-llm",
        MODEL,
        top={"gpus": 1, "preset": "warm", "idle": "off"},
        node_selector=ON_GPU,
        ship="configmap",
    )
    try:
        t0 = time.monotonic()
        assert [e for e in _deploy(auto, d, dep) if e["status"] == "failed"] == []
        deploy_s = round(time.monotonic() - t0)
        workers = lambda: len(  # noqa: E731
            [
                p
                for p in get(auto.cluster, "pod", f"--selector=gpubox/deployment={dep}")["items"]
                if p["metadata"]["labels"].get("ray.io/node-type") == "worker"
            ]
        )
        before = workers()
        filed = auto.g.cli("recommend", "--dir", str(d), "--benchmark", "--json", timeout=600)
        assert filed.returncode == 3, filed.stdout.decode()[-3000:] + filed.stderr.decode()[-3000:]
        code, out = auto.g.on_pty("approve", "-d", dep, "--command", "benchmark", timeout=3600)
        assert code == 0, out[-3000:]
        steps = json.loads(auto.g.cli("recommend", "--dir", str(d), "--json").stdout)["benchmark"]["steps"]
        print(f"\nMEASURED xtarget eks-auto {json.dumps(steps)}", flush=True)
        record(
            "eks-auto",
            {
                "instance_type": GPU,
                "engine": "ray-llm",
                "deploy_s": deploy_s,
                "steps": steps,
                "workers": [before, workers()],
            },
        )
        assert steps and steps[0]["ok"] and steps[0].get("tokens_per_s"), steps
    except BaseException:
        auto.found["bench_llm_failed"] = why(auto, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        rec = _down(auto, d, dep)
        assert rec["leftovers"] == [] and _left(auto.cluster, dep) == [], rec


def test_6_nothing_is_public(auto):
    f = auto.frame
    found = nothing_public(f)
    subnets = set(f.out["PrivateSubnets"].split(","))
    inst = [
        i
        for p in spec.instance_pages(f.s.client("ec2"), Filters=[{"Name": f"tag:{spec.AUTO_TAG}", "Values": [f.name]}])
        for r in p["Reservations"]
        for i in r["Instances"]
        if i["State"]["Name"] not in {"terminated", "shutting-down"}
    ]
    found["auto_instances"] = len(inst)
    assert not [i for i in inst if i.get("PublicIpAddress") or i.get("SubnetId") not in subnets], found
    auto.found["nothing_public"] = found
