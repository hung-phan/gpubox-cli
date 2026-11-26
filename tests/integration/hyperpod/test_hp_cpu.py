"""M4c's run 1 on the private HyperPod frame (Task 7 Step 6; since M4e `make test-cluster-hyperpod`): the CPU rung on group `cpu`
(ml.m5.xlarge), through the real CLI as the confined runner in `gpubox-test` only (human, 2026-10-25), each gated
command filed and approved on a pty. Task governance is installed in the frame, so every plan must warn
`kueue-not-used` with `hyperpod-quota` right after it; the run records what Kueue does with the unlabelled RayService.
In order: doctor, the echo app (plan, deploy, idle off and on, status, invoke on loopback, down), the S3-mode CPU model
with one vendored dep and the head-ServiceAccount token check, its down and the namespace's delete, the nothing-public
checks, the re-recorded API shapes, the reaper's three unknowns, and the observability add-on (ACTIVE, samples in
Prometheus). Evidence goes to docs/spikes/hp/frame.json through the conftest's refusing recorder; the scrubbed shapes
to tests/fixtures/hyperpod/real-run1-*.json.

Cost: inside run 1's cap ($3.20 a try, teardown included; ruling 48)."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpubox import config, state
from gpubox.config import APP_FILE
from gpubox.engines import images
from gpubox.events import FLOWS
from gpubox.targets.cluster import spec
from gpubox.targets.eks import hyperpod, render
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.preflight import parse_quantity
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.harness.hyperpod_shapes import DATA, REAL_EKS, scrubbed
from tests.integration.aws import t2
from tests.integration.hyperpod.conftest import policy_endpoints, record, why
from tests.integration.hyperpod.steps import (
    APPLY_S,
    DONE,
    HARDENED,
    _deploy,
    _down,
    _forwards,
    _left,
    _lines,
    _plan,
    _rayservice,
    _versions,
)
from tests.integration.k3d.test_k3d_deploy import LOAD, MODEL, PREDICT, get
from tests.reaper import reap

pytestmark = pytest.mark.network

NS, CTX = kh.NAMESPACE, kh.CONFINED_CONTEXT
CPU = hf.GROUPS["cpu"]
# The runner's Role on the frame: kube_harness's, plus what this rung needs: S3 mode's ServiceAccount (preflight
# RIGHTS_S3), the Kueue read of ruling 43 (get localqueues), and exec for the head-ServiceAccount check
RULES = [
    *kh.RUNNER_RULES,
    {"apiGroups": [""], "resources": ["serviceaccounts"], "verbs": ["create", "patch", "delete"]},
    {"apiGroups": ["kueue.x-k8s.io"], "resources": ["localqueues"], "verbs": ["get"]},
    {"apiGroups": [""], "resources": ["pods/exec"], "verbs": ["create", "get"]},
    {"apiGroups": [""], "resources": ["serviceaccounts/token"], "verbs": ["create"]},  # pod_role's identity probe
]
LOAD_S3 = "    import humanize  # noqa: F401  the one vendored dep (absent from the ray-cpu freeze)\n\n" + LOAD
# The head-ServiceAccount check (M4b ruling 36), run inside the head pod's autoscaler container: one
# SelfSubjectAccessReview for `patch pods` with each token; it prints only each answer's status and `allowed`
CHECK = f"""
import json, os, ssl, urllib.error, urllib.request
sa = "/var/run/secrets/kubernetes.io/serviceaccount/"
pi = os.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
                    "/var/run/secrets/pods.eks.amazonaws.com/serviceaccount/eks-pod-identity-token")
ctx = ssl.create_default_context(cafile=sa + "ca.crt")
body = json.dumps({{"apiVersion": "authorization.k8s.io/v1", "kind": "SelfSubjectAccessReview",
                   "spec": {{"resourceAttributes": {{"namespace": "{NS}", "verb": "patch", "resource": "pods"}}}}}})
url = "https://kubernetes.default.svc/apis/authorization.k8s.io/v1/selfsubjectaccessreviews"
for name, path in (("api", sa + "token"), ("pi", pi)):
    with open(path) as f:
        headers = {{"Authorization": "Bearer " + f.read().strip(), "Content-Type": "application/json"}}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body.encode(), headers=headers), context=ctx,
                                    timeout=10) as r:
            print(json.dumps([name, r.status, json.load(r)["status"].get("allowed")]))
    except urllib.error.HTTPError as e:
        print(json.dumps([name, e.code, None]))
"""


@dataclass
class Gpubox(t2.T2):
    """gpubox as the confined runner with the person's own AWS (T2's config copy and profile in ~/.gpubox): the
    HyperPod lookup, the pin, S3 mode's staging and status's health read are the person's AWS reads and writes."""

    kubeconfig: Path = Path(os.devnull)

    @property
    def env(self) -> dict:
        return {**super().env, "KUBECONFIG": str(self.kubeconfig)}


NODE_READ = f"{kh.RUNNER}-node-read"


def node_read(run: str) -> dict:
    """The runner's cluster-wide read of nodes and pods (pure): a ClusterRole and its binding to RUNNER."""
    meta = {"name": NODE_READ, "labels": {"app.kubernetes.io/managed-by": "gpubox-test", "gpubox/run": run}}
    rbac = "rbac.authorization.k8s.io"
    return {
        "apiVersion": "v1",
        "kind": "List",
        "items": [
            {
                "apiVersion": f"{rbac}/v1",
                "kind": "ClusterRole",
                "metadata": meta,
                "rules": [{"apiGroups": [""], "resources": ["nodes", "pods"], "verbs": ["get", "list"]}],
            },
            {
                "apiVersion": f"{rbac}/v1",
                "kind": "ClusterRoleBinding",
                "metadata": meta,
                "roleRef": {"apiGroup": rbac, "kind": "ClusterRole", "name": NODE_READ},
                "subjects": [{"kind": "ServiceAccount", "name": kh.RUNNER, "namespace": kh.NAMESPACE}],
            },
        ],
    }


def namespace(frame, tmp, gpus: int, rules: list[dict] | None = None):
    """The frame's `gpubox-test`, confined (RULES, `gpus` GPUs in its quota), gpubox as the runner with HOME the
    module's own; the namespace is deleted on every exit path (Frame.down tries again)."""
    uid = kh.create_namespace(frame.cluster, frame.run)
    try:
        cluster = kh.confine(frame.cluster, frame.run, rules or RULES, gpus=gpus)
        assert cluster.confined is not None
        # read-only nodes and pods cluster-wide, as a gpubox cluster's admin has: the HyperPod GPU worker's room read
        # (hyperpod try 7); this frame's own cluster, never the shared one
        kh._admin(frame.cluster, "apply", "--filename=-", input=json.dumps(node_read(frame.run)).encode())
        home = tmp / "home"
        home.mkdir()
        with pytest.MonkeyPatch.context() as mp:
            base = t2.setup(home, tmp, mp.setenv, mp.delenv)
            mp.setenv("HOME", str(home))
            mp.setenv("KUBECONFIG", str(cluster.confined))
            g = Gpubox(home=home, tmp=tmp, config=base.config, admin=base.admin, kubeconfig=cluster.confined)
            yield SimpleNamespace(g=g, cluster=cluster, frame=frame, run=frame.run, uid=uid, found={})
    finally:
        kh._admin(
            frame.cluster, "delete", "clusterrolebinding,clusterrole", NODE_READ, "--ignore-not-found", check=False
        )
        kh.delete_namespace(frame.cluster, uid, frame.run)


@pytest.fixture(scope="module")
def hp(hp_frame, tmp_path_factory):
    gen = namespace(hp_frame, tmp_path_factory.mktemp("hp-cpu"), 0)
    app = next(gen)
    try:
        yield app
    finally:
        record("run1_checks", app.found)
        gen.close()


@pytest.fixture(autouse=True)
def fresh_token(hp):
    """A new one-hour runner token before each test, while the namespace is there: tests 9-11 run after test 8 deleted
    it and read AWS only (try 1 of the combined session: `kubectl create token` failed on the gone namespace)."""
    refresh(hp)


def refresh(app) -> None:
    if kh.namespace_doc(app.cluster) is not None:
        kh.confined_kubeconfig(app.cluster, app.cluster.kubeconfig.parent)


def init(
    app, name: str, *args: str, edit: dict | None = None, top: dict | None = None, context: str = CTX, **eks
) -> tuple[Path, str]:
    """`gpubox init <args> --on eks --context <context> -n gpubox-test` into tmp/<name>; then `edit` (function body
    by name) on app/deployment.py, `top` on gpubox.toml's own keys and `eks` on its [eks]."""
    d = app.g.tmp / name
    r = app.g.cli("init", *args, "--dir", str(d), "--on", "eks", "--context", context, "-n", NS, "--json", timeout=300)
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    if edit:  # an LLM's init writes no app/ (ruling 35): only an app with code is edited
        code = (d / "app" / "deployment.py").read_text()
        for fn, body in edit.items():
            code = write_function(code, fn, body)
        (d / "app" / "deployment.py").write_text(code)
    if eks or top:
        cfg = config.load_app(d / APP_FILE)
        assert cfg.eks is not None
        t2.rewrite_app(d, dataclasses.replace(cfg, **(top or {}), eks=dataclasses.replace(cfg.eks, **eks)))
    return d, _lines(r)[-1]["deployment"]


def codes(doc: dict) -> list[str]:
    return [w["code"] for w in doc["warnings"]]


def kueue_lines_follow(doc: dict) -> None:
    """Q1's namespace answer: task governance serves Kueue and gpubox-test has no LocalQueue, so `kueue-not-used`,
    then `hyperpod-quota` right after it."""
    c = codes(doc)
    assert "kueue-not-used" in c and c.index("hyperpod-quota") == c.index("kueue-not-used") + 1, c


def asks(rs: dict) -> dict[str, dict]:
    """What the rendered RayService requests on each node: the head's containers plus KubeRay's autoscaler sidecar
    (autoscalerOptions), and the worker's containers; cpu, memory GiB and GPUs."""
    spec = rs["spec"]["rayClusterConfig"]
    head = spec["headGroupSpec"]["template"]["spec"]["containers"]
    worker = spec["workerGroupSpecs"][0]["template"]["spec"]["containers"]
    extra = [{"resources": spec["autoscalerOptions"]["resources"]}]

    def total(cs: list[dict]) -> dict:
        req = [(c.get("resources") or {}).get("requests") or {} for c in cs]
        lim = [(c.get("resources") or {}).get("limits") or {} for c in cs]
        return {
            "cpu": float(sum(parse_quantity(r.get("cpu", "0")) for r in req)),
            "memory_gib": float(sum(parse_quantity(r.get("memory", "0")) for r in req) / (1 << 30)),
            "pods": 1,
            "gpus": int(sum(parse_quantity(x.get(render.GPU, "0")) for x in lim)),
        }

    return {"head": total(head + extra), "worker": total(worker)}


def placed_rooms(app, rs: dict) -> dict:
    """Task 7 Step 5.10: each picked type's nodes hold what the plan asks there (largest ask first, onto the node
    with the most CPU left); both sides recorded. A shortfall fails: ruling 42's headroom is wrong for HyperPod."""
    spec = rs["spec"]["rayClusterConfig"]
    head = spec["headGroupSpec"]["template"]["spec"]["nodeSelector"].get(INSTANCE_LABEL)  # none on Auto Mode (66)
    where = {
        **({"head": head} if head else {}),
        "worker": spec["workerGroupSpecs"][0]["template"]["spec"]["nodeSelector"][INSTANCE_LABEL],
    }
    need, rooms = {k: v for k, v in asks(rs).items() if k in where}, list(app.frame.rooms().values())
    for pod in sorted(need, key=lambda p: -need[p]["cpu"]):
        nodes = sorted((r for r in rooms if r["type"] == where[pod]), key=lambda r: -r["left"]["cpu"])
        fit = next((r for r in nodes if not hf.fits(r["left"], need[pod])), None)
        assert fit is not None, f"no {where[pod]} node holds the {pod}: {need[pod]} vs {[r['left'] for r in nodes]}"
        fit["left"] = {k: fit["left"][k] - need[pod][k] for k in fit["left"]}
    return {"asks": need, "types": where}


def kueue_of(frame) -> dict:
    """What the admin's Kueue did with gpubox's unlabelled RayService (research 6 item 2), read as admin: its
    Workloads in gpubox-test and their admission, and whether the RayCluster is suspended. "ignored" when Kueue made
    no Workload, "admitted" when every one is, else "held"."""
    try:
        items = frame._kubectl("get", "workloads.kueue.x-k8s.io", f"--namespace={NS}")["items"]
    except RuntimeError as e:
        return {"verdict": "unread", "why": str(e)[-300:]}
    admitted = [
        any(c["type"] == "Admitted" and c["status"] == "True" for c in (w.get("status") or {}).get("conditions") or [])
        for w in items
    ]
    suspended = [
        bool(rc["spec"].get("suspend"))
        for rc in frame._kubectl("get", "rayclusters.ray.io", f"--namespace={NS}")["items"]
    ]
    verdict = "ignored" if not items else "admitted" if all(admitted) else "held"
    return {"verdict": verdict, "workloads": len(items), "admitted": sum(admitted), "suspended": suspended}


def deployed(app, d: Path, dep: str, key: str) -> list[dict]:
    """_deploy, with Kueue's answer recorded whatever the deploy did; a Kueue that holds the RayService stops the run
    for the human (Q1): the main session takes it to the human before any change to ruling 43."""
    try:
        return _deploy(app, d, dep)
    except BaseException:  # each gpubox pod's container states, for the human (no pod names)
        pods = app.frame._kubectl("get", "pods", f"--namespace={NS}", f"--selector=gpubox/deployment={dep}")["items"]
        app.found[f"pods_{key}"] = pod_states(pods)
        app.found[f"why_{key}"] = why(app, f"--selector=gpubox/deployment={dep}")  # try 4: ray-head's own logs
        raise
    finally:
        app.found[f"kueue_{key}"] = verdict = kueue_of(app.frame)
        assert verdict["verdict"] != "held", f"Kueue holds gpubox's unlabelled RayService: {verdict} (Q1: stop, ask)"


def pod_states(pods: list[dict]) -> list[dict]:
    """Each pod's role and every container's state (reason, message cut to 300, exit code, image digest), init
    containers too; no pod or node names (pure)."""

    def one(c: dict) -> dict:
        state, last = c.get("state") or {}, (c.get("lastState") or {}).get("terminated") or {}
        now = next(iter(state.values()), {}) if state else {}
        return {
            "name": c.get("name"),
            "state": next(iter(state), None),
            "reason": now.get("reason"),
            "message": str(now.get("message") or "")[:300] or None,
            "last_reason": last.get("reason"),
            "last_message": str(last.get("message") or "")[:300] or None,
            "exit_code": last.get("exitCode"),
            "restarts": c.get("restartCount"),
            "digest": str(c.get("imageID") or "").rpartition("@")[2] or None,
        }

    out = []
    for p in pods:
        st = p.get("status") or {}
        cs = [*(st.get("initContainerStatuses") or []), *(st.get("containerStatuses") or [])]
        out.append(
            {
                "role": (p["metadata"].get("labels") or {}).get("ray.io/node-type"),
                "phase": st.get("phase"),
                "containers": [one(c) for c in cs],
            }
        )
    return out


def approved(app, d: Path, *command: str) -> None:
    code, out = app.g.pty(*command, "--dir", str(d), timeout=APPLY_S)
    assert code == 0, out[-3000:]


def nothing_public(frame) -> dict:
    """Research 4.6 for the NAT network, read-only, every session: no private subnet that maps public
    IPs on launch; no load balancer or target group in the VPC; one internet gateway, routed to only from the NAT-only
    subnets (one per AZ), which hold the NAT gateways' network interfaces and nothing else; one NAT gateway per AZ,
    each in one; no public IP on any other network interface; no security group rule open to 0.0.0.0/0 or ::/0; the
    EKS API's private endpoint on (its public one is EKS's default, IAM-authenticated)."""
    vpc = frame.out["VpcId"]
    ec2, elb = frame.s.client("ec2"), frame.s.client("elbv2")
    by_vpc = [{"Name": "vpc-id", "Values": [vpc]}]
    subnets = ec2.describe_subnets(Filters=by_vpc)["Subnets"]
    lbs = [x for x in hf._count(elb, "describe_load_balancers", "LoadBalancers") if x.get("VpcId") == vpc]
    tgs = [x for x in hf._count(elb, "describe_target_groups", "TargetGroups") if x.get("VpcId") == vpc]
    enis = hf._count(ec2, "describe_network_interfaces", "NetworkInterfaces", Filters=by_vpc)
    tables = ec2.describe_route_tables(Filters=by_vpc)["RouteTables"]
    to_igw = {
        a["SubnetId"]
        for t in tables
        if any(str(r.get("GatewayId", "")).startswith("igw-") for r in t["Routes"])
        for a in t.get("Associations") or []
        if a.get("SubnetId")
    }
    # ec2.Vpc's public subnets map public IPs by default, but they hold the NATs alone (beside_nat below)
    mapping = [s for s in subnets if s.get("MapPublicIpOnLaunch") and s["SubnetId"] not in to_igw]
    nats = [
        n
        for n in hf._count(ec2, "describe_nat_gateways", "NatGateways", Filter=by_vpc)
        if n["State"] in {"pending", "available"}
    ]
    nat_enis = {a.get("NetworkInterfaceId") for n in nats for a in n.get("NatGatewayAddresses") or []}
    public = [
        e for e in enis if (e.get("Association") or {}).get("PublicIp") and e["NetworkInterfaceId"] not in nat_enis
    ]
    beside_nat = [e for e in enis if e.get("SubnetId") in to_igw and e["NetworkInterfaceId"] not in nat_enis]
    stray_nat = [n for n in nats if n["SubnetId"] not in to_igw]
    nat_zones = {s["AvailabilityZone"] for s in subnets if s["SubnetId"] in {n["SubnetId"] for n in nats}}
    igws = ec2.describe_internet_gateways(Filters=[{"Name": "attachment.vpc-id", "Values": [vpc]}])["InternetGateways"]
    open_rules = [
        p
        for g in ec2.describe_security_groups(Filters=by_vpc)["SecurityGroups"]
        for p in g["IpPermissions"]
        if any(r.get("CidrIp") == "0.0.0.0/0" for r in p.get("IpRanges") or [])
        or any(r.get("CidrIpv6") == "::/0" for r in p.get("Ipv6Ranges") or [])
    ]
    eks_no_private = not frame.s.client("eks").describe_cluster(name=frame.name)["cluster"]["resourcesVpcConfig"][
        "endpointPrivateAccess"
    ]
    found = {
        "public_ip_subnets": len(mapping),
        "load_balancers": len(lbs),
        "target_groups": len(tgs),
        "public_ips_off_nat": len(public),
        "internet_gateways": len(igws),
        "nat_only_subnets": len(to_igw),
        "nat_gateways": len(nats),
        "nat_zones": len(nat_zones),
        "enis_beside_a_nat": len(beside_nat),
        "nats_off_their_subnet": len(stray_nat),
        "open_ingress_rules": len(open_rules),
        "eks_no_private_endpoint": eks_no_private,
        "subnets": len(subnets),
        "network_interfaces": len(enis),
    }
    assert not (mapping or lbs or tgs or public or beside_nat or stray_nat or open_rules or eks_no_private), found
    azs = len(frame.out["PrivateSubnets"].split(","))  # the plan's zones, at most spec.AZS
    assert 2 <= azs <= spec.AZS and (len(igws), len(to_igw), len(nats), len(nat_zones)) == (1, azs, azs, azs), found
    return found


def not_ok(checks: dict) -> str:
    """The doctor checks that failed or warned, `name: detail` each, for an assertion's message."""
    return "; ".join(f"{n}: {c['status']} {c['detail']}" for n, c in checks.items() if c["status"] in {"fail", "warn"})


def test_0_the_product_made_the_cluster_and_its_card_status_and_doctor_say_so(hp):
    """M4d Task 11: the create's card (no amount over the try's cap), `gpubox status` ready with the tunnel up, and
    doctor's tunnel, cluster-tools and inference-addon lines, all from the HOME that ran gpubox cluster create."""
    f = hp.frame
    card = (f.work / "create.out").read_text(encoding="utf-8")
    for line in (
        spec.CARD_PRIVATE,
        spec.CARD_SESSION,
        spec.CARD_FETCH,
        spec.CARD_TIME_HYPERPOD,
        f"bills until gpubox cluster delete -d {f.dep}",
    ):
        assert line in card, line
    rates = [float(x) for x in re.findall(r"\$([0-9.]+)/h", card)]
    assert rates and max(rates) < 7.0, rates  # the try's cap
    r = f.g.cli("status", "-d", str(f.dep), "--json", timeout=300)
    doc = json.loads(r.stdout)
    assert r.returncode == 0 and (doc["state"], doc["tunnel"]) == ("ready", "up"), doc
    r = f.g.cli("doctor", "--context", f.out["EksArn"], "-n", NS, "--json", timeout=300)
    checks = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert r.returncode == 0, not_ok(checks)
    for name in ("tunnel", "cluster-tools", "inference-addon"):
        assert checks.get(name, {}).get("status") == "ok", f"{name}: {checks.get(name)}; {not_ok(checks)}"
    assert "not installed" in checks["inference-addon"]["detail"], checks["inference-addon"]
    hp.found["product"] = {
        "card_rates": rates,
        "status": doc["state"],
        "tunnel": doc["tunnel"],
        "doctor": {k: checks[k]["status"] for k in ("tunnel", "cluster-tools", "inference-addon")},
    }


def test_1_doctor_finds_the_frames_hyperpod_cluster(hp):
    r = hp.g.cli("doctor", "--context", CTX, "-n", NS, "--json", timeout=300)
    checks = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    hp.found["doctor"] = {k: c["status"] for k, c in checks.items()}
    assert r.returncode == 0, not_ok(checks)
    # the confined runner can't read CRDs cluster-wide: the add-on's line warns, never fails (real try 2)
    assert checks["inference-addon"]["status"] in {"ok", "warn"}, checks["inference-addon"]
    hpc, auto, kr, version = (checks[k] for k in ("hyperpod", "autoscaling", "kuberay", "kubernetes-version"))
    assert hpc["status"] == "ok" and hp.frame.name in hpc["detail"], hpc
    assert auto["status"] == "ok" and "static" in auto["detail"], auto
    assert kr["status"] == "ok", kr
    assert (
        version["status"] == "ok" and hf.EKS_MINOR in version["detail"] and "STANDARD_SUPPORT" in version["detail"]
    ), version


@pytest.fixture(scope="module")
def echo(hp):
    d, dep = init(hp, "echo", "--blank", edit={"load": BLANK_LOAD, "predict": BLANK_PREDICT}, ship="configmap")
    return SimpleNamespace(d=d, dep=dep)


def test_2_the_echo_plan_finds_the_cluster_places_both_pods_and_writes_nothing(hp, echo):
    end = time.monotonic() + 60  # the namespace's own controllers' two objects first
    while not {"serviceaccount/default", "configmap/kube-root-ca.crt"} <= (before := _versions(hp.cluster)).keys():
        assert time.monotonic() < end, sorted(before)
        time.sleep(1)
    p = hp.g.cli("plan", "--dir", str(echo.d), "--json", timeout=300)
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    doc = json.loads(p.stdout)
    assert (doc["context"], doc["namespace"], doc["ship_mode"]) == (CTX, NS, "configmap"), doc
    assert "hyperpod-static" in codes(doc) and "hyperpod-karpenter" not in codes(doc), codes(doc)
    kueue_lines_follow(doc)
    full = _plan(hp, echo.d)
    assert full["hyperpod_arn"] == hp.frame.hp_arn  # compared here, never recorded
    rs = _rayservice(full)
    spec = rs["spec"]["rayClusterConfig"]
    head, worker = spec["headGroupSpec"]["template"]["spec"], spec["workerGroupSpecs"][0]["template"]["spec"]
    assert head["nodeSelector"] == {**render.AMD64, **render.HEAD_POOL}, head  # the head on gpubox-cpu, on-demand
    assert worker["nodeSelector"][INSTANCE_LABEL] == CPU, worker
    assert "affinity" not in head and worker["affinity"] == render.HEALTH_AFFINITY
    assert "kueue.x-k8s.io" not in json.dumps(full["requests"])  # ruling 43: no Kueue label anywhere
    hp.found["echo_room"] = placed_rooms(hp, rs)
    hp.found["echo_warnings"] = codes(doc)
    assert _versions(hp.cluster) == before  # plan only reads


def test_3_deploy_is_approved_pinned_and_ready_and_idle_plans_carry_the_arn(hp, echo):
    evs = deployed(hp, echo.d, echo.dep, "echo")
    flow = FLOWS["eks-deploy"][1:]  # consent ... ready: hyperpod.pin ran in EksTarget.apply before the first write
    assert [e["phase"] for e in evs if e["status"] == "succeeded" and e["phase"] in flow] == flow
    assert [e for e in evs if e["status"] == "failed"] == []
    for mode in ("off", "on"):
        approved(hp, echo.d, "idle", mode)
        plan = json.loads(state.plan_path(echo.dep).read_text())
        assert plan["hyperpod_arn"] == hp.frame.hp_arn, mode  # ruling 41, review I3
        assert not [e for e in _events(echo.dep) if e.get("error", {}).get("code") == "identity-mismatch"]


def _events(dep: str) -> list[dict]:
    from gpubox.events import read_events

    return read_events(state.events_path(dep))


def test_4_status_shows_the_group_and_invoke_forwards_on_loopback(hp, echo):
    for _ in range(30):
        st = json.loads(hp.g.cli("status", "--dir", str(echo.d), "--json", timeout=120).stdout)
        if st["state"] == "serving":
            break
        time.sleep(5)
    nodes = 2  # the create's --hyperpod ml.m5.xlarge:2 (M4d)
    assert st["hyperpod"]["group"] == hf.spec.group_name(CPU) and st["hyperpod"]["nodes"].get("Running") == nodes, st
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "invoke", "--data", '{"x": 1}', "--dir", str(echo.d), "--json"],
        env=hp.g.env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    seen: set[str] = set()
    while p.poll() is None:
        seen |= _forwards(p.pid)
        time.sleep(0.02)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0 and json.loads(out)["body"] == {"payload": {"x": 1}}, err.decode()[-3000:]
    assert seen and all(a.startswith("127.0.0.1:") for a in seen), seen
    hp.found["invoke_listeners"] = sorted(a.rsplit(":", 1)[0] for a in seen)


def test_5_down_removes_the_echo_app(hp, echo):
    rec = _down(hp, echo.d, echo.dep)
    assert {(x["kind"], x["name"]) for x in rec["deleted"]} == {
        ("rayservice", f"gpubox-{echo.dep}"),
        ("configmap", f"gpubox-{echo.dep}-code"),
    }
    assert rec["leftovers"] == [] and _left(hp.cluster, echo.dep) == [] and "gpu_hours" not in rec, rec


def pod_identity(app, d: Path) -> str:
    """Ruling 46: `gpubox bootstrap print --eks --json`'s three commands run as printed (as the admin), the role
    recorded for the frame's drop before it exists and tagged right after its create-role, with the run and the
    reaper's Pod Identity marker (reap.TEST_ROLE). Returns the role's name."""
    r = app.g.cli("bootstrap", "print", "--eks", "--dir", str(d), "--json")
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    doc = json.loads(r.stdout)
    app.frame.s3_roles.append(doc["role"])
    for line in doc["commands"]:
        kh._run(shlex.split(line), env=app.frame.env, timeout=120)
        if " create-role " in line:
            kh._run(
                [
                    kh.AWS,
                    "iam",
                    "tag-role",
                    "--role-name",
                    doc["role"],
                    "--tags",
                    f"Key=gpubox:app,Value=test-{app.run}",
                    f"Key={reap.TEST_ROLE[0]},Value={reap.TEST_ROLE[1]}",
                ],
                env=app.frame.env,
                timeout=120,
            )
    return doc["role"]


def drop_association(app, dep: str) -> None:
    """The S3 app's Pod Identity association, deleted by the harness after its down (Step 6.8)."""
    eks = app.frame.s.client("eks")
    for a in eks.list_pod_identity_associations(clusterName=app.frame.name, namespace=NS)["associations"]:
        if a["serviceAccount"] == f"gpubox-{dep}":
            eks.delete_pod_identity_association(clusterName=app.frame.name, associationId=a["associationId"])


@pytest.fixture(scope="module")
def ner(hp):
    """The S3-mode CPU model (ruling 46), with `humanize` vendored."""
    d, dep = init(hp, "ner", MODEL, edit={"load": LOAD_S3, "predict": PREDICT})
    with (d / "requirements.txt").open("a", encoding="utf-8") as f:
        f.write("humanize\n")
    role = pod_identity(hp, d)
    # its tags read now, while it exists (combined try 2: test 8's teardown had deleted it before test 11 read them)
    tags = {t["Key"]: t["Value"] for t in hp.frame.s.client("iam").list_role_tags(RoleName=role)["Tags"]}
    hp.found["s3_role_tagged"] = tags.get("gpubox:app") == f"test-{hp.run}"
    return SimpleNamespace(d=d, dep=dep, role=role)


def test_6_an_s3_mode_model_vendors_its_dep_and_serves_from_the_bucket(hp, ner):
    p = hp.g.cli("plan", "--dir", str(ner.d), "--json", timeout=600)
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    doc = json.loads(p.stdout)
    assert doc["ship_mode"] == "s3" and "hyperpod-static" in codes(doc), doc
    kueue_lines_follow(doc)
    hp.found["ner_room"] = placed_rooms(hp, _rayservice(_plan(hp, ner.d)))
    evs = deployed(hp, ner.d, ner.dep, "ner")
    assert [e for e in evs if e["status"] == "failed"] == []
    inv = hp.g.cli(
        "invoke",
        "--data",
        json.dumps({"inputs": "My name is Clara and I live in Berkeley."}),
        "--dir",
        str(ner.d),
        "--json",
    )
    assert inv.returncode == 0, inv.stdout.decode()[-3000:]
    body = json.loads(inv.stdout)["body"]
    assert body and all("entity" in e for e in body), body


def test_7_the_heads_tokens_api_allowed_pod_identity_unauthorized(hp, ner):
    (head,) = get(hp.cluster, "pod", f"--selector=gpubox/deployment={ner.dep},ray.io/node-type=head")["items"]
    assert head["spec"]["serviceAccountName"] == f"gpubox-{ner.dep}"  # vendored deps: M4b ruling 36
    out = kh.kubectl(
        hp.cluster,
        "exec",
        head["metadata"]["name"],
        "--container=autoscaler",
        "--",
        "python",
        "-c",
        CHECK,
        namespace=NS,
    ).stdout.decode()
    answers = [json.loads(line) for line in out.splitlines() if line.startswith("[")]
    assert [(a[0], a[2]) for a in answers] == [("api", True), ("pi", None)] and answers[1][1] == 401, answers
    hp.found["token_pair"] = answers


# The API-reach spike (M4e): 120 GETs of /version, one a second, with the pod's own token and CA; one JSON line of
# counts, errors by class name (an SSLError inside a URLError counted as ssl)
REACH = """
import collections, json, ssl, time, urllib.error, urllib.request
sa = "/var/run/secrets/kubernetes.io/serviceaccount/"
ctx = ssl.create_default_context(cafile=sa + "ca.crt")
with open(sa + "token") as f:
    req = urllib.request.Request("https://kubernetes.default.svc/version",
                                 headers={"Authorization": "Bearer " + f.read().strip()})
out = {"ok": 0, "ssl": collections.Counter(), "other": collections.Counter()}
for _ in range(120):
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
            r.read()
        out["ok"] += 1
    except Exception as e:
        err = e.reason if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException) else e
        out["ssl" if isinstance(err, ssl.SSLError) else "other"][type(err).__name__] += 1
    time.sleep(1)
print(json.dumps(out))
"""
REACH_S = 900  # the pods' scheduling and pull, then the 120 GETs
# each probe's node: an Auto Mode node (where the S3 LLM's head failed) and a HyperPod CPU node (the rungs' selector)
# M4h: Auto Mode keeps only its tainted `system` pool, so an Auto Mode probe goes on gpubox-cpu, tolerating its taint
ON_GPUBOX_CPU = {
    "nodeSelector": {**render.AMD64, **render.AUTO, spec.NODEPOOL: spec.CPU_POOL},
    "tolerations": [spec.pool_toleration("cpu")],
}
REACH_ON = {
    "auto": ON_GPUBOX_CPU,
    "hyperpod": {"nodeSelector": {**render.AMD64, INSTANCE_LABEL: CPU}, "affinity": render.HEALTH_AFFINITY},
}


def reach(app, tag: str) -> dict:
    """One round: a probe pod per node kind (REACH_ON), run together; each one's counts. The pods are deleted after."""
    names = {kind: f"api-reach-{kind}-{tag}-{app.run}" for kind in REACH_ON}
    small = {"cpu": "100m", "memory": "256Mi"}
    try:
        for kind, where in REACH_ON.items():
            pod = {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {"name": names[kind], "labels": {kh.OWNER_LABEL: kh.OWNER, kh.RUN_LABEL: app.run}},
                "spec": {
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": True,
                    **where,
                    "containers": [
                        {
                            "name": "probe",
                            "image": images.in_region(images.engine("ray-cpu"), hf.REGION).uri,
                            "securityContext": HARDENED,
                            "command": ["python", "-c", REACH],
                            "resources": {"requests": small, "limits": {"memory": small["memory"]}},
                        }
                    ],
                },
            }
            kh.kubectl(app.cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
        end = time.monotonic() + REACH_S
        while (
            not set(
                (
                    phases := {k: get(app.cluster, "pod", n).get("status", {}).get("phase") for k, n in names.items()}
                ).values()
            )
            <= DONE
        ):
            assert time.monotonic() < end, f"the API-reach probes are {phases} after {REACH_S} s"
            time.sleep(10)
        out = {}
        for kind, name in names.items():
            logs = kh.kubectl(app.cluster, "logs", name, namespace=NS).stdout.decode(errors="replace")
            line = next((x for x in reversed(logs.splitlines()) if x.startswith("{")), None)
            assert line, f"{kind}: {phases[kind]} with no counts: {logs[-1000:]}"
            out[kind] = json.loads(line)
        return out
    finally:
        for name in names.values():
            kh.kubectl(
                app.cluster,
                "delete",
                f"pod/{name}",
                "--ignore-not-found=true",
                "--wait=true",
                "--timeout=120s",
                namespace=NS,
            )


def cni_config(frame) -> dict:
    """Read-only: the vpc-cni add-on's version and configurationValues, and the `amazon-vpc-cni` ConfigMap's keys
    plus its enable-network-policy-controller."""
    addon = frame.s.client("eks").describe_addon(clusterName=frame.name, addonName="vpc-cni")["addon"]
    values = addon.get("configurationValues")
    try:
        data = frame._kubectl("get", "configmap", "amazon-vpc-cni", "--namespace=kube-system").get("data") or {}
    except RuntimeError as e:
        data = {"unread": str(e)[-300:]}
    return {
        "addon_version": addon.get("addonVersion"),
        "configuration_values": json.loads(values) if values else None,
        "configmap_keys": sorted(data),
        "enable_network_policy_controller": data.get("enable-network-policy-controller"),
    }


def test_7a_the_api_reach_spike_with_the_network_policy_on_and_off(hp):
    """M4e spike: the S3 LLM's autoscaler on an Auto Mode node of this mixed cluster lost nearly every in-cluster API
    call to SSLEOFError. Whether the namespace's NetworkPolicy is why: API GETs from an Auto Mode pod and a HyperPod
    pod with gpubox-test-ingress in place, then deleted (re-created as confine made it, whatever happens), plus the
    PolicyEndpoints and the VPC CNI's settings. The counts are recorded, never asserted (only harness errors fail)."""
    from tests.spike import m4e_probe as mp

    f, counts = hp.frame, {}
    found: dict = {"counts": counts}
    try:
        found["cni"] = cni_config(f)
        found["policy_endpoints_on"] = policy_endpoints(f)
        counts["on"] = reach(hp, "on")
        kh._admin(f.cluster, "delete", "networkpolicy", kh.INGRESS_POLICY, "--ignore-not-found")
        try:
            time.sleep(15)  # the policy controllers' removal of its rules
            found["policy_endpoints_off"] = policy_endpoints(f)
            counts["off"] = reach(hp, "off")
        finally:
            kh._admin(
                f.cluster, "apply", "--filename=-", input=json.dumps(kh.ingress_policy(f.cluster, f.run)).encode()
            )
    finally:
        hp.found["api_reach"] = mp.scrub(found)
    # vpc-cni's add-on asks for EKS's network-policy controller (spec.NETWORK_POLICY): the namespace's policy has its
    # PolicyEndpoint (try 11 had none, and Auto Mode pods there failed their sandbox: "failed to setup network policy")
    assert found["cni"]["enable_network_policy_controller"] == "true", found["cni"]
    assert found["policy_endpoints_on"] and found["policy_endpoints_on"] != "absent", found["policy_endpoints_on"]


# The head-start probe (test_7b): three rounds of each phase (argv[1], JSON [[name, argv], ...]), each phase's output in a
# file (ray start's daemons inherit it: a pipe would never close), one `HEADSTART {json}` line per phase
HEAD_PROBE = """
import json, os, subprocess, sys, time
t0 = time.monotonic()
def out(**kv):
    print("HEADSTART " + json.dumps(kv), flush=True)
def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as e:
        return type(e).__name__
os.makedirs(os.environ["HOME"], exist_ok=True)
nproc = subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip()
out(phase="box", nproc=nproc, cpu_count=os.cpu_count(), cpu_max=read("/sys/fs/cgroup/cpu.max"),
    memory_max=read("/sys/fs/cgroup/memory.max"))
first = {}
for r in (1, 2, 3):
    for i, (name, argv) in enumerate(json.loads(sys.argv[1])):
        log = f"/tmp/ray/probe-{r}-{i}.log"
        a = time.monotonic()
        first.setdefault(name, round(a - t0, 1))
        with open(log, "w") as f:
            try:
                ok = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, timeout=600).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        s = round(time.monotonic() - a, 2)
        out(round=r, phase=name, s=s, ok=ok, since_start=round(time.monotonic() - t0, 1),
            **({} if ok else {"tail": read(log)[-600:]}))
out(phase="first", **first)
"""
HEAD_START_S = 1200  # per variant: Karpenter's node, the ~6.9 GB pull, then the three rounds
# A: the head's resources today (render.HEAD_CPU/HEAD_MEMORY); B: twice them, on whatever node Karpenter starts
HEAD_VARIANTS = {"a": ("2", "4Gi"), "b": ("4", "8Gi")}


def head_phases() -> list:
    """The probe's phases: the imports on the LLM head's path, then ray start --head with render.HEAD_START's params
    as flags (as KubeRay passes them), then ray stop."""
    mods = ("ray", "ray.serve", render.LLM_IMPORT.split(":")[0], "vllm")
    start = ["ray", "start", "--head", "--disable-usage-stats", *(f"--{k}={v}" for k, v in render.HEAD_START.items())]
    return [
        *([f"import {m}", ["python", "-c", f"import {m}"]] for m in mods),
        ["ray start", start],
        ["ray stop", ["ray", "stop", "--force"]],
    ]


def head_start(app, tag: str, cpu: str, memory: str) -> dict:
    """One variant: the LLM head's image on an Auto Mode general-purpose node with `cpu`/`memory`, the probe's lines,
    the pod's end, its node's type and its events (the pull's). The pod is deleted after."""
    name = f"head-start-{tag}-{app.run}"
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "labels": {kh.OWNER_LABEL: kh.OWNER, kh.RUN_LABEL: app.run}},
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            **ON_GPUBOX_CPU,
            "volumes": [{"name": "ray-tmp", "emptyDir": {}}],
            "containers": [
                {
                    "name": "probe",
                    "securityContext": HARDENED,
                    "image": images.in_region(images.engine(render.LLM_KEY), hf.REGION).uri,
                    "command": ["python", "-c", HEAD_PROBE, json.dumps(head_phases())],
                    "env": [
                        {"name": k, "value": v}
                        for k, v in {**render.LOG_ENV, "HOME": render.LLM_HOME, **render.NO_GPU_ENV}.items()
                    ],
                    "volumeMounts": [{"name": "ray-tmp", "mountPath": render.RAY_TMP}],
                    "resources": {"requests": {"cpu": cpu, "memory": memory}, "limits": {"memory": memory}},
                }
            ],
        },
    }
    out: dict = {"cpu": cpu, "memory": memory}
    try:
        kh.kubectl(app.cluster, "create", "--filename=-", namespace=NS, input=json.dumps(pod).encode())
        start, end = time.monotonic(), time.monotonic() + HEAD_START_S
        while (phase := get(app.cluster, "pod", name).get("status", {}).get("phase")) not in DONE:
            if time.monotonic() > end:
                break  # recorded as the pod's phase, not failed: a stuck pull or schedule is a finding too
            time.sleep(10)
        doc = get(app.cluster, "pod", name)
        out.update(
            phase=phase,
            wall_s=round(time.monotonic() - start, 1),
            container=[c.get("state") for c in doc.get("status", {}).get("containerStatuses") or []],
        )
        if node := doc.get("spec", {}).get("nodeName"):
            # the frame's admin read: the runner's kubectl reads no node
            labels = app.frame._kubectl("get", "node", node)["metadata"]["labels"]
            out["node"] = {k: labels.get(k) for k in ("node.kubernetes.io/instance-type", "karpenter.sh/nodepool")}
        events = get(app.cluster, "event", f"--field-selector=involvedObject.name={name}")["items"]
        out["events"] = [[e.get("reason"), e.get("message")] for e in events]
        out["image_present"] = any("already present" in (e.get("message") or "") for e in events)
        logs = kh.kubectl(app.cluster, "logs", name, namespace=NS, check=False).stdout.decode(errors="replace")
        out["lines"] = [json.loads(x.split(" ", 1)[1]) for x in logs.splitlines() if x.startswith("HEADSTART {")]
        return out
    finally:
        kh.kubectl(
            app.cluster,
            "delete",
            f"pod/{name}",
            "--ignore-not-found=true",
            "--wait=true",
            "--timeout=120s",
            namespace=NS,
        )


def test_7b_the_llm_heads_start_spike_on_an_auto_mode_node(hp):
    """M4e spike: the S3 LLM's head (the Ray LLM image) on an Auto Mode general-purpose node kept failing Ray 2.59's
    fixed 30 s raylet wait. What is slow there: three rounds of each import on the head's path and of ray start --head
    with the head's params, at the head's resources (a) and twice them (b), one after the other, with each container's
    CPUs and cgroup limits, its node's type and whether the image was already there. Recorded, never asserted."""
    from tests.spike import m4e_probe as mp

    found: dict = {"phases": head_phases()}
    try:
        for tag, (cpu, memory) in HEAD_VARIANTS.items():
            found[tag] = head_start(hp, tag, cpu, memory)
    finally:
        hp.found["head_start"] = mp.scrub(found)


def test_8_the_s3_app_goes_down_and_the_namespace_is_deleted(hp, ner):
    rec = _down(hp, ner.d, ner.dep)
    assert rec["leftovers"] == [] and _left(hp.cluster, ner.dep) == [], rec
    drop_association(hp, ner.dep)
    start = time.monotonic()
    kh.delete_namespace(hp.cluster, hp.uid, hp.run)
    assert kh.namespace_doc(hp.cluster) is None
    hp.found["namespace_delete_s"] = round(time.monotonic() - start, 1)


def test_9_nothing_is_public(hp):
    hp.found["nothing_public"] = nothing_public(hp.frame)


def reshape(frame, tag: str) -> dict[str, dict]:
    """Step 6.10: DescribeCluster, ListClusters (this run's summary only), ListClusterNodes and EKS DescribeCluster's
    computeConfig, scrubbed into tests/fixtures/hyperpod/real-<tag>-*.json; checked to hold no secret."""
    sm, eks = frame.s.client("sagemaker"), frame.s.client("eks")
    described = sm.describe_cluster(ClusterName=frame.name)
    described.pop("ResponseMetadata", None)
    summaries = [c for c in hf._count(sm, "list_clusters", "ClusterSummaries") if c["ClusterName"] == frame.name]
    nodes = hf._count(sm, "list_cluster_nodes", "ClusterNodeSummaries", ClusterName=frame.name)
    cluster = eks.describe_cluster(name=frame.name)["cluster"]
    shapes = {
        "describe_cluster": described,
        "list_clusters": {"ClusterSummaries": summaries},
        "list_cluster_nodes": {"ClusterNodeSummaries": nodes},
        "eks_describe_cluster": {"cluster": {k: cluster.get(k) for k in ("name", "arn", "version", "computeConfig")}},
    }
    secret = [v for v in (testenv.get("GPUBOX_AWS_ACCOUNT"), testenv.get("GPUBOX_AWS_PROFILE"), frame.run) if v]
    out = {}
    for name, doc in shapes.items():
        text = json.dumps(scrubbed(doc, frame.run, frame.dep), indent=2, sort_keys=True) + "\n"
        assert not [v for v in secret if v in text], f"{name}: unscrubbed"
        (DATA / f"real-{tag}-{name}.json").write_text(text, encoding="utf-8")
        out[name] = json.loads(text)
    return out


def test_10_the_real_shapes_are_recorded_and_pick_as_the_frame_runs(hp):
    shapes = reshape(hp.frame, "run1")
    assert scrubbed({"arn": hp.frame.out["EksArn"]}, hp.frame.run, hp.frame.dep)["arn"] == REAL_EKS
    assert hyperpod.orchestrates(shapes["describe_cluster"], REAL_EKS)
    found = hyperpod.hyperpod_of(shapes["describe_cluster"], shapes["list_cluster_nodes"]["ClusterNodeSummaries"])
    assert found.pick_head(rate=lambda _: None)[0] == CPU
    assert found.pick_worker(gpu=False, tolerations=[], fits=lambda _: None, rate=lambda _: None)[0] == CPU


def test_11_the_reapers_three_unknowns(hp):
    """Task 6 review: whether the tagging API lists the HyperPod cluster as a sagemaker cluster ARN, HyperPod's real
    log-group path, and that the S3 role carries the run's tag; plus the nodes' taint and sagemaker label keys (the
    health-check taint, research 6 item 3)."""
    f = hp.frame
    tagged = f.s.client("resourcegroupstaggingapi").get_resources(
        TagFilters=[{"Key": "gpubox:app", "Values": [f"test-{f.run}"]}], ResourceTypeFilters=["sagemaker:cluster"]
    )["ResourceTagMappingList"]
    groups = [
        g["logGroupName"]
        for g in hf._count(
            f.s.client("logs"),
            "describe_log_groups",
            "logGroups",
            logGroupNamePrefix=f"/aws/sagemaker/Clusters/{f.name}",
        )
    ]
    hp_id = f.hp_arn.rsplit("/", 1)[-1]
    nodes = f._kubectl("get", "nodes")["items"]
    hp.found["reaper"] = {
        "tagging_lists_cluster": [m["ResourceARN"] == f.hp_arn for m in tagged] == [True],
        "log_groups": [g.replace(f.name, "<name>").replace(hp_id, "<id>") for g in groups],
        "log_group_is_expected": groups == [f"/aws/sagemaker/Clusters/{f.name}/{hp_id}"],
        "s3_role_tagged": hp.found.get("s3_role_tagged"),  # read by the ner fixture while the role existed
    }
    hp.found["node_taint_keys"] = sorted({t["key"] for n in nodes for t in n["spec"].get("taints") or []})
    hp.found["node_sagemaker_labels"] = sorted(
        {k for n in nodes for k in n["metadata"]["labels"] if k.startswith("sagemaker.amazonaws.com/")}
    )
    assert hp.found["reaper"]["s3_role_tagged"] is True, hp.found["reaper"]


def cloudwatch_facts(f, wait_s: float = 600) -> dict:
    """The CloudWatch add-on (human 2026-10-27) on a gpubox cluster, read only: its DescribeAddon status within
    about `wait_s`, the application log group's first streams (Fluent Bit wrote), the groups' retention, and where
    its pods run (pool, phase). Counts, codes and pool names only: nothing to scrub."""
    eks, logs, end = f.s.client("eks"), f.s.client("logs"), time.monotonic() + wait_s
    app = spec.cw_log_groups(f.name)[0]
    addon, streams = {}, {}
    while time.monotonic() < end:
        addon = eks.describe_addon(clusterName=f.name, addonName=spec.CLOUDWATCH)["addon"]
        streams = {
            g.rsplit("/", 1)[-1]: len(logs.describe_log_streams(logGroupName=g, limit=5)["logStreams"])
            for g in spec.cw_log_groups(f.name)
        }
        # the human 2026-10-28: Container Insights' pages read the performance group, so it must get written too
        if addon["status"] == "ACTIVE" and streams["application"] and streams["performance"]:
            break
        time.sleep(30)
    groups = logs.describe_log_groups(logGroupNamePrefix=app.rsplit("/", 1)[0] + "/")["logGroups"]
    nodes = {n["metadata"]["name"]: n["metadata"]["labels"] for n in f._kubectl("get", "nodes")["items"]}
    pods = f._kubectl("get", "pods", "--namespace=amazon-cloudwatch")["items"]
    return {
        "status": addon.get("status"),
        "version": addon.get("addonVersion"),
        "issues": [i.get("code") for i in (addon.get("health") or {}).get("issues") or []],
        "streams": streams,
        "retention": {g["logGroupName"].rsplit("/", 1)[-1]: g.get("retentionInDays") for g in groups},
        # ready and restarts, not the phase alone: a crash-looping pod is Running between its exits, and the
        # CloudWatch GPU exporter of 2026-11-26 was read as healthy in exactly such a window
        "pods": sorted(
            {
                (
                    _workload(p),
                    p["status"].get("phase"),
                    nodes.get(p["spec"].get("nodeName"), {}).get(
                        spec.NODEPOOL, "hyperpod" if p["spec"].get("nodeName") else "unscheduled"
                    ),
                    all(c.get("ready") for c in p["status"].get("containerStatuses") or []),
                    sum(c.get("restartCount", 0) for c in p["status"].get("containerStatuses") or []),
                )
                for p in pods
            }
        ),
    }


def _workload(pod: dict) -> str:
    """The DaemonSet or Deployment a pod belongs to (its ReplicaSet's name without the hash)."""
    o = (pod["metadata"].get("ownerReferences") or [{}])[0]
    name = o.get("name", pod["metadata"]["name"])
    return name.rsplit("-", 1)[0] if o.get("kind") == "ReplicaSet" else name


def assert_cloudwatch(found: dict) -> None:
    assert found["status"] == "ACTIVE" and found["streams"]["application"] and found["streams"]["performance"], found
    days = config.LOG_RETENTION_DEFAULT  # the frame's create gives no --log-retention-days; it sets all four groups
    assert found["retention"] == dict.fromkeys(("application", "dataplane", "host", "performance"), days), found
    # Running and Ready, and at most one restart. A pod that keeps failing never reports Ready, which is how the
    # v8.0.1 GPU exporter read, and a crash loop racks up restarts. One restart is what a fresh node really
    # does: on 2026-11-26 two cloudwatch-agent pods had restarted once each, both Ready, while the GPU node
    # joined, and the exporter this guards was Ready with none.
    assert all(phase == "Running" and ready and restarts <= 1 for _, phase, _, ready, restarts in found["pods"]), found


def amp_series(s, endpoint: str) -> int:
    """How many series the Prometheus workspace answers for `up` (a SigV4-signed GET, service aps): 0 until the
    observability add-on's first remote write."""
    import urllib.request

    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    url = endpoint.rstrip("/") + "/api/v1/query?query=up"
    signed = AWSRequest(method="GET", url=url)
    SigV4Auth(s.get_credentials().get_frozen_credentials(), "aps", hf.REGION).add_auth(signed)
    with urllib.request.urlopen(urllib.request.Request(url, headers=dict(signed.headers)), timeout=30) as r:  # noqa: S310
        return len(json.load(r)["data"]["result"])


def test_12_the_observability_addon_is_active_and_prometheus_gets_samples(hp):
    """M4e (human 2026-10-27): a --hyperpod cluster runs AWS's HyperPod observability add-on, ACTIVE, and its
    Prometheus workspace (the stack's, written out through the NAT) answers `up` within about
    10 min. AWS sizes the add-on for a 4xlarge node and the cpu group is ml.m5.xlarge, so a failure here may be room,
    not wiring: the add-on's health issue codes are recorded."""
    f, end = hp.frame, time.monotonic() + 600
    eks, addon, series = f.s.client("eks"), {}, 0
    while time.monotonic() < end:
        addon = eks.describe_addon(clusterName=f.name, addonName=spec.OBSERVABILITY)["addon"]
        if addon["status"] == "ACTIVE" and (series := amp_series(f.s, f.out["AmpEndpoint"])):
            break
        time.sleep(30)
    hp.found["observability"] = {
        "status": addon.get("status"),
        "version": addon.get("addonVersion"),
        "issues": [i.get("code") for i in (addon.get("health") or {}).get("issues") or []],
        "up_series": series,
    }
    assert addon.get("status") == "ACTIVE" and series > 0, hp.found["observability"]


def test_12a_the_cloudwatch_addon_is_active_and_fluent_bit_writes(hp):
    """Every gpubox cluster runs the CloudWatch add-on (human 2026-10-27): ACTIVE, the application and performance log groups get a
    stream within about 10 min, the stack's retention holds, and every add-on pod runs (DaemonSets on HyperPod nodes
    too). The ladder's bare cluster has none."""
    if hp.frame.ladder:
        pytest.skip("the ladder's switch: a bare cluster gets no CloudWatch add-on")
    hp.found["cloudwatch"] = cloudwatch_facts(hp.frame)
    assert_cloudwatch(hp.found["cloudwatch"])
