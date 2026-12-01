"""M4e's add-on ladder (`make test-cluster-hyperpod`, first module; the human's experiment, 2026-10-27): the --hyperpod
cluster was made with the HyperPod chart and groups but none of vpc-cni, kube-proxy, coredns or eks-pod-identity-agent
(spec.ADDONS_SWITCH). Bare, then after each add-on in that order (each step at most STEP_S), it records: whether the
HyperPod nodes are Ready (and their NotReady reason), whether a pod pinned to one gets an IP, whether that pod resolves
`kubernetes.default` and a Service, TCP both ways to a pod on an Auto Mode node, and whether each pod gets Pod Identity
credentials. Answers go to docs/spikes/hp/m4e.json "ladder", scrubbed (bools and reasons only: no name, IP or ID).
After the last add-on the HyperPod rungs need every answer yes. The probe pods are run-labelled, in `default`, deleted
after each step; the Pod Identity role is gpubox-test-<run>-ladder (tagged with the run; the frame and the reaper
delete it)."""

from __future__ import annotations

import json
import time

import pytest

from gpubox.engines import images
from gpubox.targets.cluster import spec
from tests.harness import hyperpod_frame as hf, kube_harness as kh
from tests.integration.hyperpod.conftest import record
from tests.spike import m4e_probe as mp

pytestmark = pytest.mark.network

ORDER = ("vpc-cni", "kube-proxy", "coredns", "eks-pod-identity-agent")  # the human's order
STEP_S = 600  # each step's wait, the add-on's included
NS, SA = mp.NS, "m4e-ladder"
# Run in each probe pod with the other's Service and pod IP: DNS, TCP and Pod Identity's credentials, as booleans or the
# error's type (Pod Identity: the env EKS injects, then one GET of the agent's endpoint with the token)
CHECK = (
    mp.PEER.rsplit("print(", 1)[0]
    + """def creds():
    import os, urllib.request
    uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
    tf = os.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE")
    if not (uri and tf):
        return "not injected"
    try:
        with open(tf) as f:
            req = urllib.request.Request(uri, headers={"Authorization": f.read().strip()})
        with urllib.request.urlopen(req, timeout=10) as r:
            return "AccessKeyId" in json.load(r)
    except Exception as e:
        return type(e).__name__
print(json.dumps({"dns_kubernetes": dns("kubernetes.default.svc"), "dns_peer_service": dns(svc),
                  "tcp_peer_pod": tcp(ip), "tcp_peer_service": tcp(svc), "pod_identity": creds()}))
"""
)


def _admin(f, *args: str, input: bytes | None = None, parse: bool = False, timeout: float = 120):  # noqa: A002
    assert f.cluster is not None
    r = kh._run(
        [kh.KUBECTL, f"--kubeconfig={f.cluster.kubeconfig}", f"--context={f.cluster.admin_context}", *args],
        input=input,
        env=f.env,
        timeout=timeout,
    )
    return json.loads(r.stdout) if parse else r.stdout


def hp_nodes(nodes: list[dict]) -> list[dict]:
    """Each HyperPod node's Ready condition (pure): ready, and when not, its reason and message (cut)."""
    out = []
    for n in nodes:
        if mp._kind(n) != "hyperpod":
            continue
        c = next((c for c in n["status"].get("conditions") or [] if c["type"] == "Ready"), {})
        out.append(
            {
                "ready": c.get("status") == "True",
                **(
                    {}
                    if c.get("status") == "True"
                    else {"reason": c.get("reason"), "message": str(c.get("message") or "")[:300]}
                ),
            }
        )
    return out


@pytest.fixture(scope="module")
def ladder(hp_frame):
    """The ladder's Pod Identity role, its ServiceAccount in `default` and the association (EKS's own API; the
    webhook injects the credentials env into pods made after it); the association is deleted after."""
    f = hp_frame
    if not f.ladder:
        pytest.skip("the ladder runs only on a cluster made with no add-ons: make test-cluster-hyperpod")
    iam, eks = f.s.client("iam"), f.s.client("eks")
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "pods.eks.amazonaws.com"},
                "Action": ["sts:AssumeRole", "sts:TagSession"],
            }
        ],
    }
    role = iam.create_role(
        RoleName=hf.ladder_role(f.run),
        AssumeRolePolicyDocument=json.dumps(trust),
        Tags=[{"Key": "gpubox:app", "Value": f"test-{f.run}"}],
    )["Role"]
    sa = {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": SA, "namespace": NS, "labels": {mp.RUN_LABEL: f.run}},
    }
    _admin(f, "apply", "-f", "-", input=json.dumps(sa).encode())
    assoc = eks.create_pod_identity_association(
        clusterName=f.name, namespace=NS, serviceAccount=SA, roleArn=role["Arn"]
    )["association"]["associationId"]
    try:
        yield f
    finally:
        eks.delete_pod_identity_association(clusterName=f.name, associationId=assoc)
        _admin(f, "delete", "serviceaccount", SA, f"--namespace={NS}", "--ignore-not-found")


def step(f, deadline: float) -> dict:
    """One rung: the two probe pods (made fresh, so the Pod Identity env is injected if the association took),
    waited on until `deadline`, then the checks both ways when both run; the pods are deleted after."""
    docs = mp.probe_manifests(f.run, images.in_region(images.engine("ray-cpu"), hf.REGION).uri, hf.GROUPS["cpu"])
    for d in docs:
        if d["kind"] == "Pod":
            d["spec"]["serviceAccountName"] = SA
    sel = f"--selector={mp.RUN_LABEL}={f.run}"
    out: dict = {}
    try:
        while True:  # try 1: an add-on's restart left Kueue's pod webhook with no endpoints, refusing pod creates
            try:
                _admin(
                    f,
                    "apply",
                    "-f",
                    "-",
                    input=json.dumps({"apiVersion": "v1", "kind": "List", "items": docs}).encode(),
                )
                break
            except RuntimeError as e:
                if time.monotonic() > deadline:
                    out["apply_refused"] = str(e)[-300:]
                    return out
                time.sleep(15)
        while True:
            pods = {p["metadata"]["name"]: p for p in f._kubectl("get", "pods", sel, f"--namespace={NS}")["items"]}
            running = {n for n, p in pods.items() if (p.get("status") or {}).get("phase") == "Running"}
            if len(running) == 2 or time.monotonic() > deadline:
                break
            time.sleep(10)
        out["hp_nodes"] = hp_nodes(f._kubectl("get", "nodes")["items"])
        hp = pods.get("m4e-probe-hp") or {}
        out["hp_pod"] = {
            "phase": (hp.get("status") or {}).get("phase"),
            "ip": bool((hp.get("status") or {}).get("podIP")),
        }
        if (hp.get("status") or {}).get("phase") != "Running":
            out["hp_pod"]["why"] = (
                mp.pod_facts([hp], f._kubectl("get", "events", f"--namespace={NS}")["items"]) if hp else []
            )
        for me, peer in (("m4e-probe-hp", "m4e-probe-auto"), ("m4e-probe-auto", "m4e-probe-hp")):
            ip = (pods.get(peer, {}).get("status") or {}).get("podIP")
            if me not in running:
                out[me] = "not running"
                continue
            try:
                got = _admin(
                    f,
                    "exec",
                    me,
                    f"--namespace={NS}",
                    "--",
                    "python",
                    "-c",
                    CHECK,
                    peer,
                    ip or "0.0.0.0",
                    parse=True,
                    timeout=120,
                )
            except (
                RuntimeError,
                ValueError,
            ) as e:  # a rung's answer, never the ladder's end: the add-ons must all go on
                out[me] = {"exec": type(e).__name__, "error": str(e)[-300:]}
                continue
            out[me] = got if ip else {**got, "tcp_peer_pod": "peer has no IP"}
    finally:
        _admin(f, "delete", "pods,services", sel, f"--namespace={NS}", "--wait=true", "--ignore-not-found", timeout=300)
    return out


def addon(f, name: str, deadline: float) -> dict:
    """The add-on created by the harness (EKS's own API) with the product's request (vpc-cni's network policy: main
    hyperpod try 1 made it bare and the controller stayed off), then its status until ACTIVE or `deadline`."""
    eks = f.s.client("eks")
    eks.create_addon(**spec.addon_request(f.name, name))
    while True:
        a = eks.describe_addon(clusterName=f.name, addonName=name)["addon"]
        if a["status"] in {"ACTIVE", "CREATE_FAILED", "DEGRADED"} and (
            a["status"] == "ACTIVE" or time.monotonic() > deadline
        ):
            break
        if time.monotonic() > deadline:
            break
        time.sleep(15)
    issues = [i.get("code") for i in (a.get("health") or {}).get("issues") or []]
    return {"status": a["status"], "version": a.get("addonVersion"), "issues": issues}


def ok(rung: dict) -> bool:
    """Every answer yes (pure): the HyperPod nodes Ready, its pod with an IP, DNS, TCP and Pod Identity both ways."""
    sides = [rung.get(p) for p in ("m4e-probe-hp", "m4e-probe-auto")]
    return (
        all(n["ready"] for n in rung.get("hp_nodes") or [{"ready": False}])
        and bool((rung.get("hp_pod") or {}).get("ip"))
        and all(isinstance(s, dict) and all(v is True for v in s.values()) for s in sides)
    )


def test_the_add_on_ladder(ladder):
    f = ladder
    out: dict = {}
    try:
        t = time.monotonic()
        out["bare"] = {**step(f, t + STEP_S), "step_s": round(time.monotonic() - t)}
        for name in ORDER:
            t = time.monotonic()
            got = addon(f, name, t + STEP_S)
            out[name] = {"addon": got, **step(f, t + STEP_S), "step_s": round(time.monotonic() - t)}
    finally:
        record("ladder", mp.scrub(out), mp.M4E_JSON)
        # the observability add-on, which the create skips under the switch, by the product's own request (test_hp_cpu
        # checks it goes ACTIVE and its Prometheus workspace gets samples): here, so a failed rung (try 7) still leaves
        # it for the later modules, and a failed create (test_12 reports it) can't mask the ladder's own result
        try:
            f.s.client("eks").create_addon(
                **spec.observability_addon(f.name, f.out),
                tags={"gpubox:app": f"test-{f.run}", "gpubox:deployment": str(f.dep)},
            )
        except Exception as e:  # any create error, recorded beside the ladder
            record("ladder_observability", {"create": type(e).__name__}, mp.M4E_JSON)
    assert ok(out[ORDER[-1]]), out[ORDER[-1]]  # with all four, the rungs that follow need every answer yes
    f._timed("task_governance", f._compute_quota)  # up() skipped it: Kueue runs only once the add-ons are on
    f._room()  # the frame's $0 check, which up() skipped: the nodes were NotReady with no CNI
