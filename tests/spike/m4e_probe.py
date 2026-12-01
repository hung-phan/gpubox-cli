"""The M4e spike's probe (docs/plans/2026-10-27-m4e-cluster-create.md, Task 2): HyperPod on a private EKS Auto Mode
cluster that `gpubox cluster create --name test-<run> --no-gpu --hyperpod ml.m5.xlarge:1` made. AWS reads are read-only (the
read-only test profile); the Kubernetes side reads, plus two run-labelled probe pods and their ClusterIP Services in
`default`, deleted before the probe returns. Answers go into docs/spikes/hp/m4e.json through the HyperPod tier's
`record` (no account, ARN, profile or resource ID; tag values never kept).

    python -m tests.spike.m4e_probe --run <run> --kubeconfig <session kubeconfig>   # S1-S7, the cluster up
    python -m tests.spike.m4e_probe --run <run> --after-delete                     # S6's second half

The kubeconfig is gpubox's own file's copy (0600) in the session's directory; its exec block's profile is the admin
test profile, as the HyperPod tier's frame uses it."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from gpubox.targets.cluster import spec

RUN_LABEL = "gpubox/run"
NS = "default"
CNI_FLOOR = (1, 18, 3)  # [A1]: the VPC CNI version HyperPod needs
AUTO_TAG = "eks:eks-cluster-name"  # try 1's tagging API listed the Auto Mode instances under it (ruling 65)
REPO = Path(__file__).resolve().parents[2]
M4E_JSON = REPO / "docs" / "spikes" / "hp" / "m4e.json"
# The probe pods to Ready: a ray-cpu pull (several GB, through the ECR endpoints; M4d's HyperPod nodes pulled it in
# this VPC) on each node, maybe a new general-purpose node first. Try 1's wait died at kh._run's 600 s default.
POD_S = 25 * 60
_INSTANCE_ID = re.compile(r"i-[0-9a-f]{8,17}")
LIVE = ("pending", "running", "stopping", "stopped")
_IDS = re.compile(r"\b(?:i|vpc|subnet|sg|eni|vpce|ami|nodeclaim)-[0-9a-z]{8,}\b")
_ARNS = re.compile(r"arn:[^\s\"',]+")
_ACCOUNT = re.compile(r"\d{12,}")  # unanchored, as record() refuses (try 1: one stuck to a word)
_FRAME = re.compile(r"gpubox-test-[0-9a-f]{8}-[0-9a-f]{6}")  # a test cluster's name (the run's ID in it)
_PRIVATE_IP = re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
PEER = """import json, socket, sys
svc, ip = sys.argv[1], sys.argv[2]
def dns(h):
    try:
        return bool(socket.getaddrinfo(h, 443))
    except OSError as e:
        return type(e).__name__
def tcp(h):
    try:
        socket.create_connection((h, 8080), timeout=10).close()
        return True
    except OSError as e:
        return type(e).__name__
print(json.dumps({"dns_kubernetes": dns("kubernetes.default.svc"), "dns_peer_service": dns(svc),
                  "tcp_peer_pod": tcp(ip), "tcp_peer_service": tcp(svc)}))
"""


def frame_re(run: str) -> re.Pattern[str]:
    """The run's gpubox-made cluster's name: gpubox-test-<run>-<hex6> (tests/harness/hyperpod_frame.py's FRAME_RE)."""
    return re.compile(rf"gpubox-test-{re.escape(run)}-[0-9a-f]{{6}}")


def _kind(node: dict) -> str:
    labels = node["metadata"].get("labels") or {}
    if labels.get("eks.amazonaws.com/compute-type") == "auto":
        return "auto"
    return "hyperpod" if "sagemaker.amazonaws.com/compute-type" in labels else "other"


def summary(
    nodes: list[dict], pods: list[dict], instances: list[dict], *, subnets: set[str] | frozenset[str] = frozenset()
) -> dict:
    """Where everything runs (pure): each node's kind and type, and for an Auto Mode node (an EC2 instance of this
    account) whether its subnet is one of `subnets` (the stack's private two) and whether it has a public IP; where
    aws-node, kube-proxy and CoreDNS run; the DaemonSets with a pod on an `auto` node; the instances' tag keys."""
    by_id = {i["InstanceId"]: i for i in instances}
    kinds = {n["metadata"]["name"]: _kind(n) for n in nodes}
    rows = []
    for n in nodes:
        inst = by_id.get(str((n.get("spec") or {}).get("providerID") or "").rsplit("/", 1)[-1])
        rows.append(
            {
                "kind": kinds[n["metadata"]["name"]],
                "type": (n["metadata"].get("labels") or {}).get("node.kubernetes.io/instance-type"),
                "subnet_private": None if inst is None else inst.get("SubnetId") in subnets,
                "public_ip": None if inst is None else "PublicIpAddress" in inst,
            }
        )

    def on(app: str) -> list[str]:
        return sorted(
            {
                kinds.get(p["spec"].get("nodeName"), "unscheduled")
                for p in pods
                if (p["metadata"].get("labels") or {}).get("k8s-app") == app
            }
            - {"unscheduled"}
        )

    ds_on_auto = {
        o["name"]
        for p in pods
        if kinds.get(p["spec"].get("nodeName")) == "auto"
        for o in p["metadata"].get("ownerReferences") or []
        if o["kind"] == "DaemonSet"
    }
    return {
        "nodes": rows,
        "aws_node_on": on("aws-node"),
        "kube_proxy_on": on("kube-proxy"),
        "coredns_on": on("kube-dns"),
        "chart_ds_on_auto": sorted(ds_on_auto),
        "instance_tags": sorted({t["Key"] for i in instances for t in i.get("Tags") or []}),
    }


def probe_manifests(run: str, image: str, hp_type: str = "ml.m5.xlarge") -> list[dict]:
    """S4's two probe pods (one on the HyperPod node, one on an Auto Mode node) and a ClusterIP Service each: an HTTP
    server on 8080 inside the pod network only (no hostNetwork, no NodePort or LoadBalancer)."""
    where = {
        "hp": {"node.kubernetes.io/instance-type": hp_type},  # the HyperPod group's type (hyperpod try 7)
        "auto": {"eks.amazonaws.com/compute-type": "auto"},
    }
    docs: list[dict] = []
    for side, selector in where.items():
        name, labels = f"m4e-probe-{side}", {RUN_LABEL: run, "app.kubernetes.io/name": f"m4e-probe-{side}"}
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {"name": name, "namespace": NS, "labels": labels},
                "spec": {
                    "nodeSelector": selector,
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "probe",
                            "image": image,
                            "command": ["python", "-m", "http.server", "8080", "--bind", "0.0.0.0"],
                            "ports": [{"containerPort": 8080}],
                            "resources": {"requests": {"cpu": "100m", "memory": "128Mi"}},
                        }
                    ],
                },
            }
        )
        docs.append(
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": name, "namespace": NS, "labels": labels},
                "spec": {"type": "ClusterIP", "selector": labels, "ports": [{"port": 8080, "targetPort": 8080}]},
            }
        )
    return docs


def version_at_least(version: str, floor: tuple[int, ...]) -> bool:
    """An add-on version (`v1.19.0-eksbuild.1`) at least `floor`."""
    return tuple(int(x) for x in re.findall(r"\d+", version.split("-", 1)[0])[:3]) >= floor


def scrub(obj):
    """`obj` with every ARN, AWS resource ID, repo path and home path replaced (the recorded file is in git)."""
    text = json.dumps(obj)
    # the longer path first: a test HOME can sit under the repo (TMPDIR in .scratch), or the repo under HOME
    for path, mark in sorted(((str(REPO), "<repo>"), (str(Path.home()), "~")), key=lambda p: -len(p[0])):
        text = text.replace(path, mark)
    text = _PRIVATE_IP.sub("<private-ip>", _FRAME.sub("<cluster>", text))
    return json.loads(_ACCOUNT.sub("<account>", _IDS.sub("<id>", _ARNS.sub("<arn>", text))))


def instance_ids(nodes: list[dict]) -> list[str]:
    """The EC2 instance IDs of the Auto Mode nodes (pure), from each one's providerID (`aws:///<az>/i-...`). HyperPod's
    nodes run in SageMaker's account, so they are never described."""
    ids = [str((n.get("spec") or {}).get("providerID") or "").rsplit("/", 1)[-1] for n in nodes if _kind(n) == "auto"]
    return [i for i in ids if _INSTANCE_ID.fullmatch(i)]


def pod_facts(pods: list[dict], events: list[dict]) -> list[dict]:
    """Why each probe pod isn't Ready (pure, no names): its node selector, phase, the conditions that aren't True,
    each container's waiting reason, and the events about it (`kubectl get events`)."""
    out = []
    for p in pods:
        st = p.get("status") or {}
        uid = p["metadata"].get("uid")
        out.append(
            {
                "selector": (p.get("spec") or {}).get("nodeSelector"),
                "phase": st.get("phase"),
                "conditions": [
                    {k: c.get(k) for k in ("type", "reason", "message")}
                    for c in st.get("conditions") or []
                    if c.get("status") != "True"
                ],
                "waiting": [
                    {k: w.get(k) for k in ("reason", "message")}
                    for c in st.get("containerStatuses") or []
                    if (w := (c.get("state") or {}).get("waiting"))
                ],
                "restarts": [
                    {
                        "name": c.get("name"),
                        "count": c["restartCount"],
                        **{k: t.get(k) for k in ("reason", "exitCode", "message")},
                    }
                    for c in st.get("containerStatuses") or []
                    if c.get("restartCount")
                    for t in [(c.get("lastState") or {}).get("terminated") or {}]
                ],
                "events": _events(events, uid),
            }
        )
    return out


def _events(events: list[dict], uid: str | None) -> list[dict]:
    return [
        {k: e.get(k) for k in ("type", "reason", "message", "count")}
        for e in events
        if uid and (e.get("involvedObject") or {}).get("uid") == uid
    ]


def _conditions(obj: dict) -> list[dict]:
    return [
        {k: c.get(k) for k in ("type", "status", "reason", "message")}
        for c in (obj.get("status") or {}).get("conditions") or []
    ]


def node_facts(pods: list[dict], nodes: list[dict], every: list[dict], events: list[dict]) -> list[dict]:
    """Where each pod landed (pure, no names; test-cluster try 2's sandbox failure): its node's type, pool, compute
    type and creation time, the conditions that aren't healthy, allocatable pods against the pods it holds (`every`:
    all namespaces'), and the node's own events."""
    by = {n["metadata"]["name"]: n for n in nodes}
    held: dict[str, int] = {}
    for p in every:
        if n := (p.get("spec") or {}).get("nodeName"):
            held[n] = held.get(n, 0) + 1
    out = []
    for p in pods:
        name = (p.get("spec") or {}).get("nodeName")
        n = by.get(name or "") or {"metadata": {}}
        labels = n["metadata"].get("labels") or {}
        out.append(
            {
                "role": (p["metadata"].get("labels") or {}).get("ray.io/node-type"),
                "node": name is not None,
                "type": labels.get("node.kubernetes.io/instance-type"),
                "pool": labels.get("karpenter.sh/nodepool"),
                "compute_type": labels.get("eks.amazonaws.com/compute-type"),
                "created": n["metadata"].get("creationTimestamp"),
                "allocatable_pods": ((n.get("status") or {}).get("allocatable") or {}).get("pods"),
                "pods_on_node": held.get(name or "", 0),
                "unhealthy": [c for c in _conditions(n) if (c["status"] == "True") != c["type"].endswith("Ready")],
                "events": _events(events, n["metadata"].get("uid")),
            }
        )
    return out


def karpenter_facts(objs: list[dict], events: list[dict]) -> list[dict]:
    """Why Karpenter made no node (pure; try 2's GPU probe): each NodePool, NodeClaim or NodeClass's kind, pool, its
    requirements and limits, the NodeClass's network-policy settings, its status conditions and resources, and the
    events about it."""
    out = []
    for o in objs:
        sp = o.get("spec") or {}
        out.append(
            {
                "kind": o.get("kind"),
                "pool": ((o.get("metadata") or {}).get("labels") or {}).get("karpenter.sh/nodepool"),
                "requirements": sp.get("requirements")
                or ((sp.get("template") or {}).get("spec") or {}).get("requirements"),
                "limits": sp.get("limits"),
                **{k: sp[k] for k in ("networkPolicy", "networkPolicyEventLogs") if k in sp},
                "conditions": _conditions(o),
                "resources": (o.get("status") or {}).get("resources"),
                # main test-cluster try 2: g4dn was tried in one zone only; which zones the NodeClass offers
                **(
                    {"subnet_zones": sorted({x.get("zone", "") for x in (o.get("status") or {}).get("subnets") or []})}
                    if o.get("kind") == "NodeClass"
                    else {}
                ),
                "events": _events(events, (o.get("metadata") or {}).get("uid")),
            }
        )
    return out


def daemonset_facts(daemonsets: list[dict], names: list[str], addons: list[str]) -> list[dict]:
    """Who made each DaemonSet in `names` (pure): its namespace, managed-by label and owners, whether an EKS add-on
    of its name exists (`addons`: list_addons), and the tolerations and node selector that decide where it lands
    (would it run on gpubox's tainted GPU nodes?)."""
    return [
        {
            "name": d["metadata"]["name"],
            "namespace": d["metadata"].get("namespace"),
            "managed_by": (d["metadata"].get("labels") or {}).get("app.kubernetes.io/managed-by"),
            "owners": sorted(o["kind"] for o in d["metadata"].get("ownerReferences") or []),
            "eks_addon": d["metadata"]["name"] in addons,
            "tolerations": [
                {k: x.get(k) for k in ("key", "operator", "effect")}
                for x in d["spec"]["template"]["spec"].get("tolerations") or []
            ],
            "node_selector": d["spec"]["template"]["spec"].get("nodeSelector"),
        }
        for d in daemonsets
        if d["metadata"]["name"] in names
    ]


def resource_kind(arn: str) -> str:
    """`service:type` of an ARN (`ec2:instance`), the only part of a left-over resource S6 keeps."""
    _, _, service, _, _, rest = arn.split(":", 5)
    return f"{service}:{re.split(r'[/:]', rest, maxsplit=1)[0]}"


class Probe:
    """S1-S7 against the run's live cluster; each section recorded on its own, an error recorded in its place."""

    def __init__(self, run: str, kubeconfig: Path | None, image: str | None = None) -> None:
        import yaml

        from tests.harness import kube_harness as kh, testenv
        from tests.integration.aws import t2
        from tests.spike import sm

        self.kh, self.run, self.image = kh, run, image
        self.s = sm.session(read_only=True)  # the STS pin first; every AWS call below is a read
        self.kubeconfig = kubeconfig
        if kubeconfig is None:
            return
        work = kubeconfig.parent
        config = t2.write_config(work / "m4e-aws-config", testenv.aws_config())
        self.env = kh._aws_env(
            work,
            {
                "AWS_PROFILE": sm.ADMIN_PROFILE,
                "AWS_CONFIG_FILE": str(config),
                "AWS_SHARED_CREDENTIALS_FILE": str(testenv.aws_credentials_file()),
                "AWS_REGION": sm.REGION,
                "AWS_DEFAULT_REGION": sm.REGION,
            },
        )
        names = [c for c in self.s.client("eks").list_clusters()["clusters"] if frame_re(run).fullmatch(c)]
        if len(names) != 1:
            raise RuntimeError(f"expected one cluster of run {run}, found {len(names)}")
        self.name = names[0]
        ctx = [
            c["name"]
            for c in yaml.safe_load(kubeconfig.read_text(encoding="utf-8"))["contexts"]
            if c["name"].endswith(f"/{self.name}")
        ]
        if len(ctx) != 1:
            raise RuntimeError(f"{kubeconfig} has no single context for the run's cluster")
        self.context = ctx[0]

    def kubectl(self, *args: str, input: bytes | None = None, parse: bool = True, timeout: float = 600):  # noqa: A002  subprocess's name
        r = self.kh._run(
            [self.kh.KUBECTL, f"--kubeconfig={self.kubeconfig}", f"--context={self.context}", *args],
            input=input,
            env=self.env,
            timeout=timeout,
        )
        return json.loads(r.stdout) if parse else r.stdout.decode()

    def items(self, *what: str) -> list[dict]:
        return self.kubectl("get", *what, "--output=json")["items"]

    def instances(self, ids: list[str]) -> list[dict]:
        """The Auto Mode nodes' instances, described by their IDs (try 1: a tag filter found none)."""
        if not ids:
            return []
        pages = spec.instance_pages(self.s.client("ec2"), InstanceIds=ids)
        return [i for page in pages for r in page["Reservations"] for i in r["Instances"]]

    def subnets(self) -> set[str]:
        out = self.s.client("cloudformation").describe_stacks(StackName=self.name)["Stacks"][0]["Outputs"]
        return set(next(o["OutputValue"] for o in out if o["OutputKey"] == "PrivateSubnets").split(","))

    def s1(self) -> dict:
        hp = self.s.client("sagemaker").describe_cluster(ClusterName=self.name)
        ready = [
            n
            for n in self.items("nodes")
            if _kind(n) == "hyperpod"
            and any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"]["conditions"])
        ]
        return {"create_cluster_accepted": True, "status": hp["ClusterStatus"], "hyperpod_nodes_ready": len(ready)}

    def s2_s3_s5(self) -> dict:
        nodes, pods = self.items("nodes"), self.items("pods", "--all-namespaces")
        s = summary(nodes, pods, self.instances(instance_ids(nodes)), subnets=self.subnets())
        addons = self.s.client("eks").list_addons(clusterName=self.name)["addons"]
        ds = daemonset_facts(self.items("daemonsets", "--all-namespaces"), s["chart_ds_on_auto"], addons)
        kinds = {n["metadata"]["name"]: _kind(n) for n in nodes}
        op = [
            p for p in pods if (p["metadata"].get("labels") or {}).get("app.kubernetes.io/name") == "kuberay-operator"
        ]
        cni = self.s.client("eks").describe_addon(clusterName=self.name, addonName="vpc-cni")["addon"]["addonVersion"]
        return {
            **s,
            "kuberay_operator": [
                {"phase": p["status"].get("phase"), "on": kinds.get(p["spec"].get("nodeName"))} for p in op
            ],
            "vpc_cni": cni,
            "vpc_cni_at_least_1_18_3": version_at_least(cni, CNI_FLOOR),
            "eks_addons": sorted(addons),
            "daemonsets_on_auto": ds,
        }

    def s4_s5(self) -> dict:
        from gpubox.engines import images

        before = {c["metadata"]["name"] for c in self.items("nodeclaims")}
        docs = probe_manifests(self.run, self.image or images.engine("ray-cpu").uri)
        sel = f"--selector={RUN_LABEL}={self.run}"
        out: dict = {}
        try:
            self.kubectl(
                "apply",
                "-f",
                "-",
                "--output=json",
                input=json.dumps({"apiVersion": "v1", "kind": "List", "items": docs}).encode(),
            )
            t = time.monotonic()
            try:
                self.kubectl(
                    "wait",
                    "--for=condition=Ready",
                    "pod",
                    sel,
                    f"--namespace={NS}",
                    f"--timeout={POD_S}s",
                    parse=False,
                    timeout=POD_S + 120,
                )
            except Exception:
                out["not_ready"] = pod_facts(
                    self.items("pods", sel, f"--namespace={NS}"), self.items("events", f"--namespace={NS}")
                )
                raise
            out["ready_s"] = round(time.monotonic() - t)
            pods = {p["metadata"]["name"]: p for p in self.items("pods", sel, f"--namespace={NS}")}
            kinds = {n["metadata"]["name"]: _kind(n) for n in self.items("nodes")}
            for me, peer in (("m4e-probe-hp", "m4e-probe-auto"), ("m4e-probe-auto", "m4e-probe-hp")):
                got = self.kubectl(
                    "exec", me, f"--namespace={NS}", "--", "python", "-c", PEER, peer, pods[peer]["status"]["podIP"]
                )
                out[me] = {"on": kinds.get(pods[me]["spec"]["nodeName"]), **got}
        except Exception as e:  # the pods' facts are the answer: keep them with the error
            out["error"] = f"{type(e).__name__}: {str(e)[-600:]}"
        finally:
            self.kubectl(
                "delete", "pods,services", sel, f"--namespace={NS}", "--wait=true", "--ignore-not-found", parse=False
            )
        new = [c for c in self.items("nodeclaims") if c["metadata"]["name"] not in before]
        out["new_nodeclaims"] = sorted(
            (c["metadata"].get("labels") or {}).get("node.kubernetes.io/instance-type", "?") for c in new
        )
        return out

    def s7(self) -> dict:
        """Each NodeClaim that isn't Ready, with its conditions' reasons and messages: what a node's join lacked."""
        bad = []
        for c in self.items("nodeclaims"):
            conds = (c.get("status") or {}).get("conditions") or []
            if not any(x["type"] == "Ready" and x["status"] == "True" for x in conds):
                bad.append([{k: x.get(k) for k in ("type", "status", "reason", "message")} for x in conds])
        return {"nodeclaims_not_ready": bad}

    def after_delete(self) -> dict:
        """S6, after `gpubox cluster delete`: every resource still tagged with the run's cluster name, by kind."""
        pat = frame_re(self.run)
        pages = (
            self.s.client("resourcegroupstaggingapi")
            .get_paginator("get_resources")
            .paginate(TagFilters=[{"Key": AUTO_TAG}])
        )
        left = sorted(
            resource_kind(m["ResourceARN"])
            for page in pages
            for m in page["ResourceTagMappingList"]
            if any(t["Key"] == AUTO_TAG and pat.fullmatch(t["Value"]) for t in m["Tags"])
        )
        pages = spec.instance_pages(
            self.s.client("ec2"),
            Filters=[
                {"Name": "tag-value", "Values": [f"gpubox-test-{self.run}-*"]},
                {"Name": "instance-state-name", "Values": list(LIVE)},
            ],
        )
        live = sorted(i["InstanceType"] for page in pages for r in page["Reservations"] for i in r["Instances"])
        return {"tagged_left": left, "instances_left": live}  # tagged_left lags the deletes (try 1): Describe decides


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tests.spike.m4e_probe")
    ap.add_argument("--run", required=True, help="the run ID of gpubox cluster create --name test-<run>")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--kubeconfig", type=Path, help="the session's kubeconfig (0600): S1-S7 on the live cluster")
    g.add_argument("--after-delete", action="store_true", help="S6's second half: what outlived the delete")
    ap.add_argument("--image", help="S4's probe pod image (default: the pinned ray-cpu; it needs python)")
    a = ap.parse_args(argv)
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # the test account's .env, as tests/conftest.py loads it
    from tests.integration.hyperpod.conftest import record

    p = Probe(a.run, None if a.after_delete else a.kubeconfig, a.image)
    sections = (
        {"S6_after_delete": p.after_delete}
        if a.after_delete
        else {"S1": p.s1, "S2_S3_S5": p.s2_s3_s5, "S4_S5": p.s4_s5, "S7": p.s7}
    )
    failed = 0
    for section, fn in sections.items():
        t = time.monotonic()
        try:
            answer = fn()
        except Exception as e:  # a section's failure is its answer; the next section still runs
            answer, failed = {"error": f"{type(e).__name__}: {str(e)[-600:]}"}, failed + 1
        failed += "error" in answer and section == "S4_S5"  # S4 keeps its error beside the pods' facts
        answer = scrub({**answer, "probe_s": round(time.monotonic() - t)})
        record(section, answer, M4E_JSON)
        print(section, json.dumps(answer)[:300])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
