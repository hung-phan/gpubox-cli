"""The Kubernetes test harness (M4 plan Task 1; rulings 17, 18 and 23): the guards every harness call passes first, the
one test namespace `gpubox-test`, and the per-session local k3d cluster `gpubox-test` with the real KubeRay operator.

The guards:
- a k3d call touches only the cluster `gpubox-test`, and never one named in GPUBOX_TEST_PROTECTED_K3D (.env);
- a kubectl call names its kubeconfig, context and namespace itself, and the namespace is `gpubox-test`, or the
  operator's `kuberay-system` on a cluster the harness owns only; its words must fit GRAMMAR, an allow list of verbs, `--flag=value` flags and positional shapes;
- on a cluster that isn't the harness's own, the generic kubectl runs only with the namespace-confined kubeconfig, so
  the API server enforces the namespace too; admin credentials serve only the namespace's own lifecycle;
- the namespace is created with the harness's two labels and deleted only when both match this run and its UID is the
  one created (a DeleteOptions UID precondition).

On a gpubox-made test cluster (`frame_cluster`, `confine`), gpubox and the generic kubectl run as the ServiceAccount
`gpubox-test-runner`, whose one Role is inside `gpubox-test` (ruling 23). EKS tests never run on a shared cluster
(human, 2026-11-03).

No child reads or writes your ~/.kube/config or its caches: KUBECONFIG points at nothing, and kubectl's and helm's
caches live beside the harness's own kubeconfig, in pytest's session tmp dir. The k3d API and everything else listens
on 127.0.0.1 only (no load balancer, traefik or servicelb). `python -m tests.harness.kube_harness --reap-leftover <run>`
deletes the namespace a killed k3d run left, when both labels name that run."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from dotenv import find_dotenv, load_dotenv

from tests.harness import testenv

if TYPE_CHECKING:
    from collections.abc import Mapping

NAMESPACE = "gpubox-test"
K3D_CLUSTER = "gpubox-test"
K3D_CONTEXT = f"k3d-{K3D_CLUSTER}"
K3D_NODE = f"k3d-{K3D_CLUSTER}-server-0"
OPERATOR_NAMESPACE_K3D = "kuberay-system"
OWNER_LABEL = "gpubox.test/owner"
RUN_LABEL = "gpubox.test/run"
OWNER = "harness"
PROTECTED_K3D = "GPUBOX_TEST_PROTECTED_K3D"
# The test cluster's Kubernetes minor (1.36), by digest (Docker Hub's index digest of the tag, read 2026-10-22)
K3S_IMAGE = "rancher/k3s:v1.36.5-k3s1@sha256:057cfd5a9d51b89f1f0ee139c28d5d5fdd5aa7ddeac2742a0ba90c6dbc0329bb"
KUBERAY_VERSION = testenv.get("GPUBOX_TEST_K3D_KUBERAY", "1.7.0")
KUBERAY_CHARTS = "https://ray-project.github.io/kuberay-helm/"
K3D, KUBECTL, HELM, DOCKER, AWS = (shutil.which(t) or t for t in ("k3d", "kubectl", "helm", "docker", "aws"))
TAIL = 3000  # the characters of a child's stderr an error quotes
# The generic kubectl's grammar, an allow list (Task 1 fix round 2): each verb the tiers use, the flags it may take
# (only as --flag=value, each at most once) and the shape of its positionals. Anything else is refused, naming the rule.
GRAMMAR: dict[str, tuple[frozenset[str], str]] = {
    "get": (frozenset({"--output", "--selector", "--field-selector", "--ignore-not-found", "--raw"}), "resource"),
    "describe": (frozenset({"--selector"}), "resource"),
    "wait": (frozenset({"--for", "--timeout", "--selector"}), "resource"),
    "delete": (
        frozenset({"--filename", "--raw", "--wait", "--ignore-not-found", "--timeout", "--grace-period"}),
        "resource",
    ),
    "patch": (frozenset({"--type", "--patch"}), "resource"),
    "logs": (frozenset({"--container", "--previous", "--tail", "--timestamps"}), "pod"),
    "exec": (frozenset({"--container", "--stdin"}), "pod"),
    "top": (frozenset({"--containers", "--no-headers"}), "top"),
    "port-forward": (frozenset({"--address", "--pod-running-timeout"}), "forward"),
    "apply": (
        frozenset({"--filename", "--server-side", "--dry-run", "--force-conflicts", "--field-manager", "--output"}),
        "manifest",
    ),
    "create": (frozenset({"--filename", "--output", "--dry-run"}), "manifest"),
    "diff": (frozenset({"--filename", "--server-side"}), "manifest"),
    "explain": (frozenset(), "schema"),
    "auth can-i": (frozenset(), "can-i"),
    "config view": (frozenset({"--minify", "--output"}), "none"),
}
WRITES = frozenset({"apply", "create", "delete", "diff", "patch"})
# The kinds a write may touch: namespaced ones only. No Service: KubeRay makes those, never the harness
NAMESPACED = frozenset(
    {
        "configmap",
        "pod",
        "rayservice",
        "rayjob",
        "raycluster",
        "serviceaccount",
        "role",
        "rolebinding",
        "resourcequota",
        "networkpolicy",
        "deployment",
        "statefulset",  # SGLang on EKS: the copies tier patches its template (old-revision pods)
    }
)
# A server-side dry run (nothing is made) may also name a Service: gpubox expose's manifest is checked that way
DRY_RUN_ONLY = frozenset({"service"})
# A read may name these too (Task 5 reads that the deploy left no Ingress, Gateway or HTTPRoute)
READABLE = NAMESPACED | {"service", "event", "endpointslice", "ingress", "gateway", "httproute"}
ALIASES = {
    "cm": "configmap",
    "po": "pod",
    "sa": "serviceaccount",
    "quota": "resourcequota",
    "netpol": "networkpolicy",
    "networkpolicies": "networkpolicy",
    "deploy": "deployment",
    "svc": "service",
    "ev": "event",
    "ingresses": "ingress",
}
NAME = re.compile(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?")  # an object's name (DNS-1123)
SHAPES = {
    "resource": "one kind or kind/name, plus at most one name",
    "pod": "one pod, by name or pod/name",
    "top": "pod, plus at most one name",
    "forward": "one pod/name or service/name, then one port (:8000)",
    "manifest": "none: the objects come on stdin (--filename=-)",
    "schema": "one kind or field path",
    "can-i": "a verb and a resource",
    "none": "none",
}
CONFINED_CONTEXT = NAMESPACE  # the one context of the namespace-confined kubeconfig (plan Task 8)
RUNNER = "gpubox-test-runner"  # the ServiceAccount gpubox runs as on a test cluster (ruling 23)
# The runner's Role (fix round 1, ruling): exactly what gpubox and the cluster tiers use in the namespace, so it can't touch
# the private-only ResourceQuota, the NetworkPolicy or its own Role, nor create a Service
_READ, _WRITE = ["get", "list", "watch"], ["get", "list", "watch", "create", "patch", "delete"]
RUNNER_RULES = [
    {"apiGroups": [""], "resources": ["configmaps"], "verbs": _WRITE},  # the code ConfigMap
    {
        "apiGroups": [""],
        "resources": ["pods"],
        "verbs": ["get", "list", "watch", "create", "delete"],
    },  # the egress probe
    {"apiGroups": [""], "resources": ["pods/portforward"], "verbs": ["get", "create"]},  # websocket upgrades are GETs
    {
        "apiGroups": [""],
        "resources": ["pods/log", "services", "serviceaccounts", "events", "resourcequotas"],
        "verbs": _READ,
    },
    {"apiGroups": ["ray.io"], "resources": ["rayservices"], "verbs": _WRITE},
    {"apiGroups": ["ray.io"], "resources": ["rayclusters"], "verbs": _READ},
]
# What the runner's Role (core and ray.io only) can't read, and Task 8's no-ingress check reads as admin
ADMIN_READS = (
    "ingresses.networking.k8s.io",
    "gateways.gateway.networking.k8s.io",
    "httproutes.gateway.networking.k8s.io",
    "roles.rbac.authorization.k8s.io",
    "rolebindings.rbac.authorization.k8s.io",
)


class Refused(RuntimeError):  # noqa: N818  the plan's interface name
    """A call the harness's guards refuse: a cluster or namespace that isn't the harness's own."""


@dataclass(frozen=True)
class Cluster:
    """A cluster the harness may call: its kubeconfig file and admin context, and the names its guards refuse (the
    protected k3d clusters on k3d, the protected namespaces on EKS). `owned` is True only for the per-session k3d
    cluster, the one cluster whose operator namespace the harness may touch, and where the generic kubectl may use the
    admin kubeconfig; on any other cluster it uses `confined` (context CONFINED_CONTEXT) or doesn't run."""

    kubeconfig: Path
    admin_context: str
    cluster_name: str
    protected: tuple[str, ...] = field(repr=False)  # never in a traceback or test output
    owned: bool
    confined: Path | None = None  # the namespace-confined kubeconfig (Task 8's confinement setup writes it)
    env: dict[str, str] = field(default_factory=dict, repr=False)  # the admin exec plugin's AWS profile and files


def refuse_protected_k3d(name: str, protected: tuple[str, ...]) -> None:
    """Refuse every k3d cluster but the harness's own, and that one too when it's named protected."""
    if name in protected:
        raise Refused(f"k3d cluster {name} is protected ({PROTECTED_K3D}): the harness never touches it")
    if name != K3D_CLUSTER:
        raise Refused(f"k3d cluster {name} isn't the harness's own ({K3D_CLUSTER}): the harness never touches it")


def refuse_namespace(ns: str, cluster: Cluster, *, operator: bool = False) -> None:
    """Refuse every namespace but `gpubox-test`; `kuberay-system` passes only with `operator` on an owned cluster."""
    if ns in cluster.protected:
        raise Refused(f"namespace {ns} is protected on {cluster.cluster_name}: the harness never touches it")
    if ns == NAMESPACE or (operator and cluster.owned and ns == OPERATOR_NAMESPACE_K3D):
        return
    raise Refused(
        f"namespace {ns!r}: the harness works only in {NAMESPACE} (and {OPERATOR_NAMESPACE_K3D} on its own k3d cluster)"
    )


def owned(ns_doc: dict, run_id: str) -> str:
    """Whose the namespace is, by its two labels: "ours" (this run's), "leftover" (an earlier harness run's) or
    "foreign" (not the harness's)."""
    labels = (ns_doc.get("metadata") or {}).get("labels") or {}
    if labels.get(OWNER_LABEL) != OWNER:
        return "foreign"
    return "ours" if labels.get(RUN_LABEL) == run_id else "leftover"


def new_run() -> str:
    """A run id for RUN_LABEL (a label value)."""
    return secrets.token_hex(4)


def loopback_only(ports: str) -> bool:
    """Whether `docker port`'s listing has bindings, all on 127.0.0.1."""
    lines = [line.strip() for line in ports.splitlines() if line.strip()]
    return bool(lines) and all(line.partition(" -> ")[2].startswith("127.0.0.1:") for line in lines)


def child_env(work: Path | None = None) -> dict[str, str]:
    """The children's environment: KUBECONFIG at nothing, so none reads or writes ~/.kube/config (k3d's cluster delete
    rewrites the default kubeconfig), and with `work`, kubectl's and helm's caches in it rather than the home."""
    env = {**os.environ, "KUBECONFIG": os.devnull}
    if work is not None:
        env["KUBECACHEDIR"] = str(work / "kube-cache")
        env.update({f"HELM_{k}_HOME": str(work / f"helm-{k.lower()}") for k in ("CACHE", "CONFIG", "DATA")})
    return env


def _run(
    argv: list[str],
    *,
    input: bytes | None = None,  # noqa: A002 subprocess.run's name
    check: bool = True,
    timeout: float = 600,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    r = subprocess.run(
        argv, input=input, capture_output=True, timeout=timeout, check=False, env=child_env() if env is None else env
    )
    if check and r.returncode != 0:
        what = " ".join([Path(argv[0]).name, *[a for a in argv[1:] if not a.startswith("-")][:2]])
        raise RuntimeError(f"{what} exited {r.returncode}: {r.stderr.decode(errors='replace').strip()[-TAIL:]}")
    return r


def _kind(word: str) -> str:
    """The kind a word names (`rayservices.ray.io/x`, `svc`, a manifest's `RayService`), singular and lower case."""
    kind = ALIASES.get(k := word.split("/", 1)[0].split(".", 1)[0].lower(), k)
    return kind[:-1] if kind.endswith("s") and kind[:-1] in READABLE else kind


def _target(word: str, kinds: frozenset[str] | set[str]) -> bool:
    """`kind` or `kind/name`, the kind in `kinds`."""
    kind, slash, name = word.partition("/")
    return _kind(kind) in kinds and (not slash or bool(NAME.fullmatch(name)))


def _fits(shape: str, words: list[str], kinds: frozenset[str]) -> bool:
    if shape == "resource":
        return (len(words) == 1 or (len(words) == 2 and "/" not in words[0] and bool(NAME.fullmatch(words[1])))) and (
            _target(words[0], kinds)
        )
    if shape == "pod":
        return len(words) == 1 and bool(NAME.fullmatch(words[0]) or ("/" in words[0] and _target(words[0], {"pod"})))
    if shape == "top":
        return 1 <= len(words) <= 2 and words[0] in {"pod", "pods"} and all(NAME.fullmatch(w) for w in words[1:])
    if shape == "forward":
        return (
            len(words) == 2
            and "/" in words[0]
            and _target(words[0], {"pod", "service"})
            and bool(re.fullmatch(r"\d*:\d+", words[1]))
        )
    if shape == "schema":
        return len(words) == 1 and bool(re.fullmatch(r"[a-z][a-z.]*", words[0]))
    if shape == "can-i":
        return len(words) == 2 and all(re.fullmatch(r"[a-z*][a-z./*-]*", w) for w in words)
    return not words  # manifest, none


def _manifest(verb: str, input: bytes | None, namespace: str, dry_server: bool) -> None:  # noqa: A002
    """A stdin manifest: one JSON object or List, every item an allowed namespaced kind in `namespace`."""
    try:
        doc = json.loads(input or b"")
    except ValueError:
        doc = None
    items = (doc.get("items") if doc.get("kind") == "List" else [doc]) if isinstance(doc, dict) else None
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise Refused(f"kubectl {verb} --filename=-: rule 'manifest': only a JSON object or List on stdin")
    for item in items:
        meta, kind = item.get("metadata") or {}, str(item.get("kind", ""))
        if not isinstance(meta, dict):  # review M6: fails closed, by rule, not with an AttributeError
            raise Refused(f"kubectl {verb} --filename=-: rule 'manifest': {kind}'s metadata isn't a mapping")
        here = meta.get("namespace", namespace) == namespace
        if (
            not re.fullmatch(r"[A-Za-z]+", kind)
            or _kind(kind) not in NAMESPACED | (DRY_RUN_ONLY if dry_server else frozenset())
            or not here
        ):  # no `Pod.x` (review M6)
            raise Refused(
                f"kubectl {verb} --filename=-: rule 'manifest': {item.get('kind')} {meta.get('name')} isn't "
                f"a namespaced kind the harness may write ({', '.join(sorted(NAMESPACED))}) in {namespace}"
            )


def check_words(args: tuple[str, ...], namespace: str, input: bytes | None = None) -> None:  # noqa: A002
    """Refuse `args` unless they fit GRAMMAR; each refusal names its rule."""
    mine = list(args[: args.index("--")] if "--" in args else args)  # what follows `--` runs inside the container
    verb = " ".join(mine[:2]) if " ".join(mine[:2]) in GRAMMAR else (mine[0] if mine else "")
    if verb not in GRAMMAR:
        raise Refused(f"kubectl {' '.join(mine[:2])}: rule 'verb': only {', '.join(sorted(GRAMMAR))}")
    if "--" in args and verb != "exec":
        raise Refused(f"kubectl {verb} --: rule 'separator': only exec takes `--` (its command)")
    allowed, shape = GRAMMAR[verb]
    flags: dict[str, str] = {}
    words = []
    for token in mine[len(verb.split()) :]:
        name, eq, value = token.partition("=")
        if not token.startswith("-"):
            words.append(token)
        elif not (name.startswith("--") and eq):
            raise Refused(f"kubectl {verb} {token}: rule 'flag-form': flags only as --flag=value")
        elif name not in allowed:
            raise Refused(
                f"kubectl {verb} {name}: rule 'flag': {verb} takes only {', '.join(sorted(allowed)) or 'none'}"
            )
        elif name in flags:
            raise Refused(f"kubectl {verb} {name}: rule 'flag-once': each flag at most once")
        else:
            flags[name] = value
    if flags.get("--filename", "-") != "-":
        raise Refused(f"kubectl {verb} --filename={flags['--filename']}: rule 'stdin': only --filename=- (stdin)")
    if flags.get("--output", "").partition("=")[0].endswith("-file"):  # go-template-file and the rest read a local file
        raise Refused(f"kubectl {verb} --output={flags['--output']}: rule 'output': no template file")
    if verb == "port-forward" and flags.get("--address") != "127.0.0.1":
        raise Refused("kubectl port-forward: rule 'loopback': only --address=127.0.0.1")
    if (
        "--raw" in flags
    ):  # get may read the namespace object; delete only what is under it (delete_namespace deletes that)
        under = "*" if verb == "get" else "+"
        plain = re.fullmatch(rf"/api/v1/namespaces/{re.escape(namespace)}(/[a-z0-9][a-z0-9.-]*){under}", flags["--raw"])
        if words or not plain or "secrets" in flags["--raw"].split("/"):  # no %, .., //, ?, trailing slash or Secret
            raise Refused(
                f"kubectl {verb} --raw={flags['--raw']}: rule 'raw': only a plain path under "
                f"/api/v1/namespaces/{namespace}/, and nothing else"
            )
        return
    if "--filename" in flags or shape == "manifest":
        if words or "--filename" not in flags:
            raise Refused(f"kubectl {verb}: rule 'positionals': {SHAPES['manifest']}")
        _manifest(verb, input, namespace, flags.get("--dry-run") == "server")
        return
    if not _fits(shape, words, NAMESPACED if verb in WRITES else READABLE):
        raise Refused(
            f"kubectl {verb} {' '.join(words)}: rule 'positionals': {SHAPES[shape]}, of "
            f"{', '.join(sorted(NAMESPACED if verb in WRITES else READABLE))}"
        )


def _credentials(cluster: Cluster, operator: bool) -> tuple[Path, str]:
    """The kubeconfig and context a generic call uses: admin for the operator's namespace (our own cluster only), else
    the namespace-confined one when there is one, else admin on our own k3d cluster; on any other cluster, none."""
    if operator and cluster.owned:
        return cluster.kubeconfig, cluster.admin_context
    if cluster.confined is not None:
        return cluster.confined, CONFINED_CONTEXT
    if cluster.owned:
        return cluster.kubeconfig, cluster.admin_context
    raise Refused(
        f"kubectl on {cluster.cluster_name}: rule 'credentials': on a cluster that isn't the harness's own, "
        "the generic kubectl runs only with the namespace-confined kubeconfig (Task 8's confinement setup)"
    )


def _argv(
    cluster: Cluster,
    args: tuple[str, ...],
    namespace: str,
    *,
    operator: bool = False,
    input: bytes | None = None,  # noqa: A002
) -> list[str]:
    refuse_namespace(namespace, cluster, operator=operator)
    check_words(args, namespace, input)
    kubeconfig, context = _credentials(cluster, operator)
    return [KUBECTL, f"--kubeconfig={kubeconfig}", f"--context={context}", f"--namespace={namespace}", *args]


def kubectl_argv(cluster: Cluster, *args: str, namespace: str, operator: bool = False) -> list[str]:
    """The kubectl command line for `args` on `cluster` in `namespace`, after the guards: a long-running child (a
    port-forward) starts from it. A stdin manifest needs kubectl(), which shows the guards its input."""
    return _argv(cluster, args, namespace, operator=operator)


def kubectl(
    cluster: Cluster,
    *args: str,
    namespace: str,
    input: bytes | None = None,  # noqa: A002 the plan's interface
    check: bool = True,
    operator: bool = False,
    timeout: float = 600,
) -> subprocess.CompletedProcess[bytes]:
    """kubectl `args` on `cluster` in `namespace`, after the guards (kubectl_argv's, with the stdin manifest read)."""
    return _run(
        _argv(cluster, args, namespace, operator=operator, input=input),
        input=input,
        check=check,
        timeout=timeout,
        env=child_env(cluster.kubeconfig.parent),
    )


# Review M6: the only verbs admin kubectl runs; pyrefly refuses any other at the call
AdminVerb = Literal["apply", "config", "create", "delete", "get", "label", "patch"]


def _admin_argv(cluster: Cluster, verb: AdminVerb, *args: str) -> list[str]:
    refuse_namespace(NAMESPACE, cluster)
    return [
        KUBECTL,
        f"--kubeconfig={cluster.kubeconfig}",
        f"--context={cluster.admin_context}",
        f"--namespace={NAMESPACE}",
        verb,
        *args,
    ]


def _aws_env(work: Path, aws: dict[str, str]) -> dict[str, str]:
    """child_env(work) for an admin call; with `aws` (the EKS admin's profile and files), none of the shell's own AWS
    credentials or role variables, which botocore would take over that profile."""
    if not aws:
        return child_env(work)
    from tests.harness.helpers import NO_AWS

    return {k: v for k, v in child_env(work).items() if k not in NO_AWS} | aws


def _admin(
    cluster: Cluster,
    verb: AdminVerb,
    *args: str,
    input: bytes | None = None,  # noqa: A002
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """Admin kubectl, for the namespace's own lifecycle only (namespace_doc, create_namespace, delete_namespace) and Task
    8's confinement setup: each passes a fixed argv it builds itself, never a caller's words."""
    return _run(
        _admin_argv(cluster, verb, *args),
        input=input,
        check=check,
        env=_aws_env(cluster.kubeconfig.parent, cluster.env),
    )


def delete_if_uid(cluster: Cluster, uid: str, *, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    """DELETE `gpubox-test` with a DeleteOptions UID precondition: the API server refuses (409) another UID."""
    body = {"apiVersion": "v1", "kind": "DeleteOptions", "preconditions": {"uid": uid}}
    return _admin(
        cluster,
        "delete",
        f"--raw=/api/v1/namespaces/{NAMESPACE}",
        "--filename=-",
        input=json.dumps(body).encode(),
        check=check,
    )


def namespace_doc(cluster: Cluster) -> dict | None:
    """The `gpubox-test` Namespace object, or None when there is none."""
    r = _admin(cluster, "get", "namespace", NAMESPACE, "--output=json", check=False)
    if r.returncode == 0:
        return json.loads(r.stdout)
    if b"NotFound" in r.stderr:
        return None
    raise RuntimeError(f"kubectl get namespace {NAMESPACE} exited {r.returncode}: {r.stderr.decode()[-TAIL:]}")


def create_namespace(cluster: Cluster, run_id: str) -> str:
    """Create `gpubox-test` with both labels (create, never apply) and return its UID. One that exists already is left
    as it is: a foreign one is refused for a human to look at, an earlier run's is refused with the reap command."""
    doc = {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {"name": NAMESPACE, "labels": {OWNER_LABEL: OWNER, RUN_LABEL: run_id}},
    }
    # one create that carries the labels: a run killed between a create and a label would leave a namespace no run owns
    r = _admin(cluster, "create", "--filename=-", "--output=json", input=json.dumps(doc).encode(), check=False)
    if r.returncode == 0:
        return json.loads(r.stdout)["metadata"]["uid"]
    if b"AlreadyExists" not in r.stderr:
        raise RuntimeError(f"kubectl create namespace {NAMESPACE} exited {r.returncode}: {r.stderr.decode()[-TAIL:]}")
    found = namespace_doc(cluster) or {}
    verdict = owned(found, run_id)
    if verdict == "foreign":
        raise Refused(
            f"namespace {NAMESPACE} exists on {cluster.cluster_name} without the harness's label "
            f"{OWNER_LABEL}={OWNER}: it isn't the harness's, so it is left as it is for a human to look at"
        )
    if verdict == "leftover":
        run = found["metadata"]["labels"].get(RUN_LABEL, "")
        raise Refused(
            f"namespace {NAMESPACE} is left from the harness's run {run}: `python -m tests.harness.kube_harness "
            f"--reap-leftover {run}` deletes it (both labels checked), then "
            "run again"
        )
    return found["metadata"]["uid"]


def delete_namespace(cluster: Cluster, uid: str, run_id: str, deadline_s: int = 600) -> None:
    """Delete `gpubox-test` when both labels name `run_id` and its UID is `uid` (the API server checks the UID again: a
    DeleteOptions precondition), then wait until it's gone; past `deadline_s` raise, naming what holds it."""
    found = namespace_doc(cluster)
    if found is None:
        return
    if owned(found, run_id) != "ours" or found["metadata"]["uid"] != uid:
        raise Refused(f"namespace {NAMESPACE} isn't run {run_id}'s (uid {uid}): left as it is")
    end = time.monotonic() + deadline_s
    if (found.get("status") or {}).get("phase") != "Terminating":  # a second delete of a terminating one is a Conflict
        # the RayServices first, while new objects may still be made here: with GCS fault tolerance KubeRay's
        # redis-cleanup finalizer runs a Job, which a Terminating namespace refuses (three holds, 2026-10-30)
        # as admin, as the namespace's own lifecycle: the runner's kubeconfig lacks the frame's AWS profile files
        # (hold of 2026-10-30: ProfileNotFound)
        listed = _admin(cluster, "get", "rayservice", "--output=name", check=False)
        err = listed.stderr.decode(errors="replace")
        if listed.returncode and "doesn't have a resource type" not in err:  # only no KubeRay CRDs means none to drop
            raise RuntimeError(f"listing the RayServices in {NAMESPACE} before its delete failed: {err.strip()[:300]}")
        names = listed.stdout.decode().split() if listed.returncode == 0 else []
        print(f"delete_namespace: dropping {names or 'no RayServices'} first", flush=True)
        for name in names:
            kind, _, obj = name.partition("/")
            if kind != "rayservice.ray.io" or not NAME.fullmatch(obj):
                raise Refused(f"kubectl listed {name!r} as a RayService: left as it is")
            _admin(cluster, "delete", f"rayservice.ray.io/{obj}", "--wait=false", "--ignore-not-found=true")
        while names and _admin(cluster, "get", "raycluster", "--output=name").stdout.strip():
            if time.monotonic() > end:
                raise RuntimeError(
                    f"the RayClusters in {NAMESPACE} are still there {deadline_s} s after their RayServices' delete"
                )
            time.sleep(5)
        delete_if_uid(cluster, uid)
    while (found := namespace_doc(cluster)) is not None:
        if time.monotonic() > end:
            raise RuntimeError(
                f"namespace {NAMESPACE} is still there {deadline_s} s after its delete: finalizers "
                f"{(found.get('spec') or {}).get('finalizers')}, conditions "
                f"{(found.get('status') or {}).get('conditions')}"
            )
        time.sleep(2)


def _private(path: Path, data: bytes) -> None:
    """Write `data` to a new file only you can read (0600 from its creation)."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as fh:
        fh.write(data)


def _registries(path: Path) -> None:
    """k3s's registries.yaml for the DLC registry, with one read-only ECR token, in a frame of its own so no traceback
    of a later step holds the token (tests/harness/engines_local.py's M7)."""
    from gpubox.engines import images
    from tests.harness import engines_local

    registry = images.engine("ray-cpu").uri.split("/", 1)[0]  # ray-cuda's registry is the same
    user, password = engines_local.ecr_token(registry)
    _private(path, json.dumps({"configs": {registry: {"auth": {"username": user, "password": password}}}}).encode())


def k3d_cluster(work: Path) -> Cluster:
    """The running k3d cluster `gpubox-test`, its kubeconfig written (0600) into `work`."""
    protected = testenv.names(PROTECTED_K3D)
    refuse_protected_k3d(K3D_CLUSTER, protected)
    kubeconfig = work / "kubeconfig"
    _private(kubeconfig, _run([K3D, "kubeconfig", "get", K3D_CLUSTER]).stdout)
    return Cluster(kubeconfig, K3D_CONTEXT, K3D_CLUSTER, protected, owned=True)


def k3d_up(work: Path) -> Cluster:
    """Create the k3d cluster `gpubox-test` (pytest's session tmp dir is `work`): its API on a free 127.0.0.1 port, no
    load balancer, traefik or servicelb, the pinned k3s image, and the DLC registry's read-only ECR token, which k3d
    copies into the node container, where it stays until k3d_down (review M14); the host copy is removed at once. A
    cluster that exists already is left as it is (another session's, or a killed one's)."""
    refuse_protected_k3d(K3D_CLUSTER, testenv.names(PROTECTED_K3D))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    registries = work / "registries.yaml"
    _registries(registries)
    try:
        r = _run(
            [
                K3D,
                "cluster",
                "create",
                K3D_CLUSTER,
                "--image",
                K3S_IMAGE,
                "--api-port",
                f"127.0.0.1:{port}",
                "--no-lb",
                "--wait",
                "--timeout",
                "300s",
                "--k3s-arg",
                "--disable=traefik@server:0",
                "--k3s-arg",
                "--disable=servicelb@server:0",
                "--registry-config",
                str(registries),
                "--kubeconfig-update-default=false",
                "--kubeconfig-switch-context=false",
            ],
            check=False,
            timeout=900,
        )
    finally:
        registries.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"k3d cluster create {K3D_CLUSTER} exited {r.returncode} and was left as it is (if it "
            "exists already, another k3d session runs or a killed one left it: `k3d cluster delete "
            f"{K3D_CLUSTER}` once none runs): {r.stderr.decode(errors='replace')[-TAIL:]}"
        )
    try:
        cluster = k3d_cluster(work)
        ports = _run([DOCKER, "port", K3D_NODE]).stdout.decode()
        if not loopback_only(ports):
            raise Refused(f"the k3d node publishes beyond 127.0.0.1 ({ports.strip()!r}): the cluster is deleted")
    except BaseException:
        k3d_down()
        raise
    return cluster


def k3d_down() -> None:
    """Delete the k3d cluster `gpubox-test`, and only it."""
    refuse_protected_k3d(K3D_CLUSTER, testenv.names(PROTECTED_K3D))
    _run([K3D, "cluster", "delete", K3D_CLUSTER], timeout=600)


def k3d_pull(image: str) -> None:
    """Pull `image` into the k3d node's containerd ahead of a test (its CRI reads the node's registries.yaml token), so
    a pod on it starts in seconds; on `gpubox-test`'s own node only."""
    refuse_protected_k3d(K3D_CLUSTER, testenv.names(PROTECTED_K3D))
    _run([DOCKER, "exec", K3D_NODE, "crictl", "pull", image], timeout=1800)


def install_kuberay(cluster: Cluster, version: str, extra: tuple[str, ...] = ()) -> None:
    """The KubeRay operator `version` from its public Helm chart into `kuberay-system`, on a cluster the harness owns
    only (the k3d cluster, the HyperPod frame's). The 1.7.0 chart's default featureGates already turn
    RayServiceIncrementalUpgrade on (the test cluster's setting); a --set on one item of that list replaces the whole
    list and breaks the chart's templates (docs/spikes/m4/k3d-results.md), so no value is set. `extra`: more helm
    flags (the frame's --post-renderer, which swaps the image for its ECR copy)."""
    refuse_namespace(OPERATOR_NAMESPACE_K3D, cluster, operator=True)
    _run(
        [
            HELM,
            "install",
            "kuberay-operator",
            "kuberay-operator",
            "--repo",
            KUBERAY_CHARTS,
            "--version",
            version,
            "--namespace",
            OPERATOR_NAMESPACE_K3D,
            "--create-namespace",
            "--kubeconfig",
            str(cluster.kubeconfig),
            "--kube-context",
            cluster.admin_context,
            "--wait",
            "--timeout",
            "10m",
            *extra,
        ],
        timeout=900,
        env=_aws_env(cluster.kubeconfig.parent, cluster.env),
    )


def frame_cluster(work: Path, kubeconfig: Path, context: str, env: dict[str, str] | None = None) -> Cluster:
    """The per-session HyperPod frame's EKS cluster (tests/harness/hyperpod_frame.py), which the harness owns as it owns its
    k3d cluster: its kubeconfig (0600, in `work`, never ~/.kube/config) and context, `env` the exec plugin's AWS
    profile and files. Owned, so KubeRay may go into kuberay-system; gpubox still runs confined to gpubox-test."""
    if kubeconfig.parent != work or kubeconfig.stat().st_mode & 0o077:
        raise Refused("the frame's kubeconfig must be a 0600 file in the session's own directory")
    return Cluster(kubeconfig, context, context.rsplit("/", 1)[-1], (), owned=True, env=env or {})


def confined_kubeconfig(cluster: Cluster, work: Path) -> Path:
    """A 0600 kubeconfig in `work` with one context, CONFINED_CONTEXT, on the admin context's own cluster entry (its
    name, server and CA, so gpubox's pin matches), as RUNNER with a one-hour TokenRequest token, in `gpubox-test`.
    Called again, it rewrites the file with a fresh token."""
    (entry,) = json.loads(_admin(cluster, "config", "view", "--minify", "--raw", "--output=json").stdout)["clusters"]
    token = _admin(cluster, "create", "token", RUNNER, "--duration=1h").stdout.decode().strip()
    doc = {
        "apiVersion": "v1",
        "kind": "Config",
        "clusters": [entry],
        "users": [{"name": RUNNER, "user": {"token": token}}],
        "contexts": [
            {"name": CONFINED_CONTEXT, "context": {"cluster": entry["name"], "user": RUNNER, "namespace": NAMESPACE}}
        ],
        "current-context": CONFINED_CONTEXT,
    }
    path = work / "confined-kubeconfig"
    _private(path, json.dumps(doc).encode())
    return path


def rules_of(rights) -> list[dict]:
    """A Role's rules that grant exactly `rights`, (verb, resource) pairs named as preflight.RIGHTS names them:
    `kind`, `kind.group` or `kind/subresource`."""
    verbs: dict[tuple[str, str], list[str]] = {}
    for verb, resource in rights:
        kind, slash, sub = resource.partition("/")
        name, _, group = kind.partition(".")
        verbs.setdefault((group, name + slash + sub), []).append(verb)
    return [{"apiGroups": [g], "resources": [r], "verbs": v} for (g, r), v in verbs.items()]


INGRESS_POLICY = "gpubox-test-ingress"


def ingress_policy(cluster: Cluster, run_id: str) -> dict:
    """confine's run-labelled NetworkPolicy INGRESS_POLICY: ingress to `gpubox-test` only from itself and the KubeRay
    operator's namespace (found by an admin read)."""
    found = json.loads(
        _admin(
            cluster,
            "get",
            "deployments",
            "--all-namespaces",
            "--output=json",
            "--selector=app.kubernetes.io/name=kuberay-operator",
        ).stdout
    )["items"]
    operator = {d["metadata"]["namespace"] for d in found}
    if len(operator) != 1:
        raise RuntimeError(f"found the KubeRay operator in {len(operator)} namespaces, not one")
    sources = [
        {"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": ns}}} for ns in (NAMESPACE, *operator)
    ]
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": INGRESS_POLICY, "namespace": NAMESPACE, "labels": {OWNER_LABEL: OWNER, RUN_LABEL: run_id}},
        "spec": {"podSelector": {}, "policyTypes": ["Ingress"], "ingress": [{"from": sources}]},
    }


def confine(cluster: Cluster, run_id: str, rules: list[dict] | None = None, *, gpus: int = 0) -> Cluster:
    """Ruling 23, as admin inside `gpubox-test` only: the ServiceAccount RUNNER, its Role (`rules`, RUNNER_RULES by
    default) and RoleBinding, the private-only ResourceQuota (no LoadBalancer or NodePort, `gpus` GPUs), and a
    NetworkPolicy that admits ingress only from `gpubox-test` and the KubeRay operator's namespace (found by a read;
    test-harness safety: whether the cluster enforces it isn't checked). All run-labelled. Returns `cluster` with the
    confined kubeconfig, once a read outside the namespace under it is Forbidden."""
    meta = {"namespace": NAMESPACE, "labels": {OWNER_LABEL: OWNER, RUN_LABEL: run_id}}
    rbac = "rbac.authorization.k8s.io"
    items = [
        {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": RUNNER, **meta}},
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "Role",
            "metadata": {"name": RUNNER, **meta},
            "rules": RUNNER_RULES if rules is None else rules,
        },
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "RoleBinding",
            "metadata": {"name": RUNNER, **meta},
            "subjects": [{"kind": "ServiceAccount", "name": RUNNER, "namespace": NAMESPACE}],
            "roleRef": {"apiGroup": rbac, "kind": "Role", "name": RUNNER},
        },
        {
            "apiVersion": "v1",
            "kind": "ResourceQuota",
            "metadata": {"name": "private-only", **meta},
            "spec": {
                "hard": {"services.loadbalancers": "0", "services.nodeports": "0", "requests.nvidia.com/gpu": str(gpus)}
            },
        },
        ingress_policy(cluster, run_id),
    ]
    _admin(
        cluster,
        "create",
        "--filename=-",
        input=json.dumps({"apiVersion": "v1", "kind": "List", "items": items}).encode(),
    )
    confined = confined_kubeconfig(cluster, cluster.kubeconfig.parent)
    # the self-check: a read in `default` as the runner (never a write outside gpubox-test) is Forbidden
    r = _run(
        [
            KUBECTL,
            f"--kubeconfig={confined}",
            f"--context={CONFINED_CONTEXT}",
            "--namespace=default",
            "get",
            "rayservices",
            "--output=name",
        ],
        check=False,
        env=child_env(cluster.kubeconfig.parent),
    )
    if r.returncode == 0 or b"Forbidden" not in r.stderr:
        raise Refused(f"{RUNNER} isn't confined to {NAMESPACE}: a read in default wasn't Forbidden")
    return replace(cluster, confined=confined)


def admin_names(cluster: Cluster, kind: str) -> list[str] | None:
    """The names of `kind` (one of ADMIN_READS) in `gpubox-test`, read as admin; None when the API serves no such
    kind."""
    if kind not in ADMIN_READS:
        raise Refused(f"admin_names reads only {', '.join(ADMIN_READS)}")
    r = _admin(cluster, "get", kind, "--output=json", check=False)
    if b"the server doesn't have a resource type" in r.stderr:
        return None
    if r.returncode:
        raise RuntimeError(f"kubectl get {kind} exited {r.returncode}: {r.stderr.decode(errors='replace')[-TAIL:]}")
    return sorted(i["metadata"]["name"] for i in json.loads(r.stdout)["items"])


def node(cluster: Cluster, name: str) -> dict | None:
    """The Node `name`, read as admin, or None when it's gone (Task 10 records when Karpenter removes one)."""
    if not NAME.fullmatch(name):
        raise Refused(f"node {name!r}: not an object name")
    r = _admin(cluster, "get", f"node/{name}", "--output=json", check=False)
    if r.returncode == 0:
        return json.loads(r.stdout)
    if b"NotFound" in r.stderr:
        return None
    raise RuntimeError(f"kubectl get node exited {r.returncode}: {r.stderr.decode(errors='replace')[-TAIL:]}")


LABEL_KEY = re.compile(r"([a-z0-9.-]+/)?[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?")
LABEL_VALUE = re.compile(r"([A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?)?")


def label_node(cluster: Cluster, name: str, labels: Mapping[str, str | None]) -> dict[str, str | None]:
    """Set the Node `name`'s `labels` (None removes one), as admin, on the per-session k3d cluster only (M4c Task 3's
    HyperPod-shaped node); returns each key's old value (None: it had none), which label_node takes back to restore."""
    if not cluster.owned:
        raise Refused("label_node runs on the harness's own k3d cluster only")
    if not NAME.fullmatch(name) or not all(
        LABEL_KEY.fullmatch(k) and LABEL_VALUE.fullmatch(v or "") for k, v in labels.items()
    ):
        raise Refused(f"node {name!r} or labels {labels!r}: not an object name, label key or value")
    found = node(cluster, name)
    if found is None:
        raise RuntimeError(f"node {name} isn't there")
    old = {k: found["metadata"].get("labels", {}).get(k) for k in labels}
    words = [f"{k}-" if v is None else f"{k}={v}" for k, v in labels.items()]  # each checked above
    _admin(cluster, "label", f"node/{name}", "--overwrite", *words)
    return old


def node_capacity(cluster: Cluster, name: str, resources: Mapping[str, int | None]) -> None:
    """Advertise `resources` (extended resources, a count each; None removes one) in the Node `name`'s status capacity,
    as a device plugin would (the kubelet copies them to allocatable), as admin, on the per-session k3d cluster only
    ([eks] partition's fake MIG slice)."""
    if not cluster.owned:
        raise Refused("node_capacity runs on the harness's own k3d cluster only")
    if not NAME.fullmatch(name) or not all(
        LABEL_KEY.fullmatch(k) and "/" in k and (v is None or type(v) is int) for k, v in resources.items()
    ):
        raise Refused(f"node {name!r} or resources {resources!r}: not an object name, extended resource or count")
    body = json.dumps({"status": {"capacity": {k: None if v is None else str(v) for k, v in resources.items()}}})
    _admin(cluster, "patch", f"node/{name}", "--subresource=status", "--type=merge", f"--patch={body}")


def reap_leftover(cluster: Cluster, run_id: str) -> bool:
    """Delete the `gpubox-test` that run `run_id` left (both labels must name it), and wait until it's gone; False
    when there is none."""
    found = namespace_doc(cluster)
    if found is None:
        return False
    delete_namespace(cluster, found["metadata"]["uid"], run_id)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tests.harness.kube_harness", description=__doc__.split("\n", 1)[0])
    p.add_argument(
        "--reap-leftover",
        metavar="RUN",
        required=True,
        help=f"delete the {NAMESPACE} namespace that harness run RUN left (both labels checked)",
    )
    args = p.parse_args(argv)
    load_dotenv(
        find_dotenv(usecwd=True), override=False
    )  # .env's protected k3d clusters, as tests/conftest.py loads it
    with tempfile.TemporaryDirectory(prefix="gpubox-reap-") as work:
        cluster = k3d_cluster(Path(work))
        gone = reap_leftover(cluster, args.reap_leftover)
    print(f"namespace {NAMESPACE} of run {args.reap_leftover} deleted" if gone else f"no namespace {NAMESPACE} found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
