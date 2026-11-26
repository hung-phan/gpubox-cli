"""The product's kubectl runner for the EKS target: every call names its context and namespace, manifests go in on stdin
(never argv), and a failure has one code with a fix that names what the person's own access lacks (no RBAC, gate or Ray
auth on EKS: privacy is ClusterIP plus a port-forward on 127.0.0.1)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess  # noqa: S404  kubectl, argv only, never a shell
from dataclasses import dataclass
from pathlib import Path

from gpubox.config import CONTEXT_RE, NAMESPACE_RE
from gpubox.errors import GpuboxError
from gpubox.escape import cut
from gpubox.targets.aws_session import scrub

KUBECTL = "kubectl"  # only Kube.argv, cluster_of and client_version name it
ARN_RE = re.compile(r"arn:aws[a-z-]*:eks:(?P<region>[a-z0-9-]+):(?P<account>\d{12}):cluster/(?P<name>[\w.-]+)\Z")
_FORBIDDEN = re.compile(r'cannot (\w+) resource "([^"]+)"')
_IDS = re.compile(r"arn:aws[\w+=,.@:/-]*|\b\d{12}\b")  # an ARN-named context (aws eks update-kubeconfig's default)
_CAUSE_LIMIT = 300


def shown_context(context: str) -> str:
    """A context as a fix text shows it: ARNs and account IDs scrubbed, any other name as it is, so the fix can be
    copied (scrub would also turn a context named gpubox-... into <name>)."""
    return _IDS.sub("<arn>", context)


def classify(stderr: str, *, what: str, kube: Kube | str) -> GpuboxError:
    """The one structured error for a failed kubectl call; the cause is scrubbed of ARNs and account IDs."""
    # a context is often the cluster ARN (aws eks update-kubeconfig), so it is scrubbed like the stderr
    named, ns = (kube, None) if isinstance(kube, str) else (kube.context, kube.namespace)
    ctx, last = shown_context(named), stderr.strip().splitlines()[-1:]
    in_ns, at_ns = (f" in {ns}", f" -n {ns}") if ns else ("", "")
    if "Forbidden" in stderr:
        verb, resource = m.groups() if (m := _FORBIDDEN.search(stderr)) else ("do this to", "the resource")
        code, fix = (
            "forbidden",
            (
                f"your kube identity on {ctx} can't {verb} {resource}{in_ns}; ask your cluster admin for that right{in_ns}"
            ),
        )
    # "error: EOF" as the last line (a warning may come first): kubectl's own login prompt for a user with no
    # credentials, read from the closed stdin (_spawn)
    elif "getting credentials" in stderr or "exec plugin" in stderr or last == ["error: EOF"]:
        code, fix = (
            "kube-credentials",
            (
                "give the context's kubeconfig user working credentials: refresh what its exec plugin uses (for EKS, "
                "the AWS profile behind aws eks get-token); kubectl runs here with no terminal, so it can't answer a "
                "login prompt"
            ),
        )
    elif re.search(r'context "[^"]*" does not exist|no context exists|cannot locate context', stderr):
        code, fix = (
            "context-missing",
            (
                "add the context to your kubeconfig (for EKS: aws eks update-kubeconfig --name <cluster> "
                "--alias <short-name>)"
            ),
        )
    elif re.search(r"Unable to connect|i/o timeout|connection refused|was refused|no such host", stderr):
        code, own = "cluster-unreachable", route(named) if isinstance(kube, Kube) else None
        # an ARN stays out of the fix: fixes reach events and gpubox ui, which carry no ARN (spec 6)
        why = " (<arn>: your context's EKS ARN, which gpubox keeps out of its events)" if "<arn>" in ctx else ""
        fix = (
            f"run gpubox status -d {own.dep} --json (its tunnel and SSM instance), then retry: each command opens its "
            f"own tunnel; `gpubox cluster tunnel -d {own.dep}` in your own terminal shows why one fails"
            if own is not None
            else f"check the context: kubectl --context {ctx} get rayservices{at_ns}{why}"
        )
    else:
        code, fix = "kubectl-failed", "rerun; if it repeats, this is a gpubox bug: report it with this cause"
    return GpuboxError("preflight", code, f"could not {what}: {cut(scrub(stderr.strip()), _CAUSE_LIMIT)}", fix)


_ROUTES: dict[str, object] = {}  # each context's gpubox-made cluster tunnel (tunnel.Route), or None, per process


def route(context: str):
    """The gpubox-made cluster's tunnel.Route that `context` reaches through 127.0.0.1, else None; read once per
    process (its kubeconfig entry and the clusters' ledgers). An entry that can't be read is None: kubectl's own call
    then says why."""
    if context not in _ROUTES:
        from gpubox.targets.cluster.tunnel import Route  # lazy: a gpubox-made cluster's tunnel, as doctor reads it

        try:
            entry = cluster_of(context)
        except GpuboxError:
            _ROUTES[context] = None
        else:
            _ROUTES[context] = Route.of(entry["cluster_arn"], entry["cluster_server"])
    return _ROUTES[context]


def reach(context: str) -> None:
    """A gpubox-made cluster's API through a tunnel that answers, opened for this command when none does (trial 15:
    a tunnel the agent held in its background shell went stale while it waited for the approval)."""
    if (r := route(context)) is not None:
        r.ensure()


def reopen(context: str, stderr: bytes) -> bool:
    """A failed call on a gpubox-made cluster whose tunnel closed under it (refused or ended on its port): this
    command's own tunnel opened again; True when the call may be retried once. Any other failure, and any other
    cluster, is False."""
    if (r := route(context)) is None or not r.dropped(stderr.decode(errors="replace")):
        return False
    r.reopen()
    return True


def kube_env() -> dict:
    """The environment of every kubectl gpubox runs: gpubox's own kubeconfig first on KUBECONFIG when there is one
    (M4d ruling 56), so its gpubox-made clusters' entries win for their ARN names; else the environment unchanged."""
    from gpubox import state

    env = dict(os.environ)
    if (own := state.kubeconfig_path()).exists():
        env["KUBECONFIG"] = f"{own}:{os.environ.get('KUBECONFIG') or Path.home() / '.kube' / 'config'}"
    return env


def _spawn(argv: list[str], *, kube: Kube | str, what: str, stdin: bytes | None, timeout: float):
    try:
        return subprocess.run(  # noqa: S603  argv, never a shell
            argv,
            env=kube_env(),
            input=stdin,
            stdin=subprocess.DEVNULL if stdin is None else None,  # a login prompt must never wait on gpubox's stdin
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        raise GpuboxError(
            "preflight", "kubectl-missing", "kubectl is not on PATH", "install kubectl and put it on PATH"
        ) from None
    except subprocess.TimeoutExpired:
        raise GpuboxError(
            "preflight",
            "cluster-unreachable",
            f"could not {what}: no answer in {timeout:g}s",
            classify("Unable to connect", what=what, kube=kube).fix,
        ) from None


def by_kind(manifests: list[dict]) -> list[tuple[str, list[dict]]]:
    """The manifests grouped by kind, in their first appearance's order: one kubectl call per kind."""
    kinds = dict.fromkeys(m["kind"] for m in manifests)
    return [(k, [m for m in manifests if m["kind"] == k]) for k in kinds]


def _forced(kind: str) -> list[str]:
    """Ruling 38: KubeRay's finalizer Update makes kuberay-operator own the RayService's atomic workerGroupSpecs, so
    gpubox's apply of it takes them back; every other kind stays unforced, and a foreign edit is refused at plan."""
    return ["--force-conflicts"] if kind == "RayService" else []


def apply_args(kind: str, *, dry_run: bool = False, request_timeout: str = "50s") -> list[str]:
    """kubectl apply's arguments for one kind's manifests (pure). The request timeout ends an orphaned apply's own
    requests before teardown.LANDS_S, so down's NotFound after it is final. A dry run prints the object it would
    leave, as JSON."""
    return [
        "apply",
        "--server-side",
        "--field-manager=gpubox",
        *_forced(kind),
        f"--request-timeout={request_timeout}",
        *(["--dry-run=server", "--output=json"] if dry_run else []),
        "-f",
        "-",
    ]


def diff_args(kind: str) -> list[str]:
    """kubectl diff's arguments for one kind's manifests (pure): forced as its apply is (ruling 38, condition 1)."""
    return ["diff", "--server-side", "--field-manager=gpubox", *_forced(kind), "-f", "-"]


@dataclass(frozen=True)
class K8sObject:
    """A Kubernetes object's metadata, read as kubectl or a render gives it (pure): None or a missing block reads
    empty."""

    raw: dict | None

    @property
    def meta(self) -> dict:
        return (self.raw or {}).get("metadata") or {}

    @property
    def annotations(self) -> dict:
        return self.meta.get("annotations") or {}

    def annotation(self, key: str) -> str | None:
        return self.annotations.get(key)

    @property
    def spec_sha(self) -> str | None:
        return self.annotation("gpubox/spec-sha256")


@dataclass(frozen=True)
class Kube:
    context: str
    namespace: str

    def __post_init__(self) -> None:
        if not CONTEXT_RE.match(self.context) or not NAMESPACE_RE.match(self.namespace):
            raise ValueError("a kube runner needs a valid context and namespace")

    def argv(self, *args: str) -> list[str]:
        return [KUBECTL, f"--context={self.context}", f"--namespace={self.namespace}", *args]

    def _exec(self, *args: str, input: bytes | None = None, timeout: float = 60):  # noqa: A002  the interface's name
        reach(self.context)
        call = {"kube": self, "what": f"run kubectl {args[0]}", "stdin": input, "timeout": timeout}
        p = _spawn(self.argv(*args), **call)
        if p.returncode and reopen(self.context, p.stderr):  # trial 16: the tunnel answered at the start, then closed
            p = _spawn(self.argv(*args), **call)
        return p

    def run(self, *args: str, input: bytes | None = None, timeout: float = 60) -> bytes:  # noqa: A002
        p = self._exec(*args, input=input, timeout=timeout)
        if p.returncode:
            raise classify(p.stderr.decode(errors="replace"), what=f"run kubectl {args[0]}", kube=self)
        return p.stdout

    def get(self, kind: str, name: str) -> dict | None:
        out = self.run("get", "--ignore-not-found", "--output=json", "--", kind, name)
        return json.loads(out) if out.strip() else None

    def items(self, kind: str, selector: str) -> list[dict]:
        return json.loads(self.run("get", f"--selector={selector}", "--output=json", "--", kind))["items"]

    @staticmethod
    def _list(manifests: list[dict]) -> bytes:
        return json.dumps({"apiVersion": "v1", "kind": "List", "items": manifests}).encode()

    def apply(self, manifests: list[dict], *, dry_run: bool = False, request_timeout: str = "50s") -> None:
        for kind, items in by_kind(manifests):
            self.run(*apply_args(kind, dry_run=dry_run, request_timeout=request_timeout), input=self._list(items))

    def merged(self, manifest: dict) -> dict:
        """The object the server would leave after applying `manifest` (its server-side dry run, forced as the apply
        is): what `kubectl diff --server-side` compares the live object with (ruling 38). Nothing is written."""
        return json.loads(self.run(*apply_args(manifest["kind"], dry_run=True), input=json.dumps(manifest).encode()))

    def diff(self, manifests: list[dict]) -> bool:
        changed = False
        for kind, items in by_kind(manifests):
            p = self._exec(*diff_args(kind), input=self._list(items))
            if p.returncode not in {0, 1}:
                raise classify(p.stderr.decode(errors="replace"), what="diff the manifests", kube=self)
            changed |= p.returncode == 1
        return changed

    def delete(self, kind: str, name: str) -> bool:
        return bool(self.run("delete", "--ignore-not-found", "--wait=false", "--", kind, name).strip())

    def can_i(self, verb: str, resource: str) -> bool:
        """`resource` may name a subresource (pods/portforward): can-i reads kind/x as an object's name otherwise."""
        kind, _, sub = resource.partition("/")
        p = self._exec("auth", "can-i", verb, kind, *([f"--subresource={sub}"] if sub else []))
        if p.returncode == 0 or p.stdout.strip().startswith(b"no"):  # exit 1 is also "can't reach the server"
            return p.returncode == 0
        raise classify(p.stderr.decode(errors="replace"), what="check your rights", kube=self)

    def explains(self, field: str) -> bool:
        return self._exec("explain", "--api-version=ray.io/v1", field).returncode == 0

    def events(self, kind: str, name: str) -> list[dict]:
        sel = f"--field-selector=involvedObject.kind={kind},involvedObject.name={name}"
        found = json.loads(self.run("get", "events", sel, "--output=json"))["items"]
        return sorted(found, key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "", reverse=True)


def cluster_of(context: str) -> dict:
    """The cluster entry `context` points at: its name, server and the hash of its CA. The users part is never read."""
    if not CONTEXT_RE.match(context):
        raise ValueError("a kube context needs a valid name")
    kube = context  # worded without a namespace: config view takes none
    argv = [KUBECTL, "config", "view", "--minify", "--raw", f"--context={context}", "--output=json"]
    p = _spawn(argv, kube=kube, what="read the kubeconfig", stdin=None, timeout=30)
    if p.returncode:
        raise classify(p.stderr.decode(errors="replace"), what="read the kubeconfig", kube=kube)
    try:
        entry = json.loads(p.stdout)["clusters"][0]
        cluster = entry["cluster"]
        if cluster.get("insecure-skip-tls-verify"):
            raise GpuboxError(
                "preflight",
                "insecure-cluster",
                f"context {shown_context(context)} skips TLS verification; gpubox needs the cluster's CA "
                "(certificate-authority-data) to pin it",
                "put the cluster's certificate-authority-data in the kubeconfig entry and drop insecure-skip-tls-verify",
            )
        if data := cluster.get("certificate-authority-data"):
            ca = base64.b64decode(data)
        elif path := cluster.get("certificate-authority"):
            ca = Path(path).read_bytes()
        else:
            ca = b""  # shortcut: no CA means the system roots, which pin the name and server only
        server = cluster["server"]
    except (OSError, KeyError, IndexError, ValueError) as e:
        raise GpuboxError(
            "preflight",
            "kubeconfig-unreadable",
            f"could not read the cluster entry of context {shown_context(context)}: {type(e).__name__}",
            "check that the context's cluster entry has a server and a readable CA",
        ) from None
    if name := cluster.get("tls-server-name"):
        server += f" (tls-server-name {name})"  # part of the server identity: it picks the certificate that is checked
    return {
        "cluster_arn": entry["name"],
        "cluster_server": server,
        "cluster_ca_sha256": hashlib.sha256(ca).hexdigest(),
    }


def check_context(context: str) -> None:
    """bad-context: `context` must be a name in the kubeconfig (gpubox's own file, then the person's) or an EKS cluster
    ARN (trial 17: an agent wrote the status word ACTIVE). Without kubectl nothing is checked: doctor and the first
    plan say kubectl-missing."""
    if ARN_RE.match(context):
        return
    try:
        p = _spawn(
            [KUBECTL, "config", "get-contexts", "--output=name"],
            kube="(none)",
            what="list the kubeconfig's contexts",
            stdin=None,
            timeout=30,
        )
    except GpuboxError as e:
        if e.code == "kubectl-missing":
            return
        raise
    if context not in p.stdout.decode().split():
        raise GpuboxError(
            "preflight",
            "bad-context",
            f"{shown_context(context)} is not a context in your kubeconfig",
            "use the `context` value that gpubox status -d <cluster> --json prints (a gpubox-made cluster's), or a "
            "name from kubectl config get-contexts -o name",
        )


def client_version() -> str:
    """kubectl's own version (`kubectl version --client`: no kubeconfig read, no cluster call)."""
    argv = [KUBECTL, "version", "--client", "--output=json"]
    p = _spawn(argv, kube="(none)", what="read kubectl's version", stdin=None, timeout=30)
    if p.returncode:
        raise classify(p.stderr.decode(errors="replace"), what="read kubectl's version", kube="(none)")
    return str(json.loads(p.stdout)["clientVersion"]["gitVersion"])


def pin(context: str, want: dict) -> None:
    now = cluster_of(context)
    changed = [
        w
        for k, w in (("cluster_arn", "name"), ("cluster_server", "server"), ("cluster_ca_sha256", "CA"))
        if now[k] != want.get(k)
    ]
    if changed:
        raise GpuboxError(
            "preflight",
            "identity-mismatch",
            f"context {shown_context(context)} now points at a different cluster {' and '.join(changed)}, not at the plan's cluster",
            "plan again from the context that holds this deployment",
        )


def region_of(cluster_arn: str) -> str | None:
    return m["region"] if (m := ARN_RE.match(cluster_arn)) else None


def account_of(cluster_arn: str) -> str | None:
    """The AWS account an EKS cluster ARN names (S3 mode, M4b ruling 36); None for any other cluster entry name."""
    return m["account"] if (m := ARN_RE.match(cluster_arn)) else None
