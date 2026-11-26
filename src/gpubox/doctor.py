"""`gpubox doctor`: the person's setup, checked from their shell (P6 salvage T3).

It reads ~/.gpubox/config.toml and AWS (STS, CloudFormation, one AssumeRole), tries to bind one loopback port, and
finds the pinned uv's path; it makes no billed AWS call. For an EKS context (M4b) it reads the cluster instead, and S3 mode's stack and role in an EKS ARN's region,
with kubectl through targets/eks/kube.py (read verbs only), and EKS's DescribeClusterVersions and the read-only
SageMaker HyperPod lookup (targets/eks/hyperpod.py, M4c) where the context is an EKS ARN. This file runs no subprocess itself, walks nothing under $HOME, and checks nothing about the skill or the
agent. This file's
imports are held to an allowlist, with no dynamic import (`__import__`, `getattr`, `eval`), no directory walk and no
`Path.home`, by tests/unit/test_doctor.py, which also injects each bypass it knows into a copy of this text.
A check whose input failed is `skip`, and says which check it needed.
"""

from __future__ import annotations

import errno
import json
import socket
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

from gpubox import __version__
from gpubox.config import UI_PORT, UserConfig, resolve_region
from gpubox.errors import GpuboxError, redact
from gpubox.escape import printable
from gpubox.ship.uvbin import UV_FIX, binary as uv_binary  # this module path, which ALLOWED_IMPORTS names
from gpubox.targets.aws_session import QUICK_READ, reads, source_session
from gpubox.targets.cluster import spec as hyperpod_spec, tunnel
from gpubox.targets.eks.hyperpod import HyperPod, inference_addon, lookup
from gpubox.targets.eks.kube import Kube, client_version, cluster_of, region_of, shown_context
from gpubox.targets.eks.preflight import KUBERAY_INSTALL, RIGHTS, RIGHTS_S3, namespace_missing, quota_yaml, quotas
from gpubox.targets.sagemaker.aws import (
    IMAGE_MIN_VERSION,
    assume_read,
    caller,
    check_region,
    read_stack,
    role_fix,
    session_name,
    stack_too_old,
    too_old,
    version_tuple,
)
from gpubox.targets.sagemaker.bootstrap import ROOT

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from gpubox.targets.sagemaker.aws import Stack

LOOPBACK = "127.0.0.1"


def stack_fix(region: str) -> str:
    return f"an admin runs the command `gpubox bootstrap print --region {region}` gives"


STACK_CODES = ("bootstrap-missing", "bootstrap-incomplete", "stack-too-old")
OWN_REPOS = "this account's gpubox/* ECR repositories"
# What RequireNetworkIsolation=true holds, and no more: the deny is on CreateModel and CreateEndpointConfig only, so a
# Model or endpoint config made before the admin turned it on keeps running open, and CreateEndpoint or
# CreateInferenceComponent may still reuse one (a reconcile that changes nothing), and UpdateInferenceComponent (no
# condition keys) can repoint a tagged gpubox IC at any existing Model, an open one included.
ISOLATION_ON = (
    "IAM refuses new Models and endpoint configs without network isolation; deployments made before keep "
    "theirs until redeployed (down, then deploy)"
)
KUBERAY_AWS = "https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-install-kuberay.html"
CONSENT = (
    "Consent is a check your coding agent agrees to respect, not a lock: your agent runs with these same "
    "credentials, so it can do whatever they allow, with or without gpubox."
)


class CheckStatus(str, Enum):
    """A check's outcome. Formats as its bare value on every Python (no StrEnum on 3.10)."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"

    __str__ = str.__str__
    __format__ = str.__format__


@dataclass(frozen=True)
class Check:
    name: str
    status: CheckStatus
    detail: str = ""
    fix: str = ""

    @classmethod
    def skipped(cls, name: str, needs: str) -> Check:
        return cls(name, CheckStatus.SKIP, f"skipped: needs {needs}")

    @classmethod
    def failed(cls, name: str, e: GpuboxError, fix: str | None = None) -> Check:
        return cls(name, CheckStatus.FAIL, redact(e.cause), redact(e.fix if fix is None else fix))

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status.value, "detail": self.detail, "fix": self.fix}

    def lines(self) -> list[str]:
        """Its line, and its fix under it when it didn't pass."""
        head = f"{self.status:<5} {self.name:<12} {printable(self.detail)}"
        shown = self.fix and self.status in {CheckStatus.FAIL, CheckStatus.WARN}
        return [head, f"      fix: {printable(self.fix)}"] if shown else [head]


@dataclass(frozen=True)
class DoctorReport:
    """Every check in order: `gpubox doctor`'s document and its text."""

    checks: Sequence[Check]

    @property
    def ok(self) -> bool:
        return all(c.status != CheckStatus.FAIL for c in self.checks)

    def to_dict(self) -> dict:
        return {"v": 1, "ok": self.ok, "version": __version__, "checks": [c.to_dict() for c in self.checks]}

    def lines(self) -> list[str]:
        """One line per check, its fix under it when it didn't pass, and the consent sentence last."""
        return [*(line for c in self.checks for line in c.lines()), CONSENT]


def config_check(
    path: Path | None = None, profile: str | None = None, env_profile: str | None = None
) -> tuple[Check, UserConfig | None]:
    """config.toml parses with no unknown key (an old mfa_serial is one). No file, or no [aws] profile, is ok.
    `profile` is the --profile flag, which every AWS check then uses instead of [aws] profile; `env_profile` is the
    shell's AWS_PROFILE, which [aws] profile overrides (the line says so when they differ)."""
    try:
        user = UserConfig.load(path)
    except GpuboxError as e:
        return Check.failed("config", e), None
    used = f"--profile {profile}" if profile else f"[aws] profile: {user.aws.profile or 'none (the default chain)'}"
    if not profile and user.aws.profile and env_profile and env_profile != user.aws.profile:
        where = path or UserConfig.path()
        used += f"; AWS_PROFILE={env_profile} is set but gpubox uses aws.profile {user.aws.profile} from {where}"
    return Check("config", CheckStatus.OK, used), user


def region_check(region: str | None) -> tuple[Check, str | None]:
    """The check, and the region when it is usable."""
    try:
        return Check("region", CheckStatus.OK, check_region(region)), region
    except GpuboxError as e:
        return Check.failed("region", e), None


def caller_check(arn: str) -> Check:
    """The STS caller is fine unless it is the account root (pure)."""
    if ROOT.match(arn):
        return Check(
            "credentials",
            CheckStatus.FAIL,
            "these credentials are the AWS account root",
            "sign in as an IAM Identity Center user or an IAM role, never the root",
        )
    return Check("credentials", CheckStatus.OK, arn)


def stack_check(read: Callable[[], Stack], region: str) -> tuple[Check, Stack | None]:
    """`read` returns the gpubox stack. Missing, incomplete or older than aws.MIN_BOOTSTRAP (0.9.1-draft: a 0.9-draft
    stack lacks InvokeEndpointWithResponseStream) fails with the admin fix, which stack_too_old names."""
    try:
        stack = read()
        if too_old(stack):
            raise stack_too_old(stack)
    except GpuboxError as e:
        return Check.failed("stack", e, stack_fix(region) if e.code in STACK_CODES else None), None
    return Check("stack", CheckStatus.OK, f"{stack.name} is bootstrap {stack.version}"), stack


def role_check(assume_role: Callable[[], object], region: str) -> Check:
    """`assume_role` assumes the operator role as a read does. A refusal by IAM gets the admin fix."""
    try:
        assume_role()
    except GpuboxError as e:
        return Check.failed("role", e, role_fix(region) if e.code == "AccessDenied" else None)
    return Check("role", CheckStatus.OK, "your identity can assume the operator role")


def skipped_aws() -> tuple[Check, Check, None]:
    return Check.skipped("stack", "credentials"), Check.skipped("role", "stack"), None


def aws_checks(
    credentials_ok: bool, read: Callable[[], Stack], assume_role: Callable[[Stack], object], region: str
) -> tuple[Check, Check, Stack | None]:
    """The stack and role checks, and the stack read. Each is skipped, and calls nothing, when the check it needs did
    not pass."""
    if not credentials_ok:
        return skipped_aws()
    st, stack = stack_check(read, region)
    return st, (role_check(lambda: assume_role(stack), region) if stack else Check.skipped("role", "stack")), stack


def vendoring_check(find: Callable[[], Path | None] = uv_binary) -> Check:
    """plan vendors requirements with the pinned uv (ship/vendor.py); found by path, never run here."""
    found = find()
    if found is None:
        return Check("vendoring", CheckStatus.FAIL, "the pinned uv isn't installed", UV_FIX)
    return Check("vendoring", CheckStatus.OK, f"uv at {printable(str(found))}")


def features_check(stack: Stack | None) -> list[Check]:
    """What the stack's bootstrap guards (spec 3.6, Task 12): whether IAM refuses new Models and endpoint configs
    without network isolation (RequireNetworkIsolation; older ones keep running: ISOLATION_ON), and whether it lets
    own images (image =) come from this account's gpubox/* repos (bootstrap 0.10.0-draft and later:
    aws.IMAGE_MIN_VERSION; the repos are fixed, ruling R11)."""
    if stack is None:
        return [Check.skipped("isolation", "stack"), Check.skipped("image-pull", "stack")]
    p = stack.parameters
    if "RequireNetworkIsolation" not in p:
        iso = Check(
            "isolation",
            CheckStatus.WARN,
            f"bootstrap {printable(stack.version)} has no RequireNetworkIsolation guard "
            "(needs 0.10.0-draft); gpubox still renders isolation itself",
            stack_fix(stack.region),
        )
    elif p["RequireNetworkIsolation"] == "true":
        iso = Check("isolation", CheckStatus.OK, ISOLATION_ON)
    else:
        iso = Check(
            "isolation",
            CheckStatus.OK,
            "gpubox renders isolation; the stack's IAM guard is off (RequireNetworkIsolation=false)",
        )
    v = version_tuple(stack.version)
    if v is None or v < IMAGE_MIN_VERSION:
        pull = Check(
            "image-pull",
            CheckStatus.WARN,
            f"bootstrap {printable(stack.version)} pulls AWS's DLC images only; own images (image =) need 0.10.0-draft",
            stack_fix(stack.region),
        )
    else:
        pull = Check("image-pull", CheckStatus.OK, f"own images from {OWN_REPOS}")
    return [iso, pull]


def ui_port(port: int = UI_PORT, host: str = LOOPBACK) -> Check:
    """Whether `host`:`port` is free: bind it as gpubox ui does, then close the socket at once. Who holds a busy port
    is never looked up."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return Check(
                    "ui-port",
                    CheckStatus.WARN,
                    f"{host}:{port} is in use",
                    "stop what uses it, or run gpubox ui --port",
                )
            return Check(
                "ui-port", CheckStatus.WARN, f"can't bind {host}:{port} ({e.strerror})", "run gpubox ui --port"
            )
    return Check("ui-port", CheckStatus.OK, f"{host}:{port} is free")


def kubectl_check(version: Callable[[], str] = client_version) -> Check:
    try:
        return Check("kubectl", CheckStatus.OK, f"kubectl {printable(version())}")
    except GpuboxError as e:
        return Check.failed("kubectl", e)


def version_check(minor: str, described: dict | None, reason: str = "") -> Check:
    """The server's Kubernetes minor, and EKS's support for it where DescribeClusterVersions answered (`described`,
    its one entry): standard support is ok, extended or none is a warning (pure)."""
    if described is None:
        return Check("kubernetes-version", CheckStatus.SKIP, f"server {minor}; support dates skipped: {reason}")
    status, end = described.get("versionStatus", "?"), described.get("endOfStandardSupportDate")
    ends = f", standard support ends {end:%Y-%m-%d}" if end is not None else ""
    if status == "STANDARD_SUPPORT":
        return Check("kubernetes-version", CheckStatus.OK, f"{minor}: {status}{ends}")
    cost = (
        "; extended support bills the control plane $0.60/h instead of $0.10/h" if status == "EXTENDED_SUPPORT" else ""
    )
    return Check(
        "kubernetes-version",
        CheckStatus.WARN,
        f"{minor}: {status}{ends}{cost}",
        "ask your cluster admin to upgrade the cluster's Kubernetes version",
    )


def eks_support(cluster_arn: str, minor: str, profile: str | None, flag: bool = False) -> tuple[dict | None, str]:
    """DescribeClusterVersions' entry for `minor` (read-only, the person's own AWS credentials, in the ARN's region),
    or None and why not: a context that isn't an EKS ARN, or credentials or a read that failed."""
    region = region_of(cluster_arn)
    if region is None:
        return None, "the context's cluster isn't an EKS ARN"
    try:
        with reads("read EKS's Kubernetes versions"):
            # an optional check: a short timeout and one retry, never a long stall on a host with no AWS network
            eks = source_session(profile, region, flag=flag).client("eks", config=QUICK_READ)
            # EKS refuses includeAll alongside clusterVersions (InvalidParameterException), and lists old versions without it
            found = eks.describe_cluster_versions(clusterVersions=[minor])["clusterVersions"]
    except GpuboxError as e:
        return None, redact(e.cause)
    return (found[0], "") if found else (None, f"EKS lists no version {minor}")


def access_check(can_i: Callable[[str, str], bool], namespace: str) -> Check:
    """Each of preflight.RIGHTS, the first one missing named (fail); then S3 mode's RIGHTS_S3, a missing one a
    warning, since ConfigMap mode works without them (final review M5)."""
    for verb, resource in RIGHTS:
        if not can_i(verb, resource):
            return Check(
                "access",
                CheckStatus.FAIL,
                f"your kube identity lacks {verb} {resource} in {namespace}",
                "ask your cluster admin for it",
            )
    for verb, resource in RIGHTS_S3:
        if not can_i(verb, resource):
            return Check(
                "access",
                CheckStatus.WARN,
                f"every right ConfigMap mode uses in {namespace}, but S3 mode also needs {verb} {resource}",
                "ask your cluster admin for it if you deploy in S3 mode",
            )
    return Check(
        "access",
        CheckStatus.OK,
        f"every right gpubox uses in {namespace} ({len(RIGHTS)}, and {len(RIGHTS_S3)} for S3 mode)",
    )


def eks_checks(context: str, namespace: str, *, profile: str | None = None, flag: bool = False) -> list[Check]:
    """An EKS context's checks, in order, each skipped when the one it needs failed: kubectl, the context (its cluster
    entry and the server's version), KubeRay, the Kubernetes version, HyperPod and its autoscaling (where the context
    is an EKS ARN: an unread lookup warns and skips autoscaling, a cluster not InService fails hyperpod), the rights and the private-only quota. Every
    kubectl call is a read, through targets/eks/kube.py."""
    out = [kubectl_check()]
    later = (
        "namespace",
        "kuberay",
        "kubernetes-version",
        "hyperpod",
        "autoscaling",
        "inference-addon",
        "access",
        "private-quota",
    )
    if out[0].status != CheckStatus.OK:
        return [*out, Check.skipped("context", "kubectl"), *(Check.skipped(n, "kubectl") for n in later)]
    try:
        kube = Kube(context, namespace)
    except ValueError:
        return [
            *out,
            Check("context", CheckStatus.FAIL, "the context or namespace isn't a valid name", "check --context and -n"),
            *(Check.skipped(n, "context") for n in later),
        ]
    try:
        entry = cluster_of(context)
    except GpuboxError as e:
        return [*out, Check.failed("context", e), *(Check.skipped(n, "context") for n in later)]
    port = hyperpod_spec.tunnel_port_of(entry["cluster_server"])
    dep = next((d for d, p in hyperpod_spec.clusters().items() if p is not None and p == port), None)
    if (tun := tunnel_check(port, port is not None and tunnel.up(port), dep)) is not None:
        out.append(tun)
    try:
        arn = entry["cluster_arn"]
        server = json.loads(kube.run("version", "--output=json"))["serverVersion"]
    except GpuboxError as e:
        return [*out, Check.failed("context", e), *(Check.skipped(n, "context") for n in later)]
    minor = f"{server.get('major', '')}.{str(server.get('minor', '')).rstrip('+')}"
    out.append(
        Check("context", CheckStatus.OK, f"{shown_context(context)}: server {printable(str(server.get('gitVersion')))}")
    )
    out.append(guarded("namespace", lambda: namespace_check(namespace_missing(kube), namespace, made=dep is not None)))
    out.append(guarded("kuberay", lambda: kuberay_check(kube.explains("rayservices.spec.upgradeStrategy.type"))))
    out.append(version_check(minor, *eks_support(arn, minor, profile, flag)))
    try:
        hp, notes = lookup(arn, profile)
        out += [hyperpod_check(hp, notes), autoscaling_check(hp, notes)]
    except GpuboxError as e:  # hyperpod-not-in-service
        out += [Check.failed("hyperpod", e), Check.skipped("autoscaling", "hyperpod")]
    out.append(guarded("inference-addon", lambda: inference_addon_check(inference_addon(context))))
    out.append(guarded("access", lambda: access_check(kube.can_i, namespace)))
    out.append(guarded("private-quota", lambda: quota_check(quotas(kube)[1], namespace)))
    return out


def cluster_tools_check(missing: list[str], has_cluster: bool, has_hyperpod: bool = False) -> Check:
    """The tools gpubox cluster create and tunnel run (pure): a gpubox-made cluster needs them, else they're optional;
    git only when a cluster has --hyperpod groups (M4e ruling 69)."""
    if not has_hyperpod:
        missing = [t for t in missing if t not in hyperpod_spec.HYPERPOD_ONLY_TOOLS]
    if not missing:
        return Check(
            "cluster-tools",
            CheckStatus.OK,
            "every tool `gpubox cluster create` and `gpubox cluster tunnel` run is on PATH",
        )
    if has_cluster:
        return Check(
            "cluster-tools", CheckStatus.FAIL, f"missing {', '.join(missing)}", hyperpod_spec.install_hint(missing)
        )
    return Check(
        "cluster-tools", CheckStatus.SKIP, f"needed only for gpubox cluster create: missing {', '.join(missing)}"
    )


def _tools() -> Check:
    """cluster_tools_check for this machine's gpubox-made clusters; one whose cluster.json can't be read counts as
    having --hyperpod groups (git is then asked for, never wrongly left out)."""
    deps = hyperpod_spec.clusters()

    def has_groups(dep: str) -> bool:
        try:
            return bool(hyperpod_spec.load(dep)["hyperpod"])
        except GpuboxError:
            return True

    return cluster_tools_check(
        hyperpod_spec.missing_tools(), has_cluster=bool(deps), has_hyperpod=any(has_groups(d) for d in deps)
    )


def inference_addon_check(addon: dict) -> Check:
    """The HyperPod Inference Add-on, read-only (pure): gpubox deploys beside it and never touches its endpoints."""
    if addon.get("unread"):
        return Check(
            "inference-addon",
            CheckStatus.WARN,
            f"HyperPod Inference Add-on: not read ({redact(addon['unread'])})",
            "nothing for gpubox to do: reading it needs get on customresourcedefinitions, an admin's right",
        )
    if not addon["present"]:
        return Check("inference-addon", CheckStatus.OK, "HyperPod Inference Add-on: not installed")
    return Check(
        "inference-addon",
        CheckStatus.OK,
        f"HyperPod Inference Add-on {printable(addon['version'] or '(version unread)')} "
        "is installed; gpubox deploys beside it with its own RayService and never touches its endpoints (its "
        "ALB is outside gpubox's private path)",
    )


def namespace_check(missing: GpuboxError | None, namespace: str, *, made: bool = False) -> Check:
    """preflight's namespace refusal as a check (pure): the plan refuses the same (trial 15), except on a cluster
    gpubox made, where the plan lists the namespace's create (trial 16)."""
    if missing is not None and made:
        return Check(
            "namespace",
            CheckStatus.OK,
            f"{namespace} isn't on the cluster yet; gpubox made the cluster, so a deploy's plan lists its create",
        )
    if missing is not None:
        return Check.failed("namespace", missing)
    return Check("namespace", CheckStatus.OK, f"{namespace} is on the cluster, or your kube identity may not list it")


def tunnel_check(port: int | None, up: bool, dep: str | None) -> Check | None:
    """A gpubox-made cluster's SSM tunnel on 127.0.0.1:<port> (pure); None for any other context."""
    if port is None or dep is None:
        return None
    if up:
        return Check("tunnel", CheckStatus.OK, f"the SSM tunnel to {dep}'s private API is up on 127.0.0.1:{port}")
    # trial 15: each command that calls the API opens its own tunnel (kube.reach), so none held open is no failure
    return Check(
        "tunnel",
        CheckStatus.OK,
        f"no tunnel to {dep}'s private API is held open on 127.0.0.1:{port}: each gpubox command opens its own",
    )


def hyperpod_check(hp: HyperPod | None, notes: list[dict]) -> Check:
    """The HyperPod cluster that runs this EKS cluster, plain EKS, or the lookup's hyperpod-unread warning (pure)."""
    if unread := next((n for n in notes if n["code"] == "hyperpod-unread"), None):
        return Check(
            "hyperpod", CheckStatus.WARN, redact(unread["message"]), "ask your admin for those read-only rights"
        )
    if hp is None:
        return Check("hyperpod", CheckStatus.OK, "not a HyperPod cluster: plain EKS")
    return Check(
        "hyperpod",
        CheckStatus.OK,
        f"SageMaker HyperPod cluster {printable(hp.name)} ({hp.status}, "
        f"{len(hp.groups)} instance groups) runs this EKS cluster",
    )


def autoscaling_check(hp: HyperPod | None, notes: Sequence[dict] = ()) -> Check:
    """The HyperPod cluster's autoscaling mode (pure): what the plan's card says it bills."""
    if any(n["code"] == "hyperpod-unread" for n in notes):
        return Check(
            "autoscaling", CheckStatus.SKIP, "skipped: gpubox couldn't read whether a HyperPod cluster runs this one"
        )
    if hp is None:
        return Check("autoscaling", CheckStatus.SKIP, "skipped: not a HyperPod cluster")
    if hp.karpenter:
        return Check(
            "autoscaling", CheckStatus.OK, "Karpenter autoscaling: a worker may add a node at HyperPod's hourly rate"
        )
    return Check(
        "autoscaling",
        CheckStatus.OK,
        "static instance groups: their nodes bill the HyperPod cluster whether or not gpubox's pods run",
    )


def kuberay_check(explained: bool) -> Check:
    if explained:
        return Check("kuberay", CheckStatus.OK, "KubeRay's RayService CRD with spec.upgradeStrategy")
    return Check(
        "kuberay",
        CheckStatus.FAIL,
        "no KubeRay RayService CRD with spec.upgradeStrategy (KubeRay 1.6 or later)",
        f"ask your cluster admin to install KubeRay 1.6 or later (on HyperPod, AWS's page: {KUBERAY_AWS}, "
        f"but pinned): {KUBERAY_INSTALL}",
    )


def guarded(name: str, run_check: Callable[[], Check]) -> Check:
    """A check whose kubectl reads can fail (a cluster gone mid-doctor): their error is the check's fail."""
    try:
        return run_check()
    except GpuboxError as e:
        return Check.failed(name, e)


def quota_check(warned: dict | None, namespace: str) -> Check:
    """preflight's quota warning as a check (pure): none is ok; no private-only quota warns with the YAML to add."""
    if warned is None:
        return Check(
            "private-quota",
            CheckStatus.OK,
            f"a ResourceQuota in {namespace} holds LoadBalancer and NodePort Services at 0",
        )
    if warned["code"] == "no-private-quota":
        return Check(
            "private-quota",
            CheckStatus.WARN,
            f"no ResourceQuota in {namespace} holds LoadBalancer and NodePort "
            "Services at 0, so the namespace itself would allow one (gpubox makes neither)",
            f"a cluster admin can add this one: {quota_yaml(namespace)}",
        )
    return Check("private-quota", CheckStatus.WARN, warned["message"])


def run(
    *,
    profile: str | None = None,
    region: str | None = None,
    config_path: Path | None = None,
    port: int = UI_PORT,
    env_profile: str | None = None,
) -> DoctorReport:
    """Every check in order; a check whose input failed is skipped."""
    config, user = config_check(config_path, profile, env_profile)
    rg, rgn = (
        region_check(resolve_region(region, None, user, profile)) if user else (Check.skipped("region", "config"), None)
    )
    creds, st, role, stack = account_checks(user, rgn, profile)
    tools = _tools()
    return DoctorReport([config, rg, creds, st, role, vendoring_check(), *features_check(stack), tools, ui_port(port)])


def account_checks(
    user: UserConfig | None, rgn: str | None, profile: str | None
) -> tuple[Check, Check, Check, Stack | None]:
    """The credentials, stack and role checks in `rgn` with --profile, else [aws] profile, and the stack read; each
    is skipped when the check it needs did not pass."""
    creds, source = Check.skipped("credentials", "region"), None
    if user and rgn:
        try:
            session = source_session(profile or user.aws.profile, rgn, flag=bool(profile))
            creds = caller_check(caller(session, rgn)["Arn"])
            source = session if creds.status == CheckStatus.OK else None
        except GpuboxError as e:
            creds = Check.failed("credentials", e)
    if not (user and rgn and source):
        return creds, *skipped_aws()
    name = user.aws.stack
    st, role, stack = aws_checks(
        True,
        lambda: read_stack(source, name, rgn),
        lambda s: assume_read(source, s, rgn, session_name("doctor")),
        rgn,
    )
    return creds, st, role, stack


def s3_mode(c: Check) -> Check:
    """An EKS context's credentials, stack or role check: only S3 mode (the default) needs them, and ConfigMap mode
    works without them, so a failure there warns (pure)."""
    if c.status != CheckStatus.FAIL:
        return c
    return replace(c, status=CheckStatus.WARN, detail=f"S3 mode (the default) needs this: {c.detail}")


def run_eks(
    context: str,
    namespace: str,
    *,
    profile: str | None = None,
    config_path: Path | None = None,
    port: int = UI_PORT,
    env_profile: str | None = None,
) -> DoctorReport:
    """`gpubox doctor` for an EKS context: the config, eks_checks, S3 mode's credentials, stack and role checks in the
    cluster's region (an EKS ARN's only; trial 23: plain doctor's, each failure a warning: s3_mode), vendoring and the
    UI port."""
    config, user = config_check(config_path, profile, env_profile)
    tools = _tools()
    try:
        rgn = region_of(cluster_of(context)["cluster_arn"])
    except (GpuboxError, ValueError):  # eks_checks' context check fails on it
        rgn = None
    aws = [s3_mode(c) for c in account_checks(user, rgn, profile)[:3]] if rgn else []
    return DoctorReport(
        [
            config,
            *eks_checks(context, namespace, profile=aws_profile(profile, user), flag=bool(profile)),
            *aws,
            vendoring_check(),
            tools,
            ui_port(port),
        ]
    )


def aws_profile(flag: str | None, user: UserConfig | None) -> str | None:
    """The profile the EKS checks read AWS with, as plan resolves it (pure): --profile, else [aws] profile, else none
    (the default chain)."""
    return flag or (user.aws.profile if user else None)
