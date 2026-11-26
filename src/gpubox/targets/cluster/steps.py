"""A gpubox-made HyperPod cluster's create and delete steps (M4d rulings 53-55), moved from M4c's test frame. Each AWS
create is ledgered (an `intent` before its call, `created` after), each step is safe to repeat, and a resource is only
ever adopted or deleted when its name is gpubox's and both its tags are this deployment's. The impure bodies are
covered by the real HyperPod tier; `namespace` and `kuberay` by k3d too."""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # noqa: S404  aws, helm, git and kubectl, argv only, never a shell
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import yaml

from gpubox import ids, state
from gpubox.errors import GpuboxError
from gpubox.escape import cut
from gpubox.phases import Ticker
from gpubox.targets.aws_session import CONFIG, aws_error, scrub
from gpubox.targets.cluster import spec, tunnel

if TYPE_CHECKING:
    from pathlib import Path

    import boto3

    from gpubox.ledger import Ledger

STACK_WAIT_S, CLUSTER_WAIT_S, SSM_WAIT_S = 45 * 60, 45 * 60, 10 * 60
PROGRESS_S = 60  # a long wait says where it is this often (trial 16: 10-18 minutes of silence)
USUAL_S = {
    "create": 19 * 60,
    "delete": 10 * 60,
}  # what a create and a delete take (trial 17), said beside the elapsed time
ADDON_NS = "aws-hyperpod"  # the chart's agents run here; only its deep-health-check subchart (off) makes it
KUBERAY_NS = "kuberay-system"


def sh(argv: list[str], *, env: dict | None = None, input: bytes | None = None, timeout: float = 900) -> bytes:  # noqa: A002
    """One tool call; a failure is `hyperpod-step-failed` with its stderr's tail, scrubbed of names and IDs."""
    try:
        r = subprocess.run(argv, env=env, input=input, capture_output=True, timeout=timeout, check=False)  # noqa: S603
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GpuboxError(
            "preflight",
            "hyperpod-step-failed",
            f"{argv[0]} {argv[1]}: {e}",
            "rerun gpubox cluster create -d <id>: every step is safe to repeat",
        ) from e
    if r.returncode:
        tail = scrub(r.stderr.decode(errors="replace").strip()[-600:])
        raise GpuboxError(
            "preflight",
            "hyperpod-step-failed",
            cut(f"{argv[0]} {argv[1]} exited {r.returncode}: {tail}", 900),
            "rerun gpubox cluster create -d <id>: every step is safe to repeat",
        )
    return r.stdout


def kubectl(kubeconfig: Path, context: str, *args: str, input: bytes | None = None) -> bytes:  # noqa: A002
    return sh(
        ["kubectl", f"--kubeconfig={kubeconfig}", f"--context={context}", *args],
        input=input,
        env={**os.environ, "KUBECONFIG": str(kubeconfig)},
    )


def namespace(kubeconfig: Path, context: str, name: str) -> None:
    """The namespace `name`, by `kubectl apply` (repeats by design)."""
    doc = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": name}}
    kubectl(kubeconfig, context, "apply", "-f", "-", input=json.dumps(doc).encode())


def kuberay_chart(dest: Path) -> Path:
    """The KubeRay chart, pulled by version and refused unless its sha256 is the pinned one (review item 6)."""
    import hashlib

    repo, version = spec.KUBERAY
    sh(["helm", "pull", "kuberay-operator", "--repo", repo, "--version", version, "--destination", str(dest)])
    chart = dest / f"kuberay-operator-{version}.tgz"
    if (got := hashlib.sha256(chart.read_bytes()).hexdigest()) != spec.KUBERAY_SHA256:
        raise GpuboxError(
            "preflight",
            "hyperpod-step-failed",
            f"the KubeRay chart {version} is sha256 {got}, not the pinned {spec.KUBERAY_SHA256}",
            "report this: the published chart changed",
        )
    return chart


def kuberay(kubeconfig: Path, context: str, post_renderer: Path, chart: Path, values: Path | None = None) -> None:
    """The KubeRay operator from the pinned chart file, its images pinned by the post-renderer (`helm upgrade --install`
    repeats). `values`: a chart values file (spec.KUBERAY_VALUES: the gpubox-cpu pool, on-demand, gpubox-head's
    class; spike try 1 found it on a HyperPod node, which then needs the networking add-ons before it can run)."""
    try:
        sh(
            [
                "helm",
                "upgrade",
                "--install",
                "kuberay-operator",
                str(chart),
                "--namespace",
                KUBERAY_NS,
                "--create-namespace",
                "--post-renderer",
                str(post_renderer),
                *(["--values", str(values)] if values else []),
                "--kubeconfig",
                str(kubeconfig),
                "--kube-context",
                context,
                "--wait",
                "--timeout",
                "10m",
            ],
            env={**os.environ, "KUBECONFIG": str(kubeconfig)},
        )
    except (
        GpuboxError
    ) as e:  # m4h try 2: helm's "context deadline exceeded" alone says nothing; say what the pod waits on
        try:
            pods = json.loads(kubectl(kubeconfig, context, "get", "pods", "-n", KUBERAY_NS, "-o", "json"))["items"]
            events = json.loads(kubectl(kubeconfig, context, "get", "events", "-n", KUBERAY_NS, "-o", "json"))["items"]
        except GpuboxError:
            raise e from None
        if why := pod_reasons(pods, events):
            raise GpuboxError(e.cls, e.code, cut(f"{e.cause}; the operator's pods: {why}", 1500), e.fix) from e
        raise


def pod_reasons(pods: list[dict], events: list[dict]) -> str:
    """Why pods aren't ready (pure): each pod's phase and its containers' waiting reasons, and the newest Warning
    event about it (FailedScheduling, a failed pull), scrubbed."""
    out = []
    for p in pods:
        name = p["metadata"]["name"]
        st = p.get("status") or {}
        waits = [
            f"{(c.get('state') or {}).get('waiting', {}).get('reason')}: "
            f"{(c.get('state') or {}).get('waiting', {}).get('message', '')}"[:200]
            for c in st.get("containerStatuses") or []
            if (c.get("state") or {}).get("waiting")
        ]
        warn = [e for e in events if e.get("type") == "Warning" and (e.get("involvedObject") or {}).get("name") == name]
        last = max(warn, key=lambda e: e.get("lastTimestamp") or e.get("eventTime") or "", default=None)
        out.append(
            "; ".join(
                [
                    f"{name} {st.get('phase')}",
                    *waits,
                    *([f"{last.get('reason')}: {last.get('message', '')[:300]}"] if last else []),
                ]
            )
        )
    return scrub(" | ".join(out))


def stack_progress(cfn, name: str, *, since: float, deleting: bool = False) -> dict:
    """The stack's status and its resources done of total, as a progress event's detail, with the seconds since `since`
    (the apply's start, time.monotonic) and the seconds that command usually takes (trial 17: the total can grow, so
    done of total alone says little); {} when the read fails (the stack is gone, or AWS is slow): a progress line never
    fails an apply."""
    from botocore.exceptions import BotoCoreError, ClientError

    done = "DELETE_COMPLETE" if deleting else "CREATE_COMPLETE"
    try:
        status = cfn.describe_stacks(StackName=name)["Stacks"][0]["StackStatus"]
        found = [
            r["ResourceStatus"]
            for p in cfn.get_paginator("list_stack_resources").paginate(StackName=name)
            for r in p["StackResourceSummaries"]
        ]
    except (ClientError, BotoCoreError):
        return {}
    return {
        "stack": status,
        "done": found.count(done),
        "total": len(found),
        "elapsed_s": round(time.monotonic() - since),
        "usual_s": USUAL_S["delete" if deleting else "create"],
    }


def teardown_error(e: Exception, step: str, dep: str) -> GpuboxError:
    """A delete step's failure as a `teardown` error whose fix is to run the delete again (review item 7)."""
    if isinstance(e, GpuboxError) and e.cls == "teardown":
        return e
    got = e if isinstance(e, GpuboxError) else aws_error(e, f"the delete's {step} step")
    return GpuboxError(
        "teardown",
        got.code,
        got.cause,
        f"{got.fix + '; then ' if got.fix else ''}gpubox cluster delete -d {dep} again: it resumes from what is left",
    )


def parallel(calls: list, stop: threading.Event) -> None:
    """Run `calls` at once (review item 4): on the first failure (or a Ctrl-C) `stop` is set, which the others check,
    and every call is joined before this returns or raises the first failure."""
    from concurrent.futures import FIRST_EXCEPTION, wait

    first: list = []
    with ThreadPoolExecutor(len(calls)) as ex:
        futures = [ex.submit(c) for c in calls]
        try:
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            first = [f for f in futures if f in done and f.exception()]  # failed before `stop` made the rest fail
        finally:
            if any(f.done() and f.exception() for f in futures) or not all(f.done() for f in futures):
                stop.set()  # a failure, or this thread interrupted: the rest stop at their next check
    for f in [*first, *futures]:  # the real failure, not a call's "stopped" reaction to it (2026-11-09 run)
        if (err := f.exception()) is not None:
            raise err


def _code(e) -> str:
    return e.response.get("Error", {}).get("Code", "")


def _not_owned(kind: str, name: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "not-owned",
        f"a {kind} named {name} exists without this deployment's tags",
        "it isn't gpubox's to use: delete or rename it, or create with another --name",
    )


def steps_of(doc: dict) -> tuple[str, ...]:
    """The create's steps after the stack and the charts (M4e ruling 64, pure): the HyperPod ones only with
    --hyperpod, task governance only when asked. The PriorityClasses and the pools come before the KubeRay operator,
    whose pod names gpubox-head and lands on gpubox-cpu."""
    hp = bool(doc["hyperpod"])
    return (
        *(("lifecycle",) if hp else ()),
        "ssm",
        "forward",
        *(("addons", "namespace", "hyperpod_chart", "hyperpod", "observability") if hp else ()),
        "priority_classes",
        "nodepool",
        "kuberay",
        "cloudwatch",
        *(("task_governance",) if doc["task_governance"] else ()),
        "kubeconfig",
    )


def apply_manifest(kubeconfig: Path, context: str, doc: dict) -> None:
    """`doc` by `kubectl apply` (repeats by design)."""
    kubectl(kubeconfig, context, "apply", "-f", "-", input=json.dumps(doc).encode())


class Create:
    """Ruling 53's create, in order, on the pinned session `session` (the person's own). `run()` returns the result."""

    def __init__(
        self,
        session: boto3.Session,
        dep: str,
        doc: dict,
        ledger: Ledger,
        emit,
        *,
        bucket: str,
        profile: str | None,
        body: str,
        discovery: bool = False,
    ) -> None:
        self.s, self.dep, self.doc, self.ledger, self.emit, self.body = session, dep, doc, ledger, emit, body
        self.discovery = discovery  # the approved plan asks for Application Signals' StartDiscovery
        self.region, self.n, self.app, self.bucket, self.profile = (
            doc["region"],
            spec.names(dep),
            doc["name"],
            bucket,
            profile,
        )
        self.tags = ids.aws_tags(self.app, dep)
        self.tag_map = {t["Key"]: t["Value"] for t in self.tags}
        self.work = state.dep_dir(dep) / "work"
        self.env = {
            **os.environ,
            "AWS_REGION": self.region,
            "AWS_DEFAULT_REGION": self.region,
            **({"AWS_PROFILE": profile} if profile else {}),
        }
        self.out: dict = {}
        self.forward: subprocess.Popen | None = None
        self.stopping = threading.Event()  # a failed parallel phase: the stack's wait stops
        self.t0 = time.monotonic()  # the apply's start, for its progress events

    def client(self, name: str):
        return self.s.client(name, region_name=self.region, config=CONFIG)

    # --- the ledger ---

    def _ref(self, kind: str, name: str) -> dict | None:
        res = self.ledger.replay().resources.get((kind, name))
        return res.ref if res is not None and res.status == "created" else None

    def _made(self, kind: str, name: str, call) -> dict:
        """`call()` (which returns the ref, e.g. {"arn": ...}) between an intent and a created record, unless the
        ledger already has it created."""
        if (ref := self._ref(kind, name)) is not None:
            return ref
        self.ledger.append("intent", resource_kind=kind, name=name)
        ref = call()
        self.ledger.append("created", resource_kind=kind, name=name, **ref)
        return ref

    def _applied(self, kind: str, name: str, apply) -> None:
        """`apply()` (kubectl apply: it repeats) on every run, recorded once: a resumed create keeps the live record."""
        if self._ref(kind, name) is None:
            self._made(kind, name, lambda: apply() or {})
        else:
            apply()

    def _setting(self, key: str, value) -> None:
        if self.ledger.replay().settings.get(key) != value:
            self.ledger.append("setting", key=key, value=value)

    def _aws(self, what: str, call):
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return call()
        except (ClientError, BotoCoreError) as e:
            raise aws_error(e, what) from e

    # --- the run ---

    def run(self) -> dict:
        self.work.mkdir(mode=0o700, exist_ok=True)
        try:
            if self.discovery:  # first: a session that may not turn it on fails before anything is made
                self._app_signals()
                self.emit.emit("apply", "succeeded", {"step": "app_signals"})
            # trial 8: a follower saw nothing for the stack's 18 min; each step now says when it starts
            self.emit.emit("apply", "started", {"step": "stack"})
            parallel([self._stack, self._charts], self.stopping)
            self.emit.emit("apply", "succeeded", {"step": "stack"})
            for step in steps_of(self.doc):
                self.emit.emit("apply", "started", {"step": step})
                getattr(self, f"_{step}")()
                self.emit.emit("apply", "succeeded", {"step": step})
            hp = {"hyperpod_arn": self.out["HyperPodArn"]} if "HyperPodArn" in self.out else {}
            return {"eks_arn": self.out["EksArn"], **hp, "context": self.out["EksArn"], "tunnel_port": self.out["Port"]}
        finally:
            if self.forward is not None:
                tunnel.stop(self.forward)
            shutil.rmtree(self.work, ignore_errors=True)  # the chart clone and the post-renderer

    def _stack(self) -> None:
        from botocore.exceptions import ClientError

        cfn, name = self.client("cloudformation"), self.n["stack"]

        def create() -> dict:
            params = {"Id": self.dep, "Bucket": self.bucket, "Observability": str(bool(self.doc["hyperpod"])).lower()}
            try:
                arn = cfn.create_stack(
                    StackName=name,
                    TemplateBody=self.body,
                    Tags=self.tags,
                    Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
                    Capabilities=["CAPABILITY_NAMED_IAM"],
                )["StackId"]
            except ClientError as e:
                if _code(e) != "AlreadyExistsException":
                    raise aws_error(e, f"create stack {name}") from e
                arn = self._owned_stack()["StackId"]  # a create that raced this one: wait for it
            return {"arn": arn}

        self._made("stack", name, create)
        if (
            self.doc["hyperpod"]
            and (s := self._owned_stack())["StackStatus"] in spec.STACK_DONE
            and spec.stack_parameter(s, "Observability") != "true"
        ):
            # a resume that adds --hyperpod (or a stack from before it): the observability add-on's parts join it
            keep = [
                {"ParameterKey": p["ParameterKey"], "UsePreviousValue": True}
                for p in s.get("Parameters") or []
                if p["ParameterKey"] != "Observability"
            ]
            self._aws(
                "update the stack",
                lambda: cfn.update_stack(
                    StackName=name,
                    TemplateBody=self.body,
                    Tags=self.tags,
                    Parameters=[*keep, {"ParameterKey": "Observability", "ParameterValue": "true"}],
                    Capabilities=["CAPABILITY_NAMED_IAM"],
                ),
            )
        end, tick = time.monotonic() + STACK_WAIT_S, Ticker(PROGRESS_S)
        while (st := self._owned_stack()["StackStatus"]) not in spec.STACK_DONE:
            if tick() and (got := stack_progress(cfn, name, since=self.t0)):
                self.emit.emit("apply", "started", {"step": "stack", **got})
            if st in spec.STACK_FAILED or "ROLLBACK" in st or time.monotonic() > end:
                raise GpuboxError(
                    "capacity",
                    "cluster-failed",
                    f"the stack {name} is {st}, not complete",
                    f"gpubox cluster delete -d {self.dep}, then gpubox cluster create again",
                )
            if self.stopping.wait(30):
                raise GpuboxError(
                    "preflight",
                    "hyperpod-step-failed",
                    "the charts' fetch failed: the stack's wait stopped (the stack goes on; it is ledgered)",
                    f"gpubox cluster create -d {self.dep} again",
                )
        stack = self._owned_stack()
        self.out = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}
        eks = self._aws(
            "describe the EKS cluster", lambda: self.client("eks").describe_cluster(name=self.n["eks"])["cluster"]
        )
        self.out.update(EksArn=eks["arn"], Ca=eks["certificateAuthority"]["data"])
        if eks.get("accessConfig", {}).get("authenticationMode") not in {"API", "API_AND_CONFIG_MAP"}:  # HyperPod's
            raise GpuboxError(
                "preflight",
                "hyperpod-step-failed",
                "the EKS cluster's authentication mode isn't API",
                f"gpubox cluster delete -d {self.dep}, then create again",
            )
        self._setting("eks_arn", eks["arn"])
        self._setting("ssm_instance", self.out["SsmInstanceId"])
        self._setting("eks_host", self.out["EksEndpointHost"])

    def _app_signals(self) -> None:
        """Application Signals in this account and region (StartDiscovery: its service-linked role and CloudTrail
        service channel). Account-wide, so never ledgered: no delete undoes it."""
        self._aws("turn on Application Signals", lambda: self.client("application-signals").start_discovery())

    def _owned_stack(self) -> dict:
        s = self._aws(
            "describe the stack",
            lambda: self.client("cloudformation").describe_stacks(StackName=self.n["stack"])["Stacks"][0],
        )
        if not spec.owned({t["Key"]: t["Value"] for t in s.get("Tags", [])}, self.dep, self.app):
            raise _not_owned("stack", self.n["stack"])
        return s

    def _charts(self) -> None:
        """The pinned charts (KubeRay's; with --hyperpod the HyperPod chart too), rendered once to check that every
        image off ECR is one gpubox pins by digest; the post-renderer pins them at install."""
        rendered = ""
        if self.doc["hyperpod"]:
            repo, tag, commit = spec.HP_CHART
            src = self.work / "hyperpod-cli"
            if not src.exists():
                sh(
                    ["git", "clone", "--quiet", "--depth", "1", "--branch", tag, repo, str(src)],
                    env=self.env,
                    timeout=300,
                )
            if sh(["git", "-C", str(src), "rev-parse", "HEAD"]).decode().strip() != commit:
                raise GpuboxError(
                    "preflight",
                    "hyperpod-step-failed",
                    f"{repo} {tag} isn't the pinned commit {commit}",
                    "report this: the chart's tag moved",
                )
            self.chart, self.values = src / spec.HP_CHART_DIR, self.work / "hyperpod-values.yaml"
            mig = self.doc.get("mig")
            self.values.write_text(yaml.safe_dump(spec.HP_MIG_VALUES if mig else spec.HP_VALUES), encoding="utf-8")
            self.value_args = ["--values", str(self.values)]
            if mig:  # the GPU Operator's own chart first (helm builds one level), and its region's ECR mirror
                self.value_args += ["--values", str(self._mig_chart(mig))]
            sh(["helm", "dependency", "build", str(self.chart)], env=self.env, timeout=600)
            rendered = sh(
                [
                    "helm",
                    "template",
                    "hyperpod-dependencies",
                    str(self.chart),
                    "--namespace",
                    "kube-system",
                    *self.value_args,
                ],
                env=self.env,
            ).decode()
        self.kuberay_chart = kuberay_chart(self.work)
        rendered += sh(
            ["helm", "template", "kuberay-operator", str(self.kuberay_chart), "--namespace", KUBERAY_NS], env=self.env
        ).decode()
        spec.pin_images(rendered)  # an image gpubox hasn't pinned stops the create here, before the stack is used
        self.post_renderer = self.work / "post-render"  # helm runs it with no arguments
        self.post_renderer.write_text(spec.post_render_script(sys.executable), encoding="utf-8")
        self.post_renderer.chmod(0o700)

    def _mig_chart(self, mig: str) -> Path:
        """--mig's chart checks before anything is made: the chart's MIG ConfigMap names `mig`, and it has the region's
        values (the GPU Operator's ECR mirror there), whose path is returned; the GPU Operator's chart is built."""
        configs = yaml.safe_load((self.chart / spec.HP_MIG_CONFIGS).read_text(encoding="utf-8"))["mig-configs"]
        regional = self.chart / "regional-values" / f"values-{self.region}.yaml"
        if mig not in configs or not regional.is_file():
            raise GpuboxError(
                "preflight",
                "hyperpod-step-failed",
                f"HyperPod's chart has no MIG config {mig}"
                if mig not in configs
                else f"HyperPod's chart has no GPU Operator mirror in {self.region}",
                f"pick one of {', '.join(k for k in configs if k != 'all-disabled')}"
                if mig not in configs
                else "create without --mig, or in a region the chart lists",
            )
        sh(["helm", "dependency", "build", str(self.chart / "charts" / "gpu-operator")], env=self.env, timeout=600)
        return regional

    def _lifecycle(self) -> None:
        self._aws(
            "put the lifecycle script",
            lambda: self.client("s3").put_object(
                Bucket=self.n["bucket"], Key=spec.LIFECYCLE_KEY, Body=spec.LIFECYCLE_SCRIPT
            ),
        )

    def _ssm(self) -> None:
        ssm, end = self.client("ssm"), time.monotonic() + SSM_WAIT_S
        while time.monotonic() < end:
            info = self._aws(
                "describe the SSM instance",
                lambda: ssm.describe_instance_information(
                    Filters=[{"Key": "InstanceIds", "Values": [self.out["SsmInstanceId"]]}]
                ),
            )
            if any(i["PingStatus"] == "Online" for i in info["InstanceInformationList"]):
                return
            time.sleep(15)
        raise GpuboxError(
            "health",
            "hyperpod-ssm-offline",
            "the cluster's SSM instance wasn't Online within 10 min",
            f"gpubox cluster create -d {self.dep} again; if it repeats, delete and create",
        )

    def _forward(self) -> None:
        """The SSM forward on 127.0.0.1 (checked loopback-only by tunnel.start), its port recorded once, then this
        run's own kubeconfig in the work dir."""
        port = self.ledger.replay().settings.get("tunnel_port") or tunnel.free_port()
        if tunnel.up(port) and not tunnel.reusable(port):  # busy, and not a loopback-only forward: a new port
            port = tunnel.free_port()
        self._setting("tunnel_port", port)
        if not tunnel.up(port):  # a loopback-only listener there already (`gpubox cluster tunnel`) is reused: kubectl's
            # TLS check against the cluster's own CA and name proves it reaches this cluster
            self.forward = tunnel.start(
                instance=self.out["SsmInstanceId"],
                host=self.out["EksEndpointHost"],
                port=port,
                region=self.region,
                env=self.env,
                log=state.dep_dir(self.dep) / "tunnel.log",
            )
        self.out["Port"] = port
        self.entry = spec.kubeconfig(
            arn=self.out["EksArn"],
            host=self.out["EksEndpointHost"],
            port=port,
            ca=self.out["Ca"],
            profile=self.profile,
            region=self.region,
        )
        self.kubeconfig = self.work / "kubeconfig"
        spec.add_entry(self.kubeconfig, self.entry)

    def _addon(self, name: str, request: dict | None = None) -> None:
        """The add-on `name` (CreateAddon's `request`, else the bare one), tagged, recorded once."""
        from botocore.exceptions import ClientError

        eks = self.client("eks")

        def create() -> dict:
            try:
                req = request or {"clusterName": self.n["eks"], "addonName": name}
                return {"arn": eks.create_addon(**req, tags=self.tag_map)["addon"]["addonArn"]}
            except ClientError as e:
                if _code(e) != "ResourceInUseException":
                    raise aws_error(e, f"create add-on {name}") from e
            return {
                "arn": self._aws(
                    "describe add-on",
                    lambda: eks.describe_addon(clusterName=self.n["eks"], addonName=name)["addon"]["addonArn"],
                )
            }

        self._made("eks-addon", name, create)

    def _addons(self) -> None:
        """HyperPod's add-ons (its nodes aren't Auto Mode's), vpc-cni at HyperPod's floor or later."""
        if not (addons := spec.hyperpod_addons()):
            return  # the ladder's test switch: the tier adds them itself
        for a in addons:
            self._addon(a, spec.addon_request(self.n["eks"], a))
        got = self._aws(
            "describe add-on vpc-cni",
            lambda: self.client("eks").describe_addon(clusterName=self.n["eks"], addonName="vpc-cni")["addon"][
                "addonVersion"
            ],
        )
        if not spec.version_at_least(got, spec.VPC_CNI_MIN):
            raise GpuboxError(
                "preflight",
                "hyperpod-step-failed",
                f"vpc-cni is {got}; HyperPod needs 1.18.3 or later",
                "update the vpc-cni add-on in the EKS console, then create again",
            )

    def _namespace(self) -> None:
        namespace(self.kubeconfig, self.out["EksArn"], ADDON_NS)

    def _hyperpod_chart(self) -> None:
        sh(
            [
                "helm",
                "upgrade",
                "--install",
                "hyperpod-dependencies",
                str(self.chart),
                "--namespace",
                "kube-system",
                *self.value_args,
                "--post-renderer",
                str(self.post_renderer),
                "--kubeconfig",
                str(self.kubeconfig),
                "--kube-context",
                self.out["EksArn"],
                "--timeout",
                "10m",
            ],
            env=self.env,
        )

    def _cluster(self) -> dict:
        sm = self.client("sagemaker")
        c = self._aws("describe the HyperPod cluster", lambda: sm.describe_cluster(ClusterName=self.n["hyperpod"]))
        tags = self._aws("list the cluster's tags", lambda: sm.list_tags(ResourceArn=c["ClusterArn"])["Tags"])
        if not spec.owned({t["Key"]: t["Value"] for t in tags}, self.dep, self.app):
            raise _not_owned("HyperPod cluster", self.n["hyperpod"])
        return c

    def _hyperpod(self) -> None:
        """CreateCluster with both groups, then InService and every node Ready, then each GPU node's GPU allocatable."""
        from botocore.exceptions import ClientError

        sm = self.client("sagemaker")

        def create() -> dict:
            try:
                req = spec.create_cluster_request(self.dep, self.doc, self.out)
                return {"arn": sm.create_cluster(**req)["ClusterArn"]}
            except ClientError as e:
                if _code(e) not in {"ResourceInUse", "ConflictException"} and "already exists" not in str(e):
                    raise aws_error(e, "create the HyperPod cluster") from e
            return {"arn": self._cluster()["ClusterArn"]}

        self.out["HyperPodArn"] = self._made("hyperpod-cluster", self.n["hyperpod"], create)["arn"]
        self._setting("hyperpod_arn", self.out["HyperPodArn"])
        want = dict(map(tuple, self.doc["hyperpod"]))
        gpus = spec.gpu_groups(self.doc)
        if not spec.hyperpod_addons():  # the ladder's test switch: no CNI yet, so InService is as far as nodes go
            want, gpus = {}, []
        end = time.monotonic() + CLUSTER_WAIT_S
        while time.monotonic() < end:
            status = self._cluster()["ClusterStatus"]
            if status in spec.CLUSTER_FAILED:
                raise GpuboxError(
                    "capacity",
                    "cluster-failed",
                    f"the HyperPod cluster went {status}; its log group says which step it missed",
                    f"gpubox cluster delete -d {self.dep}, then create again",
                )
            nodes = (
                json.loads(kubectl(self.kubeconfig, self.out["EksArn"], "get", "nodes", "--output=json"))["items"]
                if status == "InService"
                else []
            )
            if (
                status == "InService"
                and all(len(spec.ready_nodes(nodes, t)) >= c for t, c in want.items())
                and all(spec.gpus_ready(nodes, t, c, mig=bool(self.doc.get("mig"))) for t, c in gpus)
            ):
                return
            time.sleep(30)
        raise GpuboxError(
            "capacity",
            "cluster-failed",
            "the HyperPod nodes (and their GPUs) weren't ready within 45 min",
            f"gpubox cluster create -d {self.dep} again, or delete it",
        )

    def _observability(self) -> None:
        """The HyperPod observability add-on, after the Pod Identity agent and the nodes it needs. Created, not waited
        on (AWS sizes its pods for a 4xlarge node): `gpubox status` shows its state."""
        if not spec.hyperpod_addons():
            return  # the ladder's test switch: the tier adds it itself
        if "AmpWorkspaceArn" not in self.out:  # a stack still from before --hyperpod: the next resume updates it
            raise GpuboxError(
                "preflight",
                "hyperpod-step-failed",
                "the stack has no Prometheus workspace yet",
                f"gpubox cluster create -d {self.dep} again: it adds it to the stack",
            )
        self._addon(spec.OBSERVABILITY, spec.observability_addon(self.n["eks"], self.out))

    def _cloudwatch(self) -> None:
        """The CloudWatch add-on, after the stack's Pod Identity association and the operator's gpubox-cpu node. Created,
        not waited on: `gpubox status` shows its state."""
        if not spec.hyperpod_addons():
            return  # the ladder's test switch: a bare cluster stays bare
        self._addon(spec.CLOUDWATCH, spec.cloudwatch_addon(self.n["eks"], bool(self.doc["hyperpod"])))

    def _kuberay(self) -> None:
        values = self.work / "kuberay-values.yaml"
        values.write_text(yaml.safe_dump(spec.KUBERAY_VALUES), encoding="utf-8")
        kuberay(self.kubeconfig, self.out["EksArn"], self.post_renderer, self.kuberay_chart, values)

    def _priority_classes(self) -> None:
        """The Ray pods' PriorityClasses; cluster-scoped, they go with the cluster. On plain Auto Mode (no vpc-cni
        add-on to say so), also the ConfigMap that turns EKS's network-policy controller on."""
        if not self.doc["hyperpod"]:
            self._applied(
                "configmap",
                "amazon-vpc-cni",
                lambda: apply_manifest(self.kubeconfig, self.out["EksArn"], spec.NETWORK_POLICY_CONFIGMAP),
            )
        for pc in spec.priority_classes(self.dep):
            self._applied(
                "priority-class",
                pc["metadata"]["name"],
                lambda pc=pc: apply_manifest(self.kubeconfig, self.out["EksArn"], pc),
            )
        if not self.doc["hyperpod"]:
            # The EFA device plugins, which advertise the EFA devices and the GPUs of the node group a multi-node
            # deployment makes. They match no node until one exists, so they cost nothing on a cluster that never
            # runs one, and they never land on an Auto Mode node, which has its own.
            for ds in spec.efa.device_plugins(self.doc["region"]):
                self._applied(
                    "daemonset",
                    ds["metadata"]["name"],
                    lambda ds=ds: apply_manifest(self.kubeconfig, self.out["EksArn"], ds),
                )

    def _task_governance(self) -> None:
        self._addon(spec.TASK_GOVERNANCE)
        if not spec.hyperpod_addons():
            return  # the ladder's test switch: its pods may wait for the CNI the tier adds later
        self.client("eks").get_waiter("addon_active").wait(
            clusterName=self.n["eks"], addonName=spec.TASK_GOVERNANCE, WaiterConfig={"Delay": 15, "MaxAttempts": 60}
        )

    def _nodepool(self) -> None:
        """gpubox's NodePools, `gpubox-cpu` and `gpubox-cpu-mixed` always, `gpubox-gpu` and `gpubox-gpu-mixed` with a
        GPU pool; they live in the cluster and go with it. A spec with no GPU pool (a `--no-gpu` resume) deletes the
        live GPU ones, else Karpenter would go on launching GPU nodes. With --capacity-reservation, the GPU pools'
        own NodeClass first: Auto Mode's `default` one as the cluster has it, plus the reservations."""
        ctx = self.out["EksArn"]
        for mixed, name in ((False, spec.CPU_POOL), (True, spec.CPU_MIXED)):
            self._applied(
                "nodepool",
                name,
                lambda m=mixed: apply_manifest(self.kubeconfig, ctx, spec.cpu_nodepool(self.dep, mixed=m)),
            )
        held = bool(self.doc["gpu"] and self.doc.get("capacity_reservations"))
        if held:
            default = json.loads(
                kubectl(self.kubeconfig, ctx, "get", "nodeclasses.eks.amazonaws.com", "default", "--output=json")
            )
            self._applied(
                "nodeclass",
                spec.NODECLASS,
                lambda: apply_manifest(
                    self.kubeconfig, ctx, spec.gpu_nodeclass(self.dep, default, self.doc["capacity_reservations"])
                ),
            )
        if self.doc["gpu"]:
            for mixed, name in ((False, spec.POOL), (True, spec.GPU_MIXED)):
                self._applied(
                    "nodepool",
                    name,
                    lambda m=mixed: apply_manifest(
                        self.kubeconfig, ctx, spec.gpu_nodepool(self.dep, mixed=m, reserved=held)
                    ),
                )
        elif spec.pool_live(live := self.ledger.replay().live()):
            for name in [r.name for r in live if r.resource_kind == "nodepool" and r.name in spec.GPU_POOLS]:
                kubectl(self.kubeconfig, ctx, "delete", "nodepool", name, "--ignore-not-found")
                self.ledger.append("deleted", resource_kind="nodepool", name=name)

    def _kubeconfig(self) -> None:
        spec.add_entry(state.kubeconfig_path(), self.entry)


CLUSTER_GONE_S, STACK_GONE_S, REST_S, VERIFY_S = 30 * 60, 45 * 60, 15 * 60, 5 * 60
# A Describe's codes for a resource that is gone (beside EC2's *.NotFound and CloudFormation's "does not exist")
GONE_CODES = frozenset(
    {
        "ResourceNotFound",
        "ResourceNotFoundException",
        "404",
        "NoSuchBucket",
        "NoSuchEntity",
        "LoadBalancerNotFound",
        "ServerlessCacheNotFoundFault",
    }
)


def delete_steps(live_keys) -> tuple[str, ...]:
    """The delete's steps (M4e ruling 65, pure): HyperPod's only when the ledger recorded a HyperPod cluster."""
    hp = any(kind == "hyperpod-cluster" for kind, _ in live_keys)
    return (*(("quotas", "cluster") if hp else ()), "bucket", "stack", "logs", "verify")


class Delete:
    """Ruling 55's delete, in order, of what this machine's ledger recorded: each resource read by its recorded name
    and deleted only when keep_or_delete says it is ours; NotFound is gone. `run()` returns the receipt."""

    def __init__(self, session: boto3.Session, dep: str, app: str, ledger: Ledger, emit) -> None:
        self.s, self.dep, self.app, self.ledger, self.emit = session, dep, app, ledger, emit
        st = ledger.replay()
        self.region, self.settings = session.region_name, st.settings  # the session is pinned to the plan's region
        self.live = {(r.resource_kind, r.name): r for r in st.live()}
        self.n = spec.names(dep)
        self.receipt: dict = {"deleted": [], "kept": [], "leftovers": [], "billable": 0, "errors": []}
        self.step = ""  # the running step, for a long wait's progress events
        self.t0 = time.monotonic()  # the apply's start, for its progress events

    def client(self, name: str):
        return self.s.client(name, region_name=self.region, config=CONFIG)

    def _ours(self, kind: str, name: str, tags: dict) -> bool:
        if spec.keep_or_delete(name, tags, self.dep, self.app, recorded=name if (kind, name) in self.live else ""):
            return True
        self.receipt["kept"].append(f"{kind} {name} (not-owned: not this deployment's name and tags)")
        return False

    def _gone(self, kind: str, name: str) -> None:
        if (kind, name) in self.live:
            self.ledger.append("deleted", resource_kind=kind, name=name)
        self.receipt["deleted"].append(f"{kind} {name}")

    def _wait(self, seconds: float, gone, what: str, progress=None) -> None:
        """Polls `gone` every 15 s until it holds; `progress` (a callable returning a progress event's detail) is
        emitted as `step`'s event about every PROGRESS_S."""
        end, tick = time.monotonic() + seconds, Ticker(PROGRESS_S)
        while not gone():
            if progress is not None and tick() and (got := progress()):
                self.emit.emit("down-delete", "started", {"step": self.step, **got})
            if time.monotonic() > end:
                raise GpuboxError(
                    "teardown",
                    "delete-timeout",
                    f"{what} wasn't gone in {seconds // 60:g} min",
                    f"gpubox cluster delete -d {self.dep} again",
                )
            time.sleep(15)

    def run(self) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError

        for step in delete_steps(self.live):
            self.step = step
            self.emit.emit("down-delete", "started", {"step": step})
            try:
                getattr(self, f"_{step}")()
            except (ClientError, BotoCoreError) as e:
                raise teardown_error(e, step, self.dep) from e
            except GpuboxError as e:
                raise teardown_error(e, step, self.dep) from e
            self.emit.emit("down-delete", "succeeded", {"step": step})
        if self.receipt["leftovers"]:
            e = GpuboxError(
                "teardown",
                "left-over",
                f"still tagged with {self.dep}: {', '.join(self.receipt['leftovers'])}",
                f"gpubox cluster delete -d {self.dep} again; the receipt names each",
            )
            e.receipt = self.receipt  # pyrefly: ignore[missing-attribute]  the receipt goes with the failure
            raise e
        return self.receipt

    def _quotas(self) -> None:
        """Task governance's compute quotas and scheduler configs on this cluster: AWS needs them gone first."""
        arn = self.settings.get("hyperpod_arn")
        if not arn:
            return
        sm = self.client("sagemaker")
        quotas = [
            q["ComputeQuotaId"]
            for p in sm.get_paginator("list_compute_quotas").paginate(ClusterArn=arn)
            for q in p["ComputeQuotaSummaries"]
            if q.get("Status") != "Deleted"
        ]
        for q in quotas:
            sm.delete_compute_quota(ComputeQuotaId=q)
        configs = [
            c["ClusterSchedulerConfigId"]
            for p in sm.get_paginator("list_cluster_scheduler_configs").paginate(ClusterArn=arn)
            for c in p["ClusterSchedulerConfigSummaries"]
            if c.get("Status") != "Deleted"
        ]
        for c in configs:
            sm.delete_cluster_scheduler_config(ClusterSchedulerConfigId=c)
        self.receipt["deleted"] += [f"compute-quota {q}" for q in quotas] + [f"scheduler-config {c}" for c in configs]

    def _cluster(self) -> None:
        from botocore.exceptions import ClientError

        name, sm = self.n["hyperpod"], self.client("sagemaker")
        if ("hyperpod-cluster", name) not in self.live:
            return

        def described() -> dict | None:
            try:
                return sm.describe_cluster(ClusterName=name)
            except ClientError as e:
                if _code(e) not in {"ResourceNotFound", "ResourceNotFoundException"}:
                    raise aws_error(e, "describe the HyperPod cluster") from e
                return None

        if (c := described()) is not None:
            tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=c["ClusterArn"])["Tags"]}
            if not self._ours("hyperpod-cluster", name, tags):
                return
            if c["ClusterStatus"] != "Deleting":
                sm.delete_cluster(ClusterName=name)
            self._wait(CLUSTER_GONE_S, lambda: described() is None, "the HyperPod cluster")
        self._gone("hyperpod-cluster", name)

    def _stack_of(self) -> dict | None:
        from botocore.exceptions import ClientError

        try:
            s = self.client("cloudformation").describe_stacks(StackName=self.n["stack"])["Stacks"][0]
        except ClientError as e:
            if "does not exist" not in e.response.get("Error", {}).get("Message", ""):
                raise aws_error(e, "describe the stack") from e
            return None
        return None if s["StackStatus"] == "DELETE_COMPLETE" else s

    def _bucket(self) -> None:
        """The lifecycle bucket emptied by its exact name (no versioning), so DeleteStack can remove it."""
        from botocore.exceptions import ClientError

        s3, name = self.client("s3"), self.n["bucket"]
        try:
            tags = {t["Key"]: t["Value"] for t in s3.get_bucket_tagging(Bucket=name)["TagSet"]}
            if not spec.owned(tags, self.dep, self.app):
                self.receipt["kept"].append(f"s3-bucket {name} (not-owned)")
                return
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=name):
                if keys := [{"Key": o["Key"]} for o in page.get("Contents", [])]:
                    s3.delete_objects(Bucket=name, Delete={"Objects": keys})
        except ClientError as e:
            if _code(e) not in {"NoSuchBucket", "NoSuchTagSet"}:
                raise aws_error(e, "empty the lifecycle bucket") from e

    def _prestep(self) -> None:
        eks, ec2, cfn = self.client("eks"), self.client("ec2"), self.client("cloudformation")

        def associations(cluster: str) -> list[str]:
            pages = eks.get_paginator("list_pod_identity_associations").paginate(clusterName=cluster)
            return spec.own_associations([a for page in pages for a in page["associations"]])

        def enis(filters: list[dict]) -> list[dict]:
            return ec2.describe_network_interfaces(Filters=filters)["NetworkInterfaces"]

        def delete(kind: str, owner: str, ident: str) -> None:
            if kind == "pod-identity-association":
                eks.delete_pod_identity_association(clusterName=owner, associationId=ident)
            elif kind == "security-group":
                ec2.delete_security_group(GroupId=ident)
            else:
                ec2.delete_network_interface(NetworkInterfaceId=ident)

        def groups(filters: list[dict]) -> list[dict]:
            return ec2.describe_security_groups(Filters=filters)["SecurityGroups"]

        res = cfn.describe_stack_resources(StackName=self.n["stack"])["StackResources"]
        self.receipt["errors"] += spec.stack_prestep(res, associations, enis, delete, groups)  # best effort, logged
        if vpc := next((r.get("PhysicalResourceId") for r in res if r["ResourceType"] == "AWS::EC2::VPC"), None):
            eps = ec2.describe_vpc_endpoints(Filters=[{"Name": "vpc-id", "Values": [vpc]}])["VpcEndpoints"]
            self.receipt["kept"] += [k for k in spec.guardduty_kept(eps) if k not in self.receipt["kept"]]

    def _stack(self) -> None:
        name, cfn = self.n["stack"], self.client("cloudformation")
        if ("stack", name) not in self.live:
            return
        for attempt in range(2):  # DELETE_FAILED is retried once, the pre-step again first
            if (s := self._stack_of()) is None:
                break
            if not self._ours("stack", name, {t["Key"]: t["Value"] for t in s.get("Tags", [])}):
                return
            self._prestep()
            cfn.delete_stack(StackName=name)
            self._wait(
                STACK_GONE_S,
                lambda: (x := self._stack_of()) is None or x["StackStatus"] == "DELETE_FAILED",
                "the stack",
                lambda: stack_progress(cfn, name, since=self.t0, deleting=True),
            )
            if self._stack_of() is not None and attempt:
                raise GpuboxError(
                    "teardown",
                    "delete-failed",
                    f"the stack {name} is DELETE_FAILED twice",
                    "read its events in the CloudFormation console, then delete again",
                )
        self._gone("stack", name)
        for kind, n in [
            k for k in self.live if k[0] in {"eks-addon", "nodepool", "nodeclass", "priority-class", "configmap"}
        ]:
            self._gone(kind, n)  # they went with the stack's EKS cluster (Auto Mode's nodes too, [A11])

    def _logs(self) -> None:
        from botocore.exceptions import ClientError

        arn = self.settings.get("hyperpod_arn")
        hp = [f"/aws/sagemaker/Clusters/{self.n['hyperpod']}/{arn.rsplit('/', 1)[-1]}"] if arn else []
        # the stack took the CloudWatch groups; a node's Fluent Bit may have made one again before it went
        for group in hp + spec.cw_log_groups(self.n["eks"]):
            try:
                self.client("logs").delete_log_group(logGroupName=group)
                self.receipt["deleted"].append(f"log-group {group}")
            except ClientError as e:
                if _code(e) != "ResourceNotFoundException":
                    raise aws_error(e, "delete the cluster's log groups") from e

    def _described(self, arn: str) -> dict | None:
        """The resource's own record by its Describe, or None when the Describe says it is gone (real try 1: the tagging
        API lists deleted resources for minutes). A kind with no Describe here counts as found."""
        from botocore.exceptions import ClientError

        service, kind, ident = spec.describe_of(arn)
        ec2 = {
            "vpc-endpoint": ("describe_vpc_endpoints", "VpcEndpointIds", "VpcEndpoints"),
            "natgateway": ("describe_nat_gateways", "NatGatewayIds", "NatGateways"),
            "elastic-ip": ("describe_addresses", "AllocationIds", "Addresses"),
            "internet-gateway": ("describe_internet_gateways", "InternetGatewayIds", "InternetGateways"),
            "vpc": ("describe_vpcs", "VpcIds", "Vpcs"),
            "subnet": ("describe_subnets", "SubnetIds", "Subnets"),
            "security-group": ("describe_security_groups", "GroupIds", "SecurityGroups"),
            "route-table": ("describe_route_tables", "RouteTableIds", "RouteTables"),
            "network-interface": ("describe_network_interfaces", "NetworkInterfaceIds", "NetworkInterfaces"),
            "volume": ("describe_volumes", "VolumeIds", "Volumes"),
        }
        try:
            if service == "ec2" and kind == "instance":
                found = [
                    i
                    for r in self.client("ec2").describe_instances(InstanceIds=[ident])["Reservations"]
                    for i in r["Instances"]
                ]
                return found[0] if found else None
            if service == "ec2" and kind in ec2:
                op, key, out = ec2[kind]
                found = getattr(self.client("ec2"), op)(**{key: [ident]})[out]
                return found[0] if found else None
            if (service, kind) == ("sagemaker", "cluster"):
                return self.client("sagemaker").describe_cluster(ClusterName=arn)
            if (service, kind) == ("eks", "cluster"):
                return self.client("eks").describe_cluster(name=ident)["cluster"]
            if (service, kind) == ("eks", "podidentityassociation"):  # hyperpod try 6: the add-on's, after its cluster
                cluster, assoc = ident.split("/")[:2]
                return self.client("eks").describe_pod_identity_association(clusterName=cluster, associationId=assoc)[
                    "association"
                ]
            if (service, kind) == ("eks", "addon"):
                cluster, addon = ident.split("/")[:2]
                return self.client("eks").describe_addon(clusterName=cluster, addonName=addon)["addon"]
            if (service, kind) == ("cloudformation", "stack"):
                return self.client("cloudformation").describe_stacks(StackName=arn)["Stacks"][0]
            if (service, kind) == ("s3", "bucket"):
                self.client("s3").head_bucket(Bucket=ident)
                return {}
            if (service, kind) == ("elasticloadbalancing", "loadbalancer"):
                return self.client("elbv2").describe_load_balancers(LoadBalancerArns=[arn])["LoadBalancers"][0]
            if (service, kind) == ("aps", "workspace"):
                return self.client("amp").describe_workspace(workspaceId=ident)["workspace"]
            if (service, kind) == ("elasticache", "serverlesscache"):
                return self.client("elasticache").describe_serverless_caches(ServerlessCacheName=ident)[
                    "ServerlessCaches"
                ][0]
            if (service, kind) == ("iam", "role"):
                return self.client("iam").get_role(RoleName=ident.rsplit("/", 1)[-1])["Role"]
            if (service, kind) == ("iam", "instance-profile"):
                return self.client("iam").get_instance_profile(InstanceProfileName=ident.rsplit("/", 1)[-1])
            if (service, kind) == ("logs", "log-group"):
                name = ident.removesuffix(":*")
                groups = self.client("logs").describe_log_groups(logGroupNamePrefix=name)["logGroups"]
                return next((g for g in groups if g["logGroupName"] == name), None)
        except ClientError as e:
            code, msg = _code(e), e.response.get("Error", {}).get("Message", "")
            if code.endswith(".NotFound") or code in GONE_CODES or "does not exist" in msg:
                return None
            raise
        return {}

    def _verify(self) -> None:
        """Nothing tagged with this deployment is left: each tagging-API hit confirmed by its own Describe, retried for
        the API's lag (real try 1). Auto Mode's own leftovers (a PVC's EBS volume, a LoadBalancer Service's NLB) carry
        only EKS's tag for this cluster's name, so that tag is read too."""
        tagging, end = self.client("resourcegroupstaggingapi"), time.monotonic() + VERIFY_S

        def tagged(key: str, value: str) -> list[dict]:
            pages = tagging.get_paginator("get_resources").paginate(TagFilters=[{"Key": key, "Values": [value]}])
            return [r for p in pages for r in p["ResourceTagMappingList"]]

        while True:
            hits = spec.no_spot_requests(tagged("gpubox:deployment", self.dep)) + spec.not_instances(
                tagged(spec.AUTO_TAG, self.n["eks"])
            )
            left = [r for r in hits if spec.still_there(r["ResourceARN"], self._described(r["ResourceARN"]))]
            # Auto Mode's instances carry no gpubox tag: found by EKS's tag for this cluster's exact name
            auto = spec.auto_nodes_left(
                [
                    r
                    for p in spec.instance_pages(
                        self.client("ec2"), Filters=[{"Name": f"tag:{spec.AUTO_TAG}", "Values": [self.n["eks"]]}]
                    )
                    for r in p["Reservations"]
                ]
            )
            # a CloudWatch group Fluent Bit made carries no tag: found by this cluster's exact name
            cw = [
                g["logGroupName"]
                for g in self.client("logs").describe_log_groups(
                    logGroupNamePrefix=f"/aws/containerinsights/{self.n['eks']}/"
                )["logGroups"]
            ]
            if not (left or auto or cw) or time.monotonic() > end:
                self.receipt["leftovers"] = (
                    spec.left_over(left) + auto + [f"logs log-group {g.rsplit('/', 1)[-1]}" for g in cw]
                )
                # a log group bills only for what it stores: it is no running bill
                self.receipt["billable"] = sum(not x.startswith("logs ") for x in self.receipt["leftovers"])
                return
            time.sleep(30)
