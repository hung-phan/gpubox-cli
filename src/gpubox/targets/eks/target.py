"""The EKS target (M4 plan Tasks 4 to 7): the same generic Ray app gpubox ships to SageMaker, as a KubeRay RayService
in the person's own namespace, private because nothing has ingress. Task 4: the plan, read-only (rulings 6, 7, 8, 12,
14, 24 and 25): the context's cluster entry, the ledger's identity, prepare's selection and bundle, preflight's
refusals, the render and its linter, preflight's cluster reads, and the live objects, as one request per manifest."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from gpubox import config, state
from gpubox.config import APP_FILE, AppConfig, EksConfig, TargetName, load_app
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.base import ApprovalCheck, PlanContext, TargetPlan, consent_failures
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.eks import hyperpod, lifecycle, logs as eks_logs, teardown
from gpubox.targets.eks.kube import Kube, pin, shown_context
from gpubox.targets.eks.plan.deploy import DeployPlanner
from gpubox.targets.eks.plan.lifecycle import DeployedPlanner
from gpubox.targets.eks.ship import ShipMode
from gpubox.targets.eks.workload import DeployFlow
from gpubox.targets.eks.workloads import workload_for, workload_of
from gpubox.targets.sagemaker import aws as sm_aws
from gpubox.targets.smoke import smoke_of

if TYPE_CHECKING:
    from gpubox.consent import Approval
    from gpubox.events import Emitter


def not_built(command: str, milestone: str = "M4b") -> GpuboxError:
    return GpuboxError(
        "preflight",
        "not-implemented",
        f"`gpubox {command}` on an EKS deployment is not in this build yet",
        f"it lands in {milestone}",
    )


PINNED = frozenset({"deploy", "start", "idle"})  # the applies that pin the plan's HyperPod cluster (review I2)


def same_place(dep: str, context: str | None, namespace: str | None) -> None:
    """Ruling 7 for every command but plan and deploy (review M1): they act where the ledger header says the
    deployment lives, so a --context or -n naming anywhere else is refused rather than silently ignored."""
    h = Ledger(state.ledger_path(dep)).replay().header
    if h is None or (context or h["context"], namespace or h["namespace"]) == (h["context"], h["namespace"]):
        return
    raise GpuboxError(
        "preflight",
        "context-differs",
        f"--context or -n names another context or namespace than the "
        f"one {dep} lives in ({shown_context(h['context'])}, {h['namespace']})",
        f"drop --context and -n: gpubox acts on {dep} where it lives",
    )


def pin_consent(plan: dict, emit) -> None:
    """hyperpod.pin, its refusal filed as the approval's `consent` failure (ruling 41; KubeConsent.pinned's)."""
    with consent_failures(plan, emit):
        hyperpod.pin(plan)


@dataclasses.dataclass(frozen=True)
class KubeConsent:
    """One approved EKS apply's checks before any write (P6; review I5), each refusal a `consent` failure: approved()
    for the cluster, pinned() for the plan's HyperPod cluster too, operator() for S3 mode's AWS session."""

    plan: dict
    approval: Approval
    emit: Emitter

    def approved(self) -> Kube:
        """The approval names this plan and its hash holds, then the context still points at the plan's cluster
        (kube.pin: identity-mismatch), and only then a fresh render (targets.rerender) hashes the same."""
        plan, check = self.plan, ApprovalCheck(self.plan, self.approval)
        with consent_failures(plan, self.emit):
            check.bound()
            smoke_of(plan)  # a smoke request with no body is refused before any write (N2)
            pin(plan["context"], plan)
            check.fresh()
            return Kube(plan["context"], plan["namespace"])

    def pinned(self) -> Kube:
        """approved(), then (deploy, start and idle only: PINNED) the plan's HyperPod cluster still orchestrates its
        EKS cluster (ruling 41)."""
        kube = self.approved()
        if self.plan["command"] in PINNED:
            pin_consent(self.plan, self.emit)
        return kube

    def operator(self) -> sm_aws.OperatorAws | None:
        """S3 mode's operator session for an approved apply (aws.connect_operator, after approved()), or None."""
        plan = self.plan
        reqs = plan.get("requests") or []
        if not (plan.get("ship_mode") == ShipMode.S3 or teardown.blob_requests(reqs) or teardown.runs_requests(reqs)):
            return None
        with consent_failures(plan, self.emit):
            return sm_aws.connect_operator(config.UserConfig.load(), plan, self.approval)


def approved_down(plan: dict, approval: Approval, emit: Emitter) -> dict:
    """The approved EKS down (a deployment's and a training run's)."""
    teardown.lint(plan["requests"], plan["deployment"], account=plan.get("account"), region=plan.get("region"))
    gate = KubeConsent(plan, approval, emit)
    kube = gate.approved()  # before any cluster call
    return teardown.down(plan, emit, kube=kube, aws=gate.operator())


class EksTarget:
    """The EKS target: the deploy plan and its approved apply, idle, stop and start (M4b), status and down."""

    name = TargetName.EKS
    logs = staticmethod(eks_logs.read)

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "benchmark":  # from the ledger and plan.json alone, no kubectl call
            from gpubox import bench

            return bench.plan_benchmark(ctx, st=DeployedRecord(ctx.app.deployment).ledger())
        plans = {
            "deploy": lambda: DeployPlanner.of(ctx).plan(),
            "down": DeployedPlanner(ctx).down,
            "idle": DeployedPlanner(ctx).idle,
            "stop": DeployedPlanner(ctx).stop,
            "start": DeployedPlanner(ctx).start,
        }
        if ctx.command not in plans:
            raise not_built(ctx.command)
        return plans[ctx.command]()

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """deploy plans gpubox.toml; down, idle, stop, start, invoke and benchmark act on what is deployed: the ledger header's
        context and namespace, and the last plan's model, revision, task and idle (as SageMaker's deployed_config, with no
        region). idle's own verb is set by its caller (the CLI, targets.rerender)."""
        if command == "deploy":
            return load_app(state.indexed_app_dir(deployment) / APP_FILE)
        if command not in {"benchmark", "down", "idle", "invoke", "start", "stop"}:
            raise not_built(command)
        record = DeployedRecord(deployment)
        if command == "invoke":
            record.refuse_if_deleted()
        h, facts = record.ledger().header or {}, record.facts()  # ledger() refuses a ledger with none
        return AppConfig(
            deployment=deployment,
            app=deployment,
            model=facts.get("model", ""),
            revision=facts.get("revision", ""),
            template=facts.get("template", ""),
            task=facts.get("task", ""),
            target=TargetName.EKS,
            idle="off" if (state.last_plan(deployment) or {}).get("idle") == "off" else "on",
            eks=EksConfig(h["context"], h["namespace"]),
            v=config.VERSION,
        )

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        if serving:
            raise not_built("status --serving")
        from gpubox.targets.eks import status

        return status.status(deployment, profile)

    def apply(self, plan: dict, approval, emit) -> dict:
        command, gate = plan["command"], KubeConsent(plan, approval, emit)
        if command in {"stop", "start"}:  # the deployed workload's (the ledger says which)
            work = workload_of(DeployedRecord(plan["deployment"]).ledger())(plan)
            return (work.stop if command == "stop" else work.start)(emit, gate.pinned)
        if command == "idle":
            return lifecycle.idle(plan, emit, kube=gate.pinned())
        if command == "benchmark":
            from gpubox import bench

            return bench.run_eks(plan, emit, kube=gate.approved())
        if command != "deploy":  # down runs through teardown
            raise not_built(command)
        kube = gate.pinned()
        return DeployFlow(plan, emit, kube=kube, aws=gate.operator()).run(workload_for(plan))

    def teardown(self, plan: dict, approval, emit) -> dict:
        return approved_down(plan, approval, emit)
