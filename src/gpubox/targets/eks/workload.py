"""What an approved EKS deploy runs, whatever it deploys: the Workload Protocol (a KubeRay RayService, or SGLang's
StatefulSet), DeployFlow, the one deploy template both go through (events.FLOWS["eks-deploy"]'s phases), and the
steps every EKS apply shares: the ledger's record and S3 mode's staging."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Protocol, TypeVar

from gpubox import state, targets
from gpubox.config import TargetName
from gpubox.events import BUNDLE_SKIPPED, CONFIGMAP_SKIPPED
from gpubox.ledger import HEADER_TARGET_FIELDS, Ledger, finished, rotate
from gpubox.phases import Phases
from gpubox.plan import STAGED_EITHER_WAY
from gpubox.ship import bundle as bundles, deps, leases, model_dir
from gpubox.targets.blobs import release_prefixes, stage_one
from gpubox.targets.eks import efa_pool, hyperpod, namespace, pod_role
from gpubox.targets.eks.plan_view import EksPlan, Kind

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.events import Emitter, PhaseDetail
    from gpubox.ledger import LedgerState
    from gpubox.targets.base import Command, TargetPlan
    from gpubox.targets.eks.kube import Kube
    from gpubox.targets.sagemaker.aws import OperatorAws

T = TypeVar("T")


class DeployedPlans(Protocol):
    """What plan_lifecycle plans with (plan.lifecycle.DeployedPlanner): the deployment, and the RayService's own
    stop and start plans."""

    @property
    def dep(self) -> str: ...

    def rayservice_stop(self) -> TargetPlan: ...

    def rayservice_start(self) -> TargetPlan: ...


class Workload(Protocol):
    """One deployed workload's own steps. The deploy's run inside DeployFlow.run's phases; stop and start are whole
    approved applies; plan_lifecycle plans stop and start from what is deployed."""

    @property
    def stages(self) -> bool:
        """Whether the deploy stages S3 mode's weights (stage-weights) and checks again what's live after it."""
        ...

    def check(self, flow: DeployFlow, live: dict) -> bool:
        """apply-check's refusals before any write; True when the plan changes something."""
        ...

    def apply(self, flow: DeployFlow, live: dict, changed: bool, out: PhaseDetail) -> None:
        """The `apply` phase's writes, then flow.landed (plan.json, once the apply has landed)."""
        ...

    def come_up(self, flow: DeployFlow, live: dict, changed: bool) -> None:
        """The waits after the apply, each in its own phase."""
        ...

    def prove(self, flow: DeployFlow) -> None:
        """Ruling 10's proof before the smoke: what serves is the plan's."""
        ...

    def smoke(self, flow: DeployFlow) -> PhaseDetail:
        """The smoke phase's detail."""
        ...

    def ready(self, flow: DeployFlow) -> None:
        """The `ready` phase's wait, before the index says serving."""
        ...

    def stop(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        """The approved stop; `connect`: the consent checks, then the pinned cluster."""
        ...

    def start(self, emit: Emitter, connect: Callable[[], Kube]) -> dict:
        """The approved start; `connect` as stop's."""
        ...

    @staticmethod
    def plan_lifecycle(planner: DeployedPlans, st: LedgerState, command: Command, /) -> TargetPlan:
        """stop's or start's plan, from what is deployed (`st`: deployed_ledger's)."""
        ...


def record(ledger: Ledger, plan: dict) -> None:
    """Ruling 25: the EKS header (its five identity fields) for a first plan, else a `plan` record. A deploy over a
    finished generation (a complete down) rotates it first, so the new header pins where this one deploys. A deploy
    records the wake, window and idle it was approved with, and an idle its setting (targets.last_window)."""
    if plan["command"] in {"deploy", "train"} and finished(ledger.replay()):
        rotate(ledger.path)
    command = plan["command"]
    keys = ("wake", "warm_s", "idle") if command in targets.WARMS else ("idle",) if command == "idle" else ()
    window = {k: plan[k] for k in keys if k in plan}
    if ledger.records():
        pins = {"hyperpod_arn": plan.get("hyperpod_arn")} if command in hyperpod.PINS else {}  # hyperpod.header_of
        ledger.append("plan", plan_hash=plan["plan_hash"], command=plan["command"], **window, **pins)
        return
    ledger.append(
        "header",
        deployment=plan["deployment"],
        target=plan.get("target", TargetName.EKS),
        plan_hash=plan["plan_hash"],
        command=plan["command"],
        **{k: plan[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS]},
        **({"hyperpod_arn": plan["hyperpod_arn"]} if plan.get("hyperpod_arn") else {}),
        **window,
    )


def staged(plan: dict) -> list[dict]:
    """The plan's S3 creates and reuses, which stage-weights stages (pure): never its release requests, which ready
    runs."""
    return [
        r
        for r in plan["requests"]
        if str(r.get("api")).startswith("s3:")
        and r["action"] in STAGED_EITHER_WAY
        and r["kind"] in {"weights", "model-dir"}
    ]  # a training run's dataset has its own phase (eks.train.run)


def stage(phases: Phases, plan: dict, *, s3, ledger: Ledger) -> None:
    """The `stage-weights` phase (ruling 36), after consent (ruling 6): in S3 mode, as SageMaker stages them, the
    weights from this machine into weights/ (stage_one; the lease's body says eks, so no SageMaker down calls it
    stale), then the code-free one prefix (ModelDir.build with an empty bundle: the code rides the ConfigMap), its
    deps checked against the plan's sha and the manifest last. ConfigMap mode stages nothing: the worker fetches."""
    reqs = staged(plan)
    with phases.run("stage-weights") as out:
        if not reqs:
            out["skipped"] = CONFIGMAP_SKIPPED
        for r in reqs:
            if r["kind"] == "weights":
                # a planned `none` (ship.staged_before) stages as a create: a complete prefix is reused by its
                # manifest, and one deleted since is staged again, never refused on a plan that lists it as none again
                out.update(stage_one({**r, "action": "create"}, plan, s3=s3, ledger=ledger, target=TargetName.EKS))
                continue
            q, empty = r["request"], bundles.build_files([])
            hit = deps.verified(q["DepsLock"], q["Deps"]) if q.get("Deps") else None
            ledger.append("blob", bucket=q["Bucket"], prefix=q["Prefix"], content_hash=empty.sha256, role="model-dir")
            leases.LeaseStore(s3, q["Bucket"]).put(
                q["Lease"], plan["deployment"], plan["plan_hash"], target=TargetName.EKS
            )
            add_model_dir(
                out,
                model_dir.ModelDir(s3, q["Bucket"], q["Prefix"]).build(
                    digest=q["Prefix"].rstrip("/").rsplit("/", 1)[-1],
                    bundle=empty,
                    deps_path=hit.path if hit else None,
                    weights_prefix=q.get("Weights"),
                    files=q.get("Files") or [],
                    run_prefix=q.get("Run"),
                    run_files=[(n, e) for n, e in q.get("RunFiles") or []],
                ),
            )


def add_model_dir(out: PhaseDetail, built: PhaseDetail) -> None:
    """stage-weights' detail with the model-dir build's added (pure): the files of both, reused only when both were;
    the weights' own counts are never replaced (trial 23: "files": 0 beside the weights' bytes)."""
    files, reused = out.get("files"), out.get("reused")
    out.update(built)
    if files is not None:
        out["files"] = files + built.get("files", 0)
    if reused is not None:
        out["reused"] = reused and built.get("reused", True)


@dataclasses.dataclass
class DeployFlow:
    """One approved EKS deploy (`schedule_s`: pods-scheduled's deadline, SCHEDULE_S by default; tests shorten it;
    `aws`: S3 mode's operator session, which stages). It holds the deployment's ledger and phases."""

    plan: dict
    emit: Emitter
    kube: Kube
    aws: OperatorAws | None = None
    schedule_s: int | None = None
    ledger: Ledger = dataclasses.field(init=False)
    phases: Phases = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.ledger, self.phases = Ledger(state.ledger_path(self.dep)), Phases(self.emit)

    @property
    def dep(self) -> str:
        return self.plan["deployment"]

    @property
    def requests(self) -> list[dict]:
        """The requests kubectl applies, in plan order."""
        return EksPlan(self.plan).applied.requests

    def live(self) -> dict:
        """Each applied request's live object (None: not there), keyed by (kind, name)."""
        return {(r["kind"], r["name"]): self.kube.get(r["kind"], r["name"]) for r in self.requests}

    def bundle(self) -> None:
        """The `bundle` phase: the approving render's code ConfigMap (the hash matched), or skipped for none (an LLM
        ships no code, ruling 35, as SageMaker's vLLM)."""
        with self.phases.run("bundle") as out:
            if (code := EksPlan(self.plan).applied.find(Kind.CONFIGMAP)) is None:
                out["skipped"] = BUNDLE_SKIPPED
            else:
                cm = code["request"]
                out.update(
                    files=len(cm.get("data") or {}) + len(cm.get("binaryData") or {}),
                    bytes=len(json.dumps(cm).encode()),
                )

    def apply_check(self, check: Callable[[dict], T]) -> tuple[dict, T]:
        """The `apply-check` phase, before staging (a dry run the cluster refuses costs no upload): the plan's namespace
        made first, on a cluster gpubox made (its dry runs need it), then what's live, and check's verdict on it."""
        with self.phases.run("apply-check"):
            namespace.make(self.kube, self.plan)
            live = self.live()
            return live, check(live)

    def landed(self, out: PhaseDetail, changed: bool) -> None:
        """Once the apply has landed: plan.json, which idle and start replay (so a deploy that failed or was stopped
        before its apply leaves the last applied one there: review I1), and whether it reused everything."""
        state.atomic_write_json(state.plan_path(self.dep), self.plan)
        out["reused"] = not changed

    def run(self, workload: Workload) -> dict:
        """The approved deploy: the ledger's record and the index, then bundle, apply-check, S3 mode's stage-weights
        (stage), the apply (the live objects checked again when staging ran), the workload's waits, smoke
        and ready, which releases S3 mode's earlier copies once the new one serves (review I3). Any failure leaves the
        index `failed`."""
        plan, dep = self.plan, self.dep

        record(self.ledger, plan)
        state.update_deployment(
            dep,
            context=plan["context"],
            cluster_arn=plan["cluster_arn"],
            namespace=plan["namespace"],
            state="deploying",
        )
        try:
            self.bundle()
            live, changed = self.apply_check(lambda now: workload.check(self, now))
            if workload.stages:
                s3 = self.aws.client("s3") if self.aws is not None else None
                stage(self.phases, plan, s3=s3, ledger=self.ledger)
            with self.phases.run("apply") as out:
                if workload.stages and staged(plan):  # staging took a while: check what's live again
                    live = self.live()
                    changed = workload.check(self, live)
                if pod_role.planned(plan):  # before any pod: the role its pods' copy reads with (human 2026-11-15)
                    out["pod_identity_writes"] = pod_role.PodRoles(plan, self.ledger).apply()
                if efa_pool.planned(plan):  # before any pod: the EFA nodes they run on (human 2026-11-18)
                    out["efa_pool_writes"] = efa_pool.EfaPools(plan, self.ledger).apply()
                workload.apply(self, live, changed, out)
            workload.come_up(self, live, changed)
            with self.phases.run("smoke") as out:
                workload.prove(self)
                out.update(workload.smoke(self))
            with self.phases.run("ready") as out:
                workload.ready(self)
                state.update_deployment(dep, state="serving")
                warnings = release_prefixes(plan, out, aws=self.aws, ledger=self.ledger) if self.aws is not None else []
        except BaseException:
            state.update_deployment(dep, state="failed")
            raise
        return {
            "command": "deploy",
            "deployment": dep,
            "target": TargetName.EKS,
            "namespace": plan["namespace"],
            "context": plan["context"],
            "idle": plan["idle"],
            **({"warnings": warnings} if warnings else {}),
        }
