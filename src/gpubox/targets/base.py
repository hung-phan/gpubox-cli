"""The target protocol. M1a part B registers SageMaker here; providers follow in M2 and EKS in M4."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from gpubox import targets
from gpubox.errors import GpuboxError
from gpubox.plan import plan_hash

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from datetime import datetime
    from pathlib import Path

    from gpubox.config import AppConfig, UserConfig
    from gpubox.consent import Approval
    from gpubox.detect import Detection
    from gpubox.detect.hub import HubMeta
    from gpubox.events import Emitter


class Command(str, Enum):
    """The consent-gated commands: the only ones that file a plan. This order is gpubox approve's --command choices."""

    DEPLOY = "deploy"
    STOP = "stop"
    START = "start"
    IDLE = "idle"
    DOWN = "down"
    BENCHMARK = "benchmark"
    TRAIN = "train"

    __str__ = str.__str__
    __format__ = str.__format__


@dataclass(frozen=True)
class PlanOptions:
    """A command's flags that change its plan (the cli passes them to the planning step; the plan records what it
    takes, this object is never hashed). `accept_quality_risk`: --accept-quality-risk, which the plan records
    (quality_risk, hashed) and consent shows. `idle`: gpubox idle on|off, the plan's setting. `purge`: down --purge, a
    training run's only. `hold_s`: start --hold, the plan's hold (hashed); a plain start never holds (Q3)."""

    instance_type: str | None = None
    accept_quality_risk: bool = False
    idle: str | None = None
    purge: bool = False
    hold_s: int | None = None


@dataclass
class PlanContext:
    command: str
    app: AppConfig
    user: UserConfig
    region: str | None
    detection: Detection | None
    profile: str | None = None
    context: str | None = None
    namespace: str | None = None
    app_dir: Path | None = None  # the directory being planned (where gpubox.toml was found)
    # gpubox plan|deploy --accept-quality-risk, or the approved plan's own quality_risk on its re-render (R9)
    accept_quality_risk: bool = False
    extras: dict[str, Detection] = field(default_factory=dict)  # [weights.<name>]'s Hub reads, by name (part C)
    model_reads: tuple[Detection, ...] = ()  # part D: each [models.<name>] table's Hub read, in declared order
    code_repos: dict[str, HubMeta] = field(default_factory=dict)  # E2: each repo auto_map names code in, read pinned


@dataclass
class TargetPlan:
    target_fields: dict  # sagemaker: account, region; eks: context, the cluster_* pin, namespace, ship_mode
    requests: list[dict]  # [{"kind", "name", "action", "request"}], the exact request set consent covers
    instance_type: str | None
    price_per_hour: dict | str  # {"usd", "source", "as_of"} or "unknown"
    idle_tail: dict | str  # {"to_zero_copies_s", "to_zero_instances_s"} or "unknown"
    quota_checks: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)  # [{path, pattern}]: files the code bundle left out
    wake: str | None = None  # SageMaker: "start" or "traffic" (P6 design 3.6)
    warm_s: int | None = None  # the warm window, relative; the apply fills in the absolute time
    # The one real request the apply sends before it reports success (deploy and start; invoke/defaults.py): hashed.
    smoke: dict | None = None  # {content_type, accept?, custom_attributes?, body_base64}
    contract: dict | None = None  # the deployment's contract (Contract.to_dict): routes, engine, served names; hashed
    # Not hashed: what they describe is in `requests` and `contract`, which are (Task 10)
    engine: dict | None = None  # family, version, image_tag, accelerator, network, engine_args, sizing, availability
    selection: dict | None = None  # task, task_reason, engine_reason, goal, pooling, prompts, notes
    quality_risk: tuple[str, ...] = ()  # the [engine_args] quality risks the plan accepts: hashed (what is approved)
    recommendation_note: str = ""  # why there is none (vLLM, an own image, no feasible type): shown, not hashed
    recommendation: dict | None = None  # recommend.rank(...)[0] (non-LLM plans): shown at consent, not hashed (advice)
    alternatives: list[str] = field(default_factory=list)  # InstanceWalk.pick's next 2 with quota: not hashed (advice)
    deps: dict | None = (
        None  # a Ray app's vendored deps (prepare.deps_doc): not hashed, the deps request (and its lock) is
    )
    # recommend --benchmark (bench.plan_benchmark): what it runs on, its caps and its bound; hashed, the card shows it
    benchmark: dict | None = None
    # deploy --from-run: the run's eval gate (gate.verdict), computed once per render; hashed (R9: it is approved),
    # and a failed one shows first on the card and takes `gpubox approve`'s override words
    gate: dict | None = None
    # Bedrock (B6): {input_per_1k, output_per_1k, source, as_of} or "unknown"; hashed
    token_price: dict | str | None = None
    per_instance: int = (
        1  # copies one instance runs (render.per_instance); hashed when above 1, the requests count in it
    )
    hold_s: int | None = None  # [scale] hold or start --hold: the hold's length; hashed when set (apply.idle_from_at)
    idle_after_s: int | None = None  # [scale] idle_after, carried by stop, start and idle; hashed when set
    # part D: each [models.<name>] model, {name, slot, model, revision, engine, gpus, ic, smoke, contract}; hashed
    # when set, and carried by stop, start and idle
    models: list[dict] = field(default_factory=list)


class Target(Protocol):
    name: str

    def plan(self, ctx: PlanContext) -> TargetPlan:
        """Read-only. Makes no write calls under any identity."""

    def apply(self, plan: dict, approval: Approval, emit: Emitter) -> dict:
        """Runs after consent only. Re-renders and refuses a changed hash, pins the identity, assumes the
        `gpubox` operator role for this one plan, writes the ledger before each create, emits the flow's phases, and
        returns the result detail."""

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """What `command` acts on: `deploy` plans gpubox.toml; the FROM_DEPLOYED commands (and invoke) act on what is
        deployed, so their approval's re-render agrees whatever gpubox.toml says."""

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        """Read-only status for `gpubox status` (with its --profile) and the UI. `serving` (--serving only, never the
        UI's): also the engine's serving metrics from a copy that is already up, by one request to it (traffic)."""

    def teardown(self, plan: dict, approval: Approval, emit: Emitter) -> dict:
        """Runs after consent only. Stops billing first, deletes from the ledger, runs the verify sweep."""


class LogSource(Protocol):
    """A target's container log reader (its `logs`): `gpubox logs` and gpubox ui's logs route read through it."""

    def __call__(
        self,
        dep: str,
        start_at: datetime,
        /,
        *,
        follow: bool,
        until: datetime | None = None,
        profile: str | None = None,
    ) -> Iterator[dict]: ...


class ResultView(Protocol):
    """A target's text for a finished apply (gpubox approve's lines), from the apply's result."""

    def lines(self, result: dict) -> list[str]: ...


@dataclass(frozen=True)
class ApprovalCheck:
    """The checks each target's apply runs before any write, in the order the target needs (spec 7, hand-off step 2):
    bound() before anything else, fresh() once the target's own pins have passed."""

    plan: dict
    approval: Approval

    def bound(self) -> None:
        """The approval names this plan, and the plan's contents still hash to its plan_hash (M3: the requests run
        are the ones the hash covers)."""
        if (self.approval.deployment, self.approval.plan_hash) != (self.plan["deployment"], self.plan["plan_hash"]):
            raise GpuboxError("preflight", "plan-changed", "the approval is for another plan", "plan again")
        if plan_hash(self.plan) != self.plan["plan_hash"]:
            raise GpuboxError(
                "preflight",
                "plan-changed",
                "the plan's contents don't match its hash",
                "plan again and approve the new plan",
            )

    def fresh(self) -> dict:
        """The approved plan rendered once more (targets.rerender): minutes can pass between the card and "yes". A
        render with another hash is plan-changed. Returns the render."""
        plan = self.plan
        fresh = targets.rerender({"deployment": plan["deployment"], "command": plan["command"], "plan": plan})
        if fresh["plan_hash"] != plan["plan_hash"]:
            raise GpuboxError(
                "preflight",
                "plan-changed",
                "the plan changed after it was approved",
                "plan again and approve the new plan",
            )
        return fresh


@contextmanager
def consent_failures(plan: dict, emit: Emitter) -> Generator[None, None, None]:
    """A refusal inside is the approval's `consent failed` event, filed once (e.emitted: no terminal event repeats it)."""
    try:
        yield
    except GpuboxError as e:
        emit.emit("consent", "failed", {"plan_hash": plan["plan_hash"]}, error=e)
        e.emitted = True
        raise
