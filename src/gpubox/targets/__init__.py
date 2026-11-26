"""Deploy targets and their registry. SageMaker, Bedrock, EKS and cluster."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from gpubox.config import TargetName
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from pathlib import Path

    from gpubox.card.rows import CardRows
    from gpubox.config import AppConfig
    from gpubox.targets.base import ResultView, Target

MILESTONE: dict[str, str] = {
    TargetName.SAGEMAKER: "M1a part B",
    TargetName.SAGEMAKER_TRAINING: "M1c",
    TargetName.BEDROCK: "M2",
    TargetName.EKS: "M4",
    TargetName.EKS_TRAINING: "distributed training B",
    TargetName.CLUSTER: "M4e",
}
BUILTIN: dict[str, tuple[str, str]] = {  # imported on first use (boto3)
    TargetName.SAGEMAKER: ("gpubox.targets.sagemaker.target", "SageMakerTarget"),
    TargetName.SAGEMAKER_TRAINING: ("gpubox.targets.sagemaker.train", "TrainingTarget"),
    TargetName.BEDROCK: ("gpubox.targets.bedrock.target", "BedrockTarget"),
    TargetName.EKS: ("gpubox.targets.eks.target", "EksTarget"),
    TargetName.EKS_TRAINING: ("gpubox.targets.eks.train", "EksTrainingTarget"),
    TargetName.CLUSTER: ("gpubox.targets.cluster.target", "ClusterTarget"),
}
FROM_DEPLOYED = (
    "down",
    "stop",
    "start",
    "idle",
    "benchmark",
)  # they plan what is deployed, never gpubox.toml (spec 8.3; Tasks 9-11)
# each target's card rows (card.rows.CardRows); every other plan's card reads SageMaker's, whose lines check the plan's
# own target, as the card always did
CARD_ROWS: dict[str, str] = {TargetName.CLUSTER: "gpubox.targets.cluster.spec"}
# each target's result text (base.ResultView), imported on first use as BUILTIN's are; a training run's views are its
# platform's (an EKS run's down is the EKS down)
VIEWS: dict[str, tuple[str, str]] = {
    TargetName.SAGEMAKER: ("gpubox.targets.sagemaker.view", "SageMakerView"),
    TargetName.SAGEMAKER_TRAINING: ("gpubox.targets.sagemaker.view", "SageMakerView"),
    TargetName.BEDROCK: ("gpubox.targets.bedrock.view", "BedrockView"),
    TargetName.EKS: ("gpubox.targets.eks.view", "EksView"),
    TargetName.EKS_TRAINING: ("gpubox.targets.eks.view", "EksView"),
    TargetName.CLUSTER: ("gpubox.targets.cluster.view", "ClusterView"),
}
WARMS = ("deploy", "start")  # the commands that warm a copy: each one's approval covers a wake and a window
_REGISTRY: dict[str, Target] = {}


def register(target: Target) -> None:
    _REGISTRY[target.name] = target


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def get(name: str) -> Target:
    if name not in _REGISTRY and name in BUILTIN:
        module, cls = BUILTIN[name]
        register(getattr(importlib.import_module(module), cls)())
    try:
        return _REGISTRY[name]
    except KeyError:
        raise GpuboxError(
            "preflight",
            "target-unavailable",
            f"this gpubox build has no {name} target yet",
            f"it lands in {MILESTONE.get(name, 'a later milestone')}; until then init, plan checks, "
            "ls, events and ui work",
        ) from None


def card_rows(name: str) -> CardRows:
    """The card rows of the target `name` (imported on first use, as `get` does, but no target is made)."""
    return importlib.import_module(CARD_ROWS.get(name, "gpubox.targets.sagemaker.card")).ROWS


def result_view(name: str) -> ResultView:
    """The result text of the target `name`, the plan's (a SageMaker result carries no `target`)."""
    module, cls = VIEWS[name]
    return getattr(importlib.import_module(module), cls)()


def config_for(command: str, deployment: str) -> AppConfig:
    """What `command` acts on for a deployment, from its target (Target.config_for): for the FROM_DEPLOYED commands
    and invoke, what is deployed. Only built targets answer; the others are target-unavailable."""
    from gpubox import state

    return get((state.get_deployment(deployment) or {}).get("target", TargetName.SAGEMAKER)).config_for(
        command, deployment
    )


def last_window(deployment: str) -> dict:
    """{"wake", "warm_s"} (and "idle" and a hold's "hold_s", once recorded) as the human last approved them for a
    deploy or a start of this deployment (Q4/R5), or {}:
    from the ledger's plan records (LedgeredWriter.record_plan writes each applied plan's), newest first, else from plan.json
    when it is a deploy or start plan (a ledger from before the window was recorded). A stop warms nothing, so its own
    window is None, and a down has no wake: neither one hides the window or the wake the next start or deploy keeps."""
    from gpubox import state
    from gpubox.ledger import Ledger

    st = Ledger(state.ledger_path(deployment)).replay()
    recorded = [r for r in (st.header, *st.plans) if r is not None]
    for rec in [*reversed(recorded), state.last_plan(deployment) or {}]:
        if rec.get("command") in WARMS and "wake" in rec and "warm_s" in rec:
            return {k: rec[k] for k in ("wake", "warm_s", "idle", "hold_s") if k in rec}
    return {}


def deploy_choices(cfg: AppConfig, last: dict | None) -> dict:
    """Q4/R5: the person's "Will others call this?" answer is the last approved deploy's or start's wake (`last`, from
    last_window: the ledger and plan.json, which the approving process writes). A deploy whose gpubox.toml doesn't
    name `wake` carries it, so a deployment switched to traffic wake keeps it, and its alarm, on the next deploy, a
    `down` between them included. gpubox.toml's own `wake` decides otherwise; either is in the hashed plan the person
    approves."""
    from gpubox.config import WAKE_CHOICES

    if cfg.wake_set or not last or last.get("wake") not in WAKE_CHOICES:
        return {}
    return {"wake": last["wake"]}


def weights_source(cfg, user, *, region: str | None, profile: str | None, app_dir: Path | None):
    """gpubox.toml's `source` (ship.sources), or None for a Hub repo. A folder is relative to the app dir; an S3
    prefix is read as gpubox's operator role, which copies it at the apply (so a bucket it can't read stops here)."""
    from gpubox.ship.sources import source_of

    if not cfg.source:
        return None
    if not cfg.source.startswith("s3://"):
        from pathlib import Path

        from gpubox import state

        # the dir the plan reads, else init's (the index): a relative folder is relative to it
        return source_of(cfg.source, base=app_dir or Path((state.get_deployment(cfg.deployment) or {})["app_dir"]))
    from gpubox.targets.sagemaker import aws as sm_aws  # the operator role's read session, as a plan's

    aws = sm_aws.connect(user, region=region, deployment=cfg.deployment, write=True, profile=profile)
    return source_of(cfg.source, s3=aws.client("s3"), region=aws.region)


def make_plan(
    command: str,
    cfg,
    user,
    *,
    region: str | None,
    profile: str | None = None,
    context: str | None = None,
    namespace: str | None = None,
    app_dir: Path | None = None,
    accept_quality_risk: bool = False,
) -> dict:
    """The full plan document (with its request set) for one command. Read-only in AWS. Locally, a v 3 Ray app's plan
    writes gpubox.lock beside gpubox.toml and the deps artifact and uv's cache under ~/.gpubox (vendor.vendor), which
    the approval's re-render reuses (vendor.reuse, deps.cached) instead of resolving again. The CLI, the approval's re-render
    and the library tests all plan through here. `app_dir` is the directory being planned (where gpubox.toml was
    found): when it isn't the indexed one, the plan stops with `app-dir-moved` before the Hub read (and the target
    checks it again before it bundles app/); a deploy's or a train's is hashed (build_plan). `accept_quality_risk`:
    gpubox plan|deploy --accept-quality-risk, and the approval's re-render of a plan that took the risk (preflight
    R9)."""
    import dataclasses

    from gpubox import state
    from gpubox.config import TRAININGS
    from gpubox.detect import detect
    from gpubox.detect.hub import access_of
    from gpubox.plan import build_plan
    from gpubox.targets.base import PlanContext

    # the index's target is init's: a gpubox.toml edited to another one would mix two targets' resources in one
    # ledger, and down plans only the first one's
    if (
        command in {"deploy", "train"}
        and (made := (state.get_deployment(cfg.deployment) or {}).get("target", cfg.target)) != cfg.target
    ):
        raise GpuboxError(
            "preflight",
            "target-changed",
            f"{cfg.deployment} was made for {made}, but its gpubox.toml now says {cfg.target}",
            f"gpubox down -d {cfg.deployment}, then gpubox "
            f"{'train init' if cfg.target in TRAININGS else 'init --on ' + cfg.target} a new deployment",
        )
    if command == "deploy":
        cfg = dataclasses.replace(cfg, **deploy_choices(cfg, last_window(cfg.deployment)))
    if app_dir is not None:
        state.indexed_app_dir(cfg.deployment, app_dir)
    found, model_reads = None, ()
    # the Hub read is the right verb's only: deploy of a training run, or train of an endpoint, is the target's refusal.
    # A Bedrock ID is no Hub repo (B3): its plan checks the model live.
    if cfg.model and cfg.target != TargetName.BEDROCK and command == ("train" if cfg.target in TRAININGS else "deploy"):
        found = detect(
            cfg.model,
            cfg.revision,
            target=cfg.target,
            patterns=cfg.model_files,
            source=weights_source(cfg, user, region=region, profile=profile, app_dir=app_dir),
        )  # the task kind, the refusals and the reader's own access (M2b); no code
        sha = found.meta.sha
        # part D: one Hub read per [models] repo, each with the reader's own access checks
        model_reads = tuple(detect(m.model, m.revision, target=cfg.target, patterns=m.model_files) for m in cfg.models)
    else:
        sha = (state.last_plan(cfg.deployment) or {}).get("revision", "")
    extras = {}
    if command == "deploy":  # part C: each repo read, and its own access checked, as the model is
        for name, w in cfg.weights.items():
            extras[name] = detect(w.model, w.revision or "main", target=cfg.target, patterns=w.model_files)
            if not w.revision:
                raise GpuboxError(
                    "preflight",
                    "weights-unpinned",
                    f"[weights.{name}] names no revision, so a later push to {w.model} would change what deploys",
                    f'add revision = "{extras[name].meta.sha}" to [weights.{name}] in gpubox.toml (its main today)',
                )
    code = {}
    if command == "deploy" and cfg.trust_remote_code:  # E2: each repo auto_map names code in, read and pinned
        from gpubox import ids
        from gpubox.detect.hub import fetch
        from gpubox.escape import shown
        from gpubox.serve_runtime.remote_code import refs

        docs = [d for x in (found, *extras.values()) if x is not None for d in x.files.docs.values()]
        for repo in sorted({r.split("--", 1)[0] for d in docs for r in refs(d) if "--" in r}):
            if not ids.MODEL_ID_RE.match(repo):
                raise GpuboxError(
                    "preflight",
                    "remote-code-other-repo",
                    f"auto_map names code in {shown(repo)}, which isn't a Hugging Face repo ID",
                    "pick another revision of the model",
                )
            code[repo] = fetch(repo, cfg.code_repos.get(repo) or "main")  # the reader's own access, as any repo's
            if not cfg.code_repos.get(repo):
                raise GpuboxError(
                    "preflight",
                    "code-repo-unpinned",
                    f"auto_map names code in {shown(repo)}, which "
                    "[code_repos] doesn't pin, so a later push to it would change what runs",
                    f'add "{shown(repo)}" = "{code[repo].sha}" under [code_repos] in gpubox.toml (its main today)',
                )
    tp = get(cfg.target).plan(
        PlanContext(
            command=command,
            app=cfg,
            user=user,
            region=region,
            detection=found,
            profile=profile,
            context=context,
            namespace=namespace,
            app_dir=app_dir,
            accept_quality_risk=accept_quality_risk,
            extras=extras,
            model_reads=model_reads,
            code_repos=code,
        )
    )
    hashed_dir = app_dir if command in {"deploy", "train"} else None  # stop, start and down plan what is deployed
    return build_plan(
        command=command,
        app=cfg,
        revision_sha=sha,
        tp=tp,
        app_dir=hashed_dir,
        access=access_of(found.meta) if found else None,
    )


def rerender(rec: dict) -> dict:
    """A pending plan rendered again by the process that approves it (P6 salvage section 3), as gpubox plan renders
    it: the deployment's target's config_for, then make_plan. `rec` is a pending record (consent.PendingPlan.check_record passed)
    or anything shaped like one: its `deployment` and `command`, and its `plan`. From that plan it takes only the app
    dir, the region, the instance type, whether it took a quality risk (`quality_risk`, preflight R9: the render
    takes the same --accept-quality-risk the plan was made with), a down's --purge and a start's --hold; the card
    shows each one, and nothing else in it is read, since a process the agent controls wrote it. `gpubox approve` and
    gpubox ui show this render's card and compare its hash with the one the plan was filed under;
    aws.approve_operator renders the same way again before any write."""
    from pathlib import Path

    from gpubox.config import UserConfig

    dep, command, p = rec["deployment"], rec["command"], rec["plan"]
    cfg = config_for(command, dep)  # down, stop and start: what is deployed (spec 8.3); deploy: gpubox.toml
    if p.get("instance_type"):
        cfg.instance_type = p["instance_type"]  # consent covers exactly this type
    if command == "idle":  # the verb is the plan's: on or off (the only other thing read from a pending record's plan)
        if p.get("idle") not in {"on", "off"}:
            raise GpuboxError("preflight", "plan-changed", "the idle plan names neither on nor off", "plan again")
        cfg.idle = p["idle"]
    if command == "down":  # --purge is the plan's too (hashed, and its card lists the outputs' delete)
        cfg.purge = p.get("purge") is True
    if command == "start":  # --hold is the plan's too (hashed; the schema bounds it); never a bool's True
        hold = p.get("hold_s")
        cfg.hold_s = hold if isinstance(hold, int) and not isinstance(hold, bool) else None
    here = Path(p["app_dir"]) if p.get("app_dir") else None  # G9: the plan's own app dir (app-dir-moved otherwise)
    risk = bool(p.get("quality_risk"))  # the risks it names are hashed, and the fresh card shows them (consent)
    return make_plan(command, cfg, UserConfig.load(), region=p.get("region"), app_dir=here, accept_quality_risk=risk)
