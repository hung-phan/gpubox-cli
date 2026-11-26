"""The task and engine init chooses for a model, as plan would (no AWS call), and --add-model's [models] tables."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from gpubox import ids, instances
from gpubox.config import ModelSpec, TargetName
from gpubox.detect.rules import is_one_label_scorer
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import shown

ENGINE_PRESETS = ("tei", "vllm", "sglang")  # init writes no app/ for these: the engine serves the model


@dataclass(frozen=True)
class InitChoice:
    """What init writes for a model: the task (a catalog task, or custom), the engine whose contract and example it
    writes ("" for a task gpubox refuses), the accelerator its hint names, [engine_args] proposed from vendored data,
    and the warnings and notes init prints."""

    task: str
    engine: str
    accelerator: str
    proposed: dict
    warnings: list[dict]


def _refusal(e: GpuboxError) -> dict:
    return {"code": e.code, "message": f"{e.cause}; {e.fix}" if e.fix else e.cause, "refused": True}


def init_choice(
    meta,
    files,
    target: str,
    accelerator: str,
    *,
    instance_type: str = "",
    region: str = instances.HINT_REGION,
    custom: bool = False,
    trust: bool = False,
    task: str = "",
) -> InitChoice:
    """The task and engine plan would choose, from the Hub files alone (no AWS call): SageMaker's selection
    (contracts/select/). A refused selection keeps the engine whose check refused, so init writes the contract and
    example a later fix (such as [engine_args] hf_overrides) keeps; plan refuses it too until then. A task gpubox
    refuses gets no engine. Bedrock gets no selection, and EKS keeps the Ray app but for a text chat or completion
    LLM (vLLM on Ray Serve LLM, M4b ruling 35) and video or image generation (SGLang, EKS step 1); a task with no Ray app is engine-not-on-eks here, as plan's. `accelerator`
    is detection's hint, or the named type's; `instance_type` (--instance-type) runs the selection for that type, as
    plan's does (select_engine), so a selection the type can't serve is a warning here, never a silent mismatch.
    `custom` (--custom): task custom on Ray for any model, as a gpubox.toml that sets it. `trust`
    (--trust-remote-code, the human's opt-in): the selection gpubox.toml's trust_remote_code = true gets. `task`: a
    declared task, as gpubox.toml's task = reads (choose_task)."""
    from gpubox.contracts import catalog
    from gpubox.contracts.select import SelectionRefused, select
    from gpubox.detect.rules import choose_task, staged_bytes

    choice = choose_task(meta, files, "custom" if custom else task)
    spec = catalog.load().task(choice.task)
    first = next(iter(spec.engines)) if spec else ""
    notes = [{"code": "task-note", "message": n} for n in choice.notes]
    skeleton = InitChoice(choice.task, "ray", accelerator, {}, notes)
    # EKS runs no TEI: a sentence-similarity model is served by the embeddings Ray app (the cosine of two vectors)
    on_eks = dataclasses.replace(skeleton, task="embeddings") if choice.task == "sentence-similarity" else skeleton
    if target not in {TargetName.SAGEMAKER, TargetName.EKS}:
        return skeleton
    from gpubox.targets.eks.preflight import EKS_LLM_TASKS, EKS_SGLANG_TASKS, on_eks as served_on_eks

    engine_tasks = EKS_LLM_TASKS | EKS_SGLANG_TASKS  # the tasks EKS serves on an engine, not a Ray app

    eks_spec = catalog.load().task(on_eks.task)
    # plan would refuse engine-not-on-eks: say so before init writes anything
    if target == TargetName.EKS and eks_spec and "ray" not in eks_spec.engines and on_eks.task not in engine_tasks:
        raise GpuboxError(
            "preflight",
            "engine-not-on-eks",
            f"gpubox serves {on_eks.task} on {', '.join(eks_spec.engines)} only, and EKS serves Ray apps, text "
            "chat and completion LLMs, and video and image generation",
            f"deploy it to SageMaker (--on sagemaker), or init {meta.repo} --custom --on eks to serve it from your "
            "own Ray app",
        )
    try:
        sel = select(
            meta,
            files,
            choice=choice,
            instance_type=instance_type,
            weights_bytes=staged_bytes(meta),
            region=region,
            trust_remote_code=trust,
        )
    except SelectionRefused as e:  # plan refuses it too; init still writes the task's files so the user can fix it
        # an EKS LLM keeps vLLM's files, as SageMaker's
        if target == TargetName.EKS and on_eks.task not in engine_tasks:
            return on_eks
        engine = e.engine if spec and e.engine in spec.engines else first
        return InitChoice(choice.task, engine, accelerator, {}, [*notes, _refusal(e)])
    if target == TargetName.EKS and (sel.engine == "ray" or not served_on_eks(sel.engine, sel.task)):
        return on_eks
    own = [{"code": "engine-note", "message": n} for n in sel.notes if n not in choice.notes]
    warnings = [*notes, *(dict(w) for w in sel.warnings), *own]
    return InitChoice(sel.task, sel.engine, sel.accelerator, dict(sel.proposed_args), warnings)


def add_model_pairs(values) -> list[tuple[str, str]]:
    """--add-model's NAME=REPO values (pure): each name a [models.<name>] table name, each repo a Hub ID, each once,
    at most config.MODELS_MAX."""
    from gpubox.config import MODELS_MAX, TABLE_NAME

    if len(values) > MODELS_MAX:
        raise UsageError(f"--add-model takes at most {MODELS_MAX} models")
    out: list[tuple[str, str]] = []
    for v in values:
        name, sep, repo = v.partition("=")
        if not sep or not TABLE_NAME.fullmatch(name) or not ids.MODEL_ID_RE.match(repo):
            raise UsageError(
                f"--add-model {shown(v)}: write NAME=org/name, NAME lowercase letters, digits and -, 1 to 31 characters"
            )
        if any(name == n or repo == r for n, r in out):
            raise UsageError(f"--add-model {shown(v)}: each name and model once")
        out.append((name, repo))
    return out


def model_spec(name: str, repo: str, sha: str, chosen: InitChoice) -> ModelSpec:
    """One [models.<name>] table from init's choice for its repo (pure): its task and engine, pinned to `sha`, with
    the [engine_args] the selection proposes. Only an engine preset: a model that needs a Ray app goes in a pipeline
    app instead."""
    if chosen.engine not in ENGINE_PRESETS:
        raise UsageError(
            f"--add-model {name}={repo}: gpubox would serve it as a Ray app ({chosen.task or 'custom'}), "
            "and [models] takes engine models only (vllm, tei, sglang); serve it in a pipeline app "
            '([weights.<name>] with task = "custom") or deploy it on its own'
        )
    return ModelSpec(
        name=name, model=repo, revision=sha, task=chosen.task, engine=chosen.engine, engine_args=dict(chosen.proposed)
    )


def add_model_choice(meta, files, target: str, accelerator: str, **where) -> InitChoice:
    """init_choice for an --add-model repo: a 1-label classifier that would get a Ray app is read as text-ranking, the
    task note's own advice, since [models] takes engine models only."""
    picked = init_choice(meta, files, target, accelerator, **where)
    if picked.engine not in ENGINE_PRESETS and picked.task == "text-classification" and is_one_label_scorer(files):
        return init_choice(meta, files, target, accelerator, **where, task="text-ranking")
    return picked


def unfit_reason(warnings) -> str:
    """Why the task's default can't load the model: the default-load-unfit warning's reason (select's), or ""."""
    return next((str(w.get("reason", "")) for w in warnings if w["code"] == "default-load-unfit"), "")


def no_region_warning() -> dict:
    """What init says when it could record no AWS region (pure).

    `init` writes the region it resolves -- --region, `[aws] region`, AWS_REGION, AWS_DEFAULT_REGION, or the
    profile's -- and used to write nothing, silently, when none of them had one. The next command then refused
    `no-region`, which reads as a bug in that command rather than a gap left at init (cold-start trial, 2026-11-19:
    an agent following the skill verbatim died at `gpubox plan` and could not tell why). It names both ways out,
    and whose each is: the person's is durable, the agent's is one command.
    """
    return {
        "code": "no-region",
        "message": "no AWS region was set, so gpubox.toml records none and every command after this one refuses "
        "no-region: ask the person for a region and have them run `gpubox config set aws.region <region>` (it "
        "persists), or pass --region <region> to each command yourself",
    }


def blank_cpu_warning() -> dict:
    """What init says when an app with no model and no named instance type will be placed on a CPU (pure).

    A model's files say how much memory it needs, so plan sizes it; code with no model says nothing, and plan picks
    the cheapest type, which is a CPU one. Code that needs a GPU then gets none, with nothing said at init: the
    cold-start trial of 2026-11-19 asked for a GPU in the request and only found the CPU default by reading a
    reference page. `recommend` ranks CPU rows for the same reason, so it does not correct the impression either.
    """
    return {
        "code": "blank-cpu",
        "message": "this app has no model to size, so plan picks the cheapest type, which has no GPU: if the code "
        "needs one, init with --instance-type <a GPU type> (or set instance_type in gpubox.toml), and gpubox "
        "recommend --json ranks the types once a type class is set",
    }
