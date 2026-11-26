"""Engine selection by task and goal, never by model (product-decisions, "Production grade everywhere"), and the plan
refusals of the task-endpoints study (2.2 "Checks before a contract is chosen", 6.3). The engine is the first of the
task's catalog engines that serves this model correctly; a model none serves correctly is refused with the reason and
the fix, before any AWS call. Every check reads generic metadata (the task, config.json's architectures, model type,
problem type, dtype and quantization, the embedding module files, the chat template, a diffusion repo's
model_index.json class and DiT config) and the pinned engines' capability data; a model ID is read only against the
pinned SGLang's own name tables, as SGLang reads it. vLLM's checks read config.json as vLLM loads it, after
[engine_args] hf_overrides. Strings from the repo reach a refusal or a warning only through shown()."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gpubox import instances
from gpubox.contracts import catalog
from gpubox.contracts.select.pooling import PROMPT_NAME_MAX, PROMPT_TEXT_SHOWN, PROMPTS_SHOWN
from gpubox.contracts.select.quant import VLLM_QUANT, quant_method, quant_scheme
from gpubox.contracts.select.ray import RaySelector, _ray_takes
from gpubox.contracts.select.request import (
    ASR_GPU_BYTES,
    CANT_RUN,
    CUSTOM_FIX,
    NOT_HERE,
    POOLING_TASKS,
    EngineSelector,
    Selection,
    SelectionRefused,
    SelectionRequest,
    Sizes,
    _as_loaded,
    _speech_gpu_why,
    is_decoder,
    is_llm,
)
from gpubox.contracts.select.sglang import SGLANG_QUANT_NAMES, SglangSelector, unstaged_components
from gpubox.contracts.select.tei import TEI_TOKENIZER, TEI_WEIGHTS, TeiSelector
from gpubox.contracts.select.vllm import CPU_LLM_MAX_BYTES, CPU_WARNING, GRAVITON_FIX, VllmSelector, cpu_llm_type
from gpubox.contracts.sizing import cpu_bytes
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.detect.configs import RepoFiles
    from gpubox.detect.hub import HubMeta
    from gpubox.detect.rules import TaskChoice

__all__ = [
    "ASR_GPU_BYTES",
    "CPU_LLM_MAX_BYTES",
    "CPU_WARNING",
    "GRAVITON_FIX",
    "PROMPTS_SHOWN",
    "PROMPT_NAME_MAX",
    "PROMPT_TEXT_SHOWN",
    "SELECTORS",
    "SGLANG_QUANT_NAMES",
    "TEI_TOKENIZER",
    "TEI_WEIGHTS",
    "VLLM_QUANT",
    "EngineSelector",
    "Selection",
    "SelectionRefused",
    "SelectionRequest",
    "Sizes",
    "cpu_llm_type",
    "is_decoder",
    "is_llm",
    "quant_method",
    "quant_scheme",
    "select",
    "unstaged_components",
]

TEI = TeiSelector()
SELECTORS: dict[str, EngineSelector] = {
    "ray": RaySelector(),
    "sglang": SglangSelector(),
    "tei": TEI,
    "vllm": VllmSelector(),
}
REPLACED = frozenset({"pooling-unsupported", "module-unsupported"})  # vLLM would pool another way: TEI may not


def _serves(try_one: Callable[[str, bool], Selection], e: str, explicit: bool) -> bool:
    try:
        try_one(e, explicit)
    except GpuboxError:
        return False
    return True


def select(
    meta: HubMeta,
    files: RepoFiles,
    *,
    choice: TaskChoice,
    engine: str = "",
    goal: str = "balanced",
    instance_type: str = "",
    engine_args: dict | None = None,
    weights_bytes: int = 0,
    accept_quality_risk: bool = False,
    region: str = instances.HINT_REGION,
    graviton: bool = True,
    trust_remote_code: bool = False,
) -> Selection:
    """The engine for `choice.task`, or a SelectionRefused naming the engine whose check refused. `weights_bytes`: the
    bytes plan stages (rules.staged_bytes). Every size check here is a CPU one (the speech bound, TEI's and Ray's CPU
    fit), so each reads them as the CPU copy runs them, in float32 (sizing.cpu_bytes: Task 16 review I1). `graviton`
    False: goal cost keeps vLLM on the GPU (plan's, on a stack that allows no Graviton type that holds it)."""
    cat, task = catalog.load(), choice.task
    sizes = Sizes(weights_bytes, cpu_bytes(dict(meta.dtypes), files.config, weights_bytes))
    if task in cat.refused:
        raise SelectionRefused(
            GpuboxError(
                "preflight", "task-refused", f"task {task}: {cat.refused[task]}", 'set task = "custom" in gpubox.toml'
            ),
            "",
        )
    spec = cat.task(task)
    if spec is None:
        raise ValueError(f"choose_task gave {task}, which isn't in the catalog")
    args = dict(engine_args or {})
    first = next(iter(spec.engines))
    if engine and engine not in spec.engines:
        raise SelectionRefused(
            GpuboxError(
                "preflight",
                "engine-not-for-task",
                f"engine {shown(engine)} doesn't serve {task}; {', '.join(spec.engines)} does",
                f'remove engine from gpubox.toml, or set engine = "{first}"',
            ),
            first,
        )
    if instance_type and instance_type not in instances.load():  # M8
        raise SelectionRefused(
            GpuboxError(
                "preflight",
                "instance-not-allowed",
                f"instance_type {shown(instance_type)} isn't on gpubox's allowlist of SageMaker instance types",
                "set instance_type to one "
                f"of: {', '.join(instances.shortlist(instances.picks()))}"
                f"{instances.did_you_mean(instance_type, instances.load())}, or remove it",
            ),
            engine or first,
        )
    # "image" (your own container, --image) is never picked: only an engine with a selector is
    candidates = [engine] if engine else [e for e in spec.engines if e in SELECTORS]
    quant = quant_method(_as_loaded(files, args))  # hf_overrides may set it: vLLM loads what they say
    if quant and "sglang" not in candidates:  # SGLang's own check names its rule (SglangSelector)
        if "vllm" not in candidates:
            fix = (
                "remove engine from gpubox.toml: vLLM serves quantized checkpoints"
                if "vllm" in spec.engines
                else "use the model's unquantized variant"
            )
            raise SelectionRefused(
                GpuboxError(
                    "preflight",
                    "quantized-needs-vllm",
                    f"the checkpoint is quantized ({shown(quant)}); only "
                    f"vLLM on a GPU serves quantized checkpoints, and {task} would run on "
                    f"{' or '.join(candidates)}",
                    fix,
                ),
                candidates[0],
            )
        if quant not in VLLM_QUANT:
            raise SelectionRefused(
                GpuboxError(
                    "preflight",
                    "quantization-unsupported",
                    f"gpubox hasn't checked that vLLM on the allowlisted GPU runs {shown(quant)} checkpoints",
                    f"pick a variant quantized with one of: {', '.join(sorted(VLLM_QUANT))}",
                ),
                "vllm",
            )
        candidates = ["vllm"]
    # D6 (I5): with another engine to pick, TEI declines an LLM-family model, except under goal cost for an embedder or
    # a reranker; for such a model TEI's own refusals only move plan to the next engine.
    multi, llm = len(spec.engines) > 1, is_llm(files, images.vllm_key(instance_type))
    cost_pooling = goal == "cost" and task in POOLING_TASKS

    req = SelectionRequest(
        task,
        meta,
        files,
        args,
        goal,
        instance_type,
        sizes,
        accept_quality_risk=accept_quality_risk,
        region=region,
        graviton=graviton,
        trust_remote_code=trust_remote_code,
    )

    def try_one(e: str, explicit: bool, d6: bool | None = None) -> Selection:
        """One engine: first whether the model is its own (else not-this-engine), then its [engine_args], so the
        flags written for one engine never refuse a model that is another's."""
        if e != "tei":
            return SELECTORS[e].select(replace(req, explicit=explicit))
        declined = (not explicit and multi and not cost_pooling) if d6 is None else d6
        try:
            return TEI.select(replace(req, explicit=explicit, d6=declined))
        except GpuboxError as err:
            if explicit or not multi or not llm or err.code == NOT_HERE:
                raise
            raise GpuboxError("preflight", NOT_HERE, err.cause, "") from err

    def chosen(sel: Selection, *extra: str) -> Selection:
        return replace(sel, task_reason=choice.reason, notes=(*choice.notes, *sel.notes, *extra))

    errors: list[tuple[str, GpuboxError]] = []
    for e in candidates:
        if e == "ray" and not engine and task in POOLING_TASKS and not _ray_takes(files, errors, trust_remote_code):
            continue  # E1: Ray only for a model TEI and vLLM can't run
        try:
            sel = try_one(e, bool(engine))
        except GpuboxError as err:
            errors.append((e, err))
            continue
        notes: list[str] = []
        refused = [(x, why) for x, why in errors if why.code != NOT_HERE]
        asr_gpu = sel.engine == "ray" and sel.accelerator == "gpu" and task == "automatic-speech-recognition"
        if asr_gpu and refused and not instance_type and not engine:
            # F2: speech the bound or the goal puts on a GPU, that vLLM doesn't transcribe
            causes = "; ".join(why.cause for _, why in refused)
            notes.append(
                f"Ray on a GPU: vLLM doesn't serve it ({causes}), and {_speech_gpu_why(goal, sizes)} puts "
                "speech on a GPU"
            )
        elif goal == "cost" and sel.accelerator == "gpu":  # say why the goal's CPU didn't serve it
            notes += [f"goal cost, yet a GPU: {x} doesn't serve it ({why.cause})" for x, why in errors]
        recommend = not engine and goal == "balanced" and not instance_type and "tei" in candidates
        if sel.engine == "vllm" and task in POOLING_TASKS and recommend:  # D6's pick, and a cheaper one (I5)
            notes.append(TEI.cheaper(req))
        return chosen(sel, *(n for n in notes if n))
    real = next(((e, err) for e, err in errors if err.code != NOT_HERE), None)
    if real is not None:
        # I4: vLLM would pool an LLM embedder another way than its files say, and TEI declined it only by D6: TEI
        # serves it where tei.json lists its model type, as the files say.
        by_d6 = not engine and multi and llm and not cost_pooling and "tei" in candidates
        if by_d6 and real[0] == "vllm" and real[1].code in REPLACED:
            try:
                return chosen(try_one("tei", False, d6=False), f"TEI, not vLLM, serves it: {real[1].cause}")
            except GpuboxError:
                pass
        if task == "sentence-similarity" and not engine and real[1].code in CANT_RUN:
            # E1: the task's only engine can't run it; the embeddings Ray app can (a similarity is two vectors' cosine)
            try:
                return select(
                    meta,
                    files,
                    choice=replace(choice, task="embeddings"),
                    goal=goal,
                    instance_type=instance_type,
                    engine_args=engine_args,
                    weights_bytes=weights_bytes,
                    accept_quality_risk=accept_quality_risk,
                    region=region,
                    graviton=graviton,
                    trust_remote_code=trust_remote_code,
                )
            except SelectionRefused:
                pass
        raise SelectionRefused(real[1], real[0])
    # Every candidate said "not this engine". Never surface the internal code: name an engine that does serve it,
    # plan's own pick when the engine was declared, else one the user can declare.
    e, err = errors[0]
    pool = ["vllm"] if quant else list(spec.engines)  # a quantized checkpoint runs on vLLM only
    if task in POOLING_TASKS:  # E1: never the Ray app in place of an engine's fix (_ray_takes)
        pool = [x for x in pool if x != "ray"]
    if engine:
        others = [x for x in pool if x != e and _serves(try_one, x, False)]
        fix = f"remove engine from gpubox.toml (plan then picks {others[0]})" if others else (err.fix or CUSTOM_FIX)
    else:  # an engine that serves it when declared (vLLM's /v1/embeddings for an encoder, decision D1)
        others = [x for x in pool if _serves(try_one, x, True)]
        fix = f'set engine = "{others[0]}" in gpubox.toml to serve it there' if others else (err.fix or CUSTOM_FIX)
    raise SelectionRefused(
        GpuboxError(
            "preflight", "engine-not-for-model", f"engine {e} doesn't serve this model for {task}: {err.cause}", fix
        ),
        e,
    )
