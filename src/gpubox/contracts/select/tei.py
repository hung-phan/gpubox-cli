"""TEI's selection (TeiSelector): the model types, heads, tokenizer and weights TEI 1.9.4 loads, the accelerator by
goal and size, and the cheaper TEI-on-CPU note for an LLM embedder plan put on vLLM (I5)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gpubox import engines, instances
from gpubox.contracts import engine_args as knobs
from gpubox.contracts.select.pooling import _default_prompt, _modules, _pooling, _prompts, _shown_prompts
from gpubox.contracts.select.request import (
    CLASSIFIER_SUFFIXES,
    CUSTOM_FIX,
    GPU_GOALS,
    NOT_HERE,
    POOLING_TASKS,
    SEQ_HEAD,
    Selection,
    Sizes,
    _gpu_has,
    _names,
    _staged,
    is_llm,
    remote_code_fix,
)
from gpubox.contracts.sizing import (
    checkpoint_dtype,
)
from gpubox.detect import rules
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.targets.sagemaker import engine_env

if TYPE_CHECKING:
    from gpubox.contracts.select.request import SelectionRequest
    from gpubox.detect.configs import RepoFiles

CLASSIFIER_TASKS = frozenset({"text-classification", "text-ranking"})  # TEI's classifier head (/predict, /rerank)
TEI_PROBLEM_TYPES = ("", "single_label_classification")  # TEI's /predict softmaxes every multi-label head (infer.rs)
# The one dtype TEI runs its CUDA-only model types in: tei.json's GPU list minus its CPU list is the arms of TEI's
# lib.rs that refuse a CPU, each "only supported on Cuda devices in fp16 with flash attention" (preflight R57).
TEI_CUDA_ONLY_DTYPE = "float16"
# The one tokenizer TEI 1.9.4 loads: the fast tokenizer's file at the model root. Without it the router panics at start
# (router/src/lib.rs:150, "only supports fast tokenizers") and the copy restarts until its startup timeout (Task 13 T1).
TEI_TOKENIZER = "tokenizer.json"
# The weight layouts TEI 1.9.4's candle backend loads, at the model root (backends/candle/src/lib.rs:170-211): one
# safetensors file, one pickle, or a safetensors index with its shards. Any other layout staging keeps (sharded
# pickles, .pt, .pth, .ckpt, weights in a folder) exits with "Error: Could not create backend" (Task 13 review M8).
TEI_WEIGHTS = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")


def _tei_accelerator(
    goal: str, instance_type: str, model_type: str, sizes: Sizes, classifier: bool = False, *, slow_cpu: bool = False
) -> str:
    """The instance's accelerator when one is set; else a GPU for a GPU goal, else the CPU when TEI's CPU image runs
    the model type and the weights fit a CPU type (decision D1) as it holds them, in float32 (rules.cpu_fits), else the
    GPU. TEI CUDA serves on the L4 (spike V). A classifier head only the CPU loads runs on the CPU for a GPU
    goal too (re-review 2 M-c). `slow_cpu`: one maximum-length input outlasts TEI's queue on a CPU copy
    (engine_env.tei_input_s over QUEUE_S): a GPU unless the goal is cost, as ASR_GPU_BYTES does for speech (SEL-RR-1)."""
    if instance_type:
        return "gpu" if instances.load()[instance_type].has_gpu else "cpu"
    caps = engines.TeiCaps.load()
    gpu_ok = "gpu" in images.FAMILIES["tei"] and model_type in caps.model_types("gpu")
    cpu_ok = model_type in caps.model_types("cpu") and bool(rules.cpu_fits(sizes.staged, sizes.cpu))
    wants_gpu = goal in GPU_GOALS or (slow_cpu and goal != "cost")
    if wants_gpu and gpu_ok and not (classifier and caps.cpu_only_classifier(model_type) and cpu_ok):
        return "gpu"
    return "cpu" if cpu_ok or not gpu_ok else "gpu"


def _tei_tokens(files: RepoFiles, args: dict) -> int:
    """The length TEI runs (engine_env.tei_input_tokens), read before TEI's flags are checked: a max_batch_tokens that
    isn't a number counts as TEI's default here, and knobs.check refuses it once the model is TEI's."""
    try:
        return engine_env.tei_input_tokens(files.config, files.tei_encoder_config, args)
    except ValueError:
        return engine_env.tei_input_tokens(files.config, files.tei_encoder_config, {})


def _tei_classifier(files: RepoFiles, accel: str) -> None:
    """Re-review N1: TEI's classifier head (/predict, /rerank) loads only for the model types whose candle model has a
    Classifier arm that doesn't bail on this accelerator (tei.json classifier_types); otherwise TEI fails to start."""
    mt, caps = str(files.config.get("model_type", "")), engines.TeiCaps.load()
    if mt not in caps.classifiers(accel):
        cpu = ", ".join(instances.shortlist(instances.picks("cpu")))  # re-review 2 M-c: name the route that serves it
        route = f"set instance_type to a CPU type ({cpu}), or remove it: TEI on CPU loads it"
        fix = route if caps.cpu_only_classifier(mt) else ""
        raise GpuboxError(
            "preflight",
            NOT_HERE,
            f"TEI {caps.version} on {accel.upper()} doesn't load a classifier head for model type "
            f"{shown(mt) or 'unknown'} (its model refuses the classifier type)",
            fix,
        )


def _tei_head(task: str, files: RepoFiles, accel: str) -> None:
    """The head the task's TEI route needs: a refusal for the wrong one, or not-this-engine for a classifier TEI
    would score differently from the model (a 1-label head it serves as a reranker, a multi-label or regression head
    its softmax would get wrong) or can't load at all."""
    archs, labels = files.architectures, files.label_count
    seq = any(a.endswith(SEQ_HEAD) for a in archs)
    problem = str(files.config.get("problem_type") or "")
    if task == "text-classification":
        if not seq:
            raise GpuboxError(
                "preflight",
                "head-mismatch",
                "text-classification needs a *ForSequenceClassification head; without one a random head would answer",
                "pick the fine-tuned classifier of the model",
            )
        if labels == 1:
            raise GpuboxError("preflight", NOT_HERE, "TEI serves a 1-label classifier as a reranker", "")
        if problem not in TEI_PROBLEM_TYPES:  # multi-label or regression: softmax would make the scores wrong
            raise GpuboxError(
                "preflight", NOT_HERE, f"TEI's /predict applies softmax, and this classifier is {shown(problem)}", ""
            )
        _tei_classifier(files, accel)
    elif task == "text-ranking":
        if not seq or labels != 1 or files.is_regression:
            raise GpuboxError(
                "preflight",
                "head-mismatch",
                "a reranker needs a 1-label *ForSequenceClassification head that isn't a regression scorer",
                'set task = "text-classification" for a scorer',
            )
        _tei_classifier(files, accel)
    elif task == "sparse-embeddings":
        if not any(a.endswith("ForMaskedLM") for a in archs):
            raise GpuboxError(
                "preflight", "head-mismatch", "sparse embeddings need the *ForMaskedLM head", "pick the sparse encoder"
            )
    elif any(a.endswith(CLASSIFIER_SUFFIXES) for a in archs):
        raise GpuboxError(
            "preflight",
            "head-mismatch",
            "embeddings come from the base encoder, and this is a classifier",
            "pick the embedding model, or set task to the classifier's task",
        )


class TeiSelector:
    """TEI's selection, or a refusal. `req.d6`: decline an LLM-family model, which another of the task's engines
    serves by default (decision D6; select sets it off for a declared engine = "tei" and for goal cost's embedders and
    rerankers). `req.explicit`: gpubox.toml declares engine = "tei" (the only way a CUDA-only type's cast is taken)."""

    def check_args(self, req: SelectionRequest) -> None:
        knobs.check("tei", req.args, accept_quality_risk=req.accept_quality_risk)

    def select(self, req: SelectionRequest) -> Selection:
        task, files, args, goal = req.task, req.files, req.args, req.goal
        instance_type, sizes = req.instance_type, req.sizes
        accept, d6, explicit = req.accept_quality_risk, req.d6, req.explicit
        mt, caps = str(files.config.get("model_type", "")), engines.TeiCaps.load()
        if d6 and is_llm(files):
            where = "vLLM's pooling runner on a GPU" if task in POOLING_TASKS else "the task's other engine"
            cpu = caps.classifiers("cpu") if task == "text-ranking" else caps.model_types("cpu")  # a reranker: its head
            cheap = task in POOLING_TASKS and mt in cpu
            tail = (
                f'; TEI on CPU serves model type {shown(mt)}: set [scale] goal = "cost" in gpubox.toml' if cheap else ""
            )
            raise GpuboxError(
                "preflight",
                NOT_HERE,
                f"gpubox serves an LLM-family model's {task} on {where} by default, for the best "
                f"quality and speed (decision D6){tail}",
                "",
            )
        if files.config.get("auto_map") and mt not in caps.model_types("cpu") | caps.model_types("gpu"):
            # R54: TEI runs its own implementation of every model type it lists, whatever auto_map says
            raise GpuboxError(
                "preflight",
                "remote-code",
                f"the repo brings its own model code (auto_map) for model type {shown(mt) or 'unknown'}"
                f", which TEI {caps.version} doesn't implement",
                remote_code_fix(task),
            )
        classifier = task in CLASSIFIER_TASKS
        tokens = _tei_tokens(files, args)
        cpu_s = engine_env.tei_input_s(sizes.cpu, "cpu", tokens)
        slow = cpu_s > engine_env.QUEUE_S
        accel = _tei_accelerator(goal, instance_type, mt, sizes, classifier, slow_cpu=slow)
        notes: tuple[str, ...] = ()
        if classifier and goal in GPU_GOALS and accel == "cpu" and caps.cpu_only_classifier(mt):
            head = f"TEI {caps.version} loads model type {shown(mt)}'s classifier head only on CPU"
            notes = (f"{head}, so goal {goal} runs it on CPU",)
        elif slow and accel == "gpu" and _tei_accelerator(goal, instance_type, mt, sizes, classifier) == "cpu":
            fit = engine_env.tei_fit_tokens(sizes.cpu, "cpu")
            cap = engine_env.REPLY_CAP_S
            then = "then time out" if round(cpu_s) > cap else "then may time out"  # NEW-1, as tei_slow_warning decides
            why = (
                f"TEI on a GPU: one input of {tokens} tokens takes about {round(cpu_s)} s on a CPU copy by gpubox's "
                f"estimate, past the {engine_env.QUEUE_S} s TEI's queue holds inside the {cap} s reply cap; set [scale] "
                f'goal = "cost" to keep the CPU (inputs that long {then}), or [engine_args] max_batch_tokens = '
                f"{fit} to cut inputs there"
            )
            notes = (why,)
        if mt not in caps.model_types(accel):
            raise GpuboxError(
                "preflight",
                "architecture-unsupported",
                f"TEI {caps.version} on {accel.upper()} doesn't serve model type {shown(mt) or 'unknown'}",
                CUSTOM_FIX,
            )
        dtype = checkpoint_dtype(files.config)
        cast: tuple[str, ...] = ()
        if accel == "gpu" and mt not in caps.model_types("cpu") and dtype != TEI_CUDA_ONLY_DTYPE:
            if not (explicit and accept):  # Task 9's carry: the cast only where the human declared TEI and accepted it
                raise GpuboxError(
                    "preflight",
                    NOT_HERE,
                    f"TEI {caps.version} runs model type {shown(mt)} only on CUDA in fp16 with flash "
                    f"attention, and the checkpoint is {shown(dtype) or 'of unrecorded dtype'}: the cast would "
                    "change its outputs",
                    'with engine = "tei", plan and deploy with --accept-quality-risk to '
                    "take the cast unevaluated (consent shows it)",
                )
            cast = (f"dtype={TEI_CUDA_ONLY_DTYPE} (cast from {shown(dtype) or 'an unrecorded dtype'})",)
        # a CUDA-only model type runs only with flash attention, which engine_env.NO_FLASH turns off below FLASH_CC
        if (
            accel == "gpu"
            and mt not in caps.model_types("cpu")
            and (cc := instances.compute_capability(instance_type)) < engine_env.FLASH_CC
        ):
            raise GpuboxError(
                "preflight",
                "instance-not-allowed",
                f"TEI {caps.version} runs model type {shown(mt)} only with flash attention, "
                "which gpubox turns off below compute capability 8.0 (TEI's own default there), and "
                f"{_gpu_has(instance_type, cc)}",
                "set instance_type in gpubox.toml (or pass --instance-type) to "
                "a GPU type of compute capability 8.0 or more",
            )
        _tei_head(task, files, accel)
        staged = _staged(files)  # F1: what TEI's model dir will hold
        if TEI_TOKENIZER not in staged:  # Task 13 T1: TEI's router panics at start without it, so the task's next
            # engine serves such a repo, or plan refuses naming the file
            raise GpuboxError(
                "preflight",
                NOT_HERE,
                f"TEI {caps.version} loads only a fast tokenizer ({TEI_TOKENIZER} at the repo's root), "
                "and the repo has none",
                "",
            )
        if not any(w in staged for w in TEI_WEIGHTS):  # review M8: its backend exits at start on any other layout
            raise GpuboxError(
                "preflight",
                NOT_HERE,
                f"TEI {caps.version} loads weights only as {_names(TEI_WEIGHTS)} at the repo's root, "
                "and the staged files have none of them",
                "",
            )
        self.check_args(req)  # the model is TEI's: now its flags
        texts = _prompts(files)
        _default_prompt(args, texts)
        warnings: list[dict] = []
        pooling, risks = "", ()
        if task == "sparse-embeddings":
            warnings, pooling = _modules("sparse", files), "splade"
        elif task not in CLASSIFIER_TASKS:
            warnings = _modules("dense", files)
            pooling, risks = _pooling(files, args, accept)
        why = f"TEI {caps.version} on {accel.upper()}: an encoder (model type {shown(mt)}) for {task}; goal {goal}"
        names, more = _shown_prompts(texts)
        return Selection(
            task,
            "tei",
            accel,
            why,
            "",
            pooling=pooling,
            prompts=names,
            warnings=tuple(warnings),
            notes=(*notes, *more),
            accepted_risks=(*cast, *risks),
        )

    def cheaper(self, req: SelectionRequest) -> str:
        """I5: the recommendation when TEI on CPU also serves an LLM embedder or reranker plan put on vLLM (D6): the
        hourly prices from the allowlist data, and the setting that picks it."""
        try:
            tei = self.select(replace(req, goal="cost", instance_type="", explicit=False, d6=False))
        except GpuboxError:
            return ""
        sizes, region = req.sizes, req.region
        cpu = instances.picks("cpu")
        fits = [t for t in rules.cpu_fits(sizes.staged, sizes.cpu) if t in cpu]
        if tei.accelerator != "cpu" or not fits:
            return ""
        gpu = instances.picks("gpu")[0]
        if not all(instances.offered(t, instances.hint_region(region)) for t in (fits[0], gpu)):
            return ""  # a note that prices a type the region lacks is left out
        cpu_usd, gpu_usd = (instances.price(t, instances.hint_region(region))["usd"] for t in (fits[0], gpu))
        return (
            f"TEI on CPU serves this model at about ${cpu_usd}/h ({fits[0]}), against "
            f'${gpu_usd}/h for vLLM on {gpu}: set [scale] goal = "cost" in gpubox.toml for it'
        )
