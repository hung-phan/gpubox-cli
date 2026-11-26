"""vLLM's selection (VllmSelector): the architectures and heads the pinned vLLM serves for a task, its Graviton CPU
image (decision C), and the chat and dtype warnings."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gpubox import engines, instances
from gpubox.contracts import engine_args as knobs
from gpubox.contracts.sizing import (
    AUTO,
    checkpoint_dtype,
    gpu_weights,
    stored_bytes,
    text_config,
    vllm_dtype,
)
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.contracts.select.request import SelectionRequest
    from gpubox.detect.configs import RepoFiles
    from gpubox.detect.hub import HubMeta
from gpubox.contracts.select.pooling import _prompt_text, _prompts, _shown_prompts, _vllm_pooling
from gpubox.contracts.select.quant import (
    SCHEME_MIN_CC,
    SCHEME_NAMES,
    W4A4,
    _bf16,
    _quant_dtype,
    quant_method,
    quant_scheme,
)
from gpubox.contracts.select.request import (
    CONFIG_CLASS,
    CUSTOM_FIX,
    NOT_HERE,
    POOLING_TASKS,
    SEQ_HEAD,
    Selection,
    _as_loaded,
    _staged,
    is_llm,
    remote_code_fix,
)

# An LLM reranker's head converted from its LM head (models/adapters.py SequenceClassificationConfig): the method and
# how many classifier tokens give the one score a reranker returns. With no method, vLLM converts two tokens only where
# the family's own config flag sets from_2_way_softmax; otherwise it refuses to start.
TWO_WAY = "from_2_way_softmax"
NO_POST = "no_post_processing"  # one score per token
ONE_SCORE = ((None, 2), (TWO_WAY, 2), (NO_POST, 1))
REASONING_MARKERS = ("enable_thinking", "<think>")
TOOL_MARKERS = ("tools", "tool_call")
# Decision C: vLLM's Graviton CPU image (vllm-cpu) serves text generation only, an unquantized checkpoint as it is in
# one of these dtypes (else [engine_args] dtype says which: an opt-in), and goal cost picks it for weights vLLM serves
# at most CPU_LLM_MAX_BYTES. An opinion: at sizing.CPU_DECODE_GBS (40 GB/s, an estimate), 4 GB of weights decode at
# about 10 tokens/s for one user, roughly the floor for chat; about 2B parameters at bfloat16.
CPU_LLM_TASKS = frozenset({"chat", "completion"})
CPU_LLM_DTYPES = ("bfloat16", "float32")  # Graviton 3 and later have bfloat16 (Graviton 2 is left out)
CPU_LLM_MAX_BYTES = 4_000_000_000
CPU_WARNING = "served on CPU: decode is much slower than on a GPU (estimate, not measured)"
GRAVITON_FIX = "or set instance_type to {} to serve on Graviton CPU (slower; not run by gpubox)"


def _rank_head(files: RepoFiles, loaded: RepoFiles, arch: str, caps: engines.VllmCaps) -> list[dict]:
    """M6: the head vLLM scores with gives one score per pair, as TEI's reranker check (_tei_head) asks. The
    checkpoint's own classifier is checked as config.json has it; a head converted from the LM head
    (models/adapters.py SequenceClassificationConfig, seq_cls_model_loader) needs classifier_from_token and a method
    vLLM has. Read from the config as vLLM loads it (hf_overrides applied), top level first, then text_config."""
    howto = (
        "set [engine_args] hf_overrides as vLLM's score-model docs give for this model family, and plan and "
        "deploy with --accept-quality-risk"
    )
    if not (arch in caps.score or arch.endswith(SEQ_HEAD)):
        raise GpuboxError(
            "preflight",
            "engine-args-required",
            "an LLM reranker needs [engine_args] hf_overrides that name its "
            "*ForSequenceClassification class, so vLLM scores with the right head; without them vLLM "
            "attaches none or a random one",
            howto,
        )
    config, tc = loaded.config, text_config(loaded.config)
    tokens = config.get("classifier_from_token", tc.get("classifier_from_token"))
    method = config.get("method", tc.get("method"))
    if tokens is None and method is None:
        if arch not in files.architectures:
            raise GpuboxError(
                "preflight",
                "engine-args-required",
                f"hf_overrides names {shown(arch)}, whose score weights the "
                "checkpoint doesn't have: vLLM builds the head from the LM head only with "
                "classifier_from_token and method",
                howto,
            )
        if arch.endswith(SEQ_HEAD) and (files.label_count != 1 or files.is_regression):
            raise GpuboxError(
                "preflight",
                "head-mismatch",
                "a reranker needs a 1-label *ForSequenceClassification head that isn't a regression scorer",
                'set task = "text-classification" for a classifier or a scorer',
            )
        return []
    listed = isinstance(tokens, list) and bool(tokens) and all(isinstance(t, str) for t in tokens)
    n = len(tokens) if isinstance(tokens, list) and listed else 0
    if method == NO_POST and n > 1:
        raise GpuboxError(
            "preflight",
            "head-mismatch",
            f"method {NO_POST} with {n} classifier tokens gives {n} scores per pair, and a reranker gives one",
            f'name one token, or set method = "{TWO_WAY}" with two',
        )
    if (method, n) not in ONE_SCORE:
        raise GpuboxError(
            "preflight",
            "engine-args-required",
            "an LLM reranker built from its LM head needs classifier_from_token "
            f"(the LM-head tokens) and method: {TWO_WAY} with two tokens, or {NO_POST} with one",
            howto,
        )
    if method is None:
        return [
            {
                "code": "reranker-method",
                "message": f"hf_overrides names two classifier tokens and no method: vLLM "
                f"{caps.version} converts them with {TWO_WAY} only where the family's own flag in its score-model docs "
                f'says so, and otherwise refuses to start; set method = "{TWO_WAY}" in hf_overrides to be sure',
            }
        ]
    return []


def cpu_llm_type(
    task: str,
    meta: HubMeta,
    files: RepoFiles,
    args: dict,
    staged: int,
    region: str,
    allowed: Callable[[str], bool] = lambda _t: True,
) -> str:
    """Decision C: the cheapest Graviton type `region` prices (instances.hint_region) whose vLLM copy holds the weights
    by instances.fit's CPU rule, as vLLM serves them (gpu_weights of one stored copy, as planners.engine_render sizes
    them) and as staged (instance_walk.check_fit's), for text generation whose served weights are at most CPU_LLM_MAX_BYTES;
    else "". Goal cost's pick and the type a GPU refusal's fix names: it reads no quota, so plan and approve agree.
    `allowed`: the types to pick among (plan's: the ones the stack's AllowedInstanceTypes keeps)."""
    if task not in CPU_LLM_TASKS:
        return ""
    loaded = _as_loaded(files, args)
    served = gpu_weights(
        loaded.config,
        stored_bytes(dict(meta.dtypes), staged),
        str(args.get("dtype") or ""),
        repo_config=files.config,
        quant=quant_method(loaded),
    )
    if served > CPU_LLM_MAX_BYTES:
        return ""
    rates = instances.rates(instances.hint_region(region))
    fits = [
        t
        for t in rates
        if images.vllm_key(t) != "vllm" and instances.fit(max(staged, served), t, family="vllm")["ok"] and allowed(t)
    ]
    return min(fits, key=lambda t: (rates[t], t), default="")


def _graviton_limits(task: str, loaded: RepoFiles, args: dict, caps: engines.VllmCaps, arch: str) -> None:
    """Decision C on vLLM's Graviton CPU image: text generation only (multimodal, pooling, scoring and transcription
    stay on the GPU), an unquantized checkpoint, served in one of CPU_LLM_DTYPES unless [engine_args] dtype names the
    change (an opt-in: product-decisions, quality-changing knobs)."""
    gpus = ", ".join(instances.shortlist(instances.picks("gpu")))
    if task not in CPU_LLM_TASKS or caps.resolve(arch, "generate") in caps.multimodal:
        what = f"{task} with a multimodal model" if task in CPU_LLM_TASKS else task
        raise GpuboxError(
            "preflight",
            "engine-needs-gpu",
            f"{what} runs on vLLM's GPU image: on its Graviton CPU image (vLLM "
            f"{caps.version}) gpubox serves text generation only",
            f"set instance_type to a GPU type: {gpus}",
        )
    quant = quant_method(loaded)
    if quant:
        raise GpuboxError(
            "preflight",
            "quantization-unsupported",
            f"the checkpoint is quantized ({shown(quant)}), and gpubox serves a quantized checkpoint on a GPU only",
            f"pick a GPU type: set instance_type to one of {gpus}",
        )
    dtype = str(args.get("dtype") or "")
    runs_in = vllm_dtype(loaded.config, dtype) or checkpoint_dtype(loaded.config)
    if dtype in {"", AUTO} and runs_in not in CPU_LLM_DTYPES:
        raise GpuboxError(
            "preflight",
            "engine-args-required",
            f"the checkpoint is {shown(runs_in) or 'of no recorded dtype'}: on "
            "Graviton CPU gpubox serves a bfloat16 or float32 checkpoint as it is, and another dtype only "
            "when [engine_args] names it",
            'set [engine_args] dtype = "bfloat16", or "float32" (twice the '
            "memory), and plan with --accept-quality-risk (either changes the outputs), or set instance_type "
            f"to a GPU type: {gpus}",
        )


class VllmSelector:
    """vLLM's selection, or a refusal: on the GPU, or on a Graviton type's CPU image (decision C)."""

    def check_args(self, req: SelectionRequest) -> None:
        knobs.check(
            "vllm", req.args, accept_quality_risk=req.accept_quality_risk, image=images.vllm_key(req.instance_type)
        )

    def select(self, req: SelectionRequest) -> Selection:
        task, files, args, goal, instance_type = req.task, req.files, req.args, req.goal, req.instance_type
        explicit, graviton = req.explicit, req.graviton
        key = images.vllm_key(instance_type)
        on_arm = key != "vllm"  # a Graviton type: vLLM's arm64 CPU image (decision C)
        caps = engines.VllmCaps.load(key)
        loaded = _as_loaded(files, args)
        own, archs = files.architectures, loaded.architectures
        arch = archs[0] if archs else ""
        llm = is_llm(files, key)
        # Never for a quantized checkpoint (re-review I-1): select gave it vLLM alone, the one engine gpubox gives it (Ray
        # refuses quantized-needs-vllm), so vLLM's own checks decide, never "Ray serves it"
        if (
            task == "automatic-speech-recognition"
            and not explicit
            and not quant_method(loaded)
            and not req.gpu_bound(instance_type)
        ):
            raise GpuboxError("preflight", NOT_HERE, "a small speech model on CPU: Ray serves it", "")
        if task == "embeddings" and not llm and not explicit:
            raise GpuboxError("preflight", NOT_HERE, "an encoder: TEI serves it", "")
        if task == "text-ranking" and not llm:
            raise GpuboxError(
                "preflight",
                NOT_HERE if not explicit else "engine-not-for-model",
                "an encoder cross-encoder: TEI serves it (vLLM's cross-encoder scoring isn't verified on SageMaker yet)",
                "remove engine from gpubox.toml: TEI serves it",
            )
        cost: tuple[str, ...] = ()
        # decision C: the cheapest Graviton type, a small chat model
        if not instance_type and goal == "cost" and graviton:
            t, on_cpu = self._graviton(req)
            if isinstance(on_cpu, Selection):
                return on_cpu
            if on_cpu is not None:
                cost = (f"goal cost, yet a GPU: vLLM's Graviton CPU image doesn't serve it on {t} ({on_cpu.cause})",)
        if instance_type and not instances.load()[instance_type].has_gpu and not on_arm:
            t, on_cpu = self._graviton(req)
            gpus = ", ".join(instances.shortlist(instances.picks("gpu")))
            cpu = f"; {GRAVITON_FIX.format(t)}" if isinstance(on_cpu, Selection) else ""
            raise GpuboxError(
                "preflight",
                "engine-needs-gpu",
                f"{task} runs on vLLM, which needs a GPU or a Graviton CPU; {instance_type} is an x86 CPU type",
                f"set instance_type to a GPU type: {gpus}{cpu}",
            )
        if on_arm:
            _graviton_limits(task, loaded, args, caps, arch)
        self.check_args(req)  # the model is vLLM's: now its flags
        _quant_dtype(quant_method(loaded), str(args.get("dtype") or ""), caps.version)
        if archs != own and not caps.same_family(own, arch, files.config):
            was = shown(own[0]) if own else f"model type {shown(str(files.config.get('model_type') or '')) or 'none'}"
            raise GpuboxError(
                "preflight",
                "architecture-unsupported",
                f"[engine_args] hf_overrides changes the architecture from "
                f"{was} to {shown(arch) or 'none'}, another model family than the checkpoint's: vLLM "
                "would load its weights into a different model",
                "override the head only, within the "
                "checkpoint's own family (vLLM's score-model docs), or remove hf_overrides architectures",
            )
        runner = "pooling" if task in POOLING_TASKS else ""
        served = caps.resolve(arch, runner or "generate")  # R56: a converted architecture is served as vLLM converts it
        # D2: before the head, auto_map
        if not served and caps.resolve(arch, runner or "generate", caps.library_backend):
            raise GpuboxError(
                "preflight",
                "architecture-unsupported",
                f"the pinned vLLM {caps.version} runs {shown(arch)} only on its "
                "Transformers backend, which gpubox doesn't count yet (decision D2)",
                CUSTOM_FIX,
            )
        warnings = _rank_head(files, loaded, arch, caps) if task == "text-ranking" else []
        if files.config.get("auto_map") and not served:  # before the support check: it says why
            raise GpuboxError(
                "preflight",
                "remote-code",
                "the model needs its own remote code, which gpubox never runs in vLLM",
                remote_code_fix(task),
            )
        # An architecture vLLM implements itself needs no model code from the repo (R54's rule, as TEI's) -- but the
        # config has to parse before any architecture is chosen, and `AutoConfig` in auto_map names a class that lives
        # in the repo's own .py. A vLLM or TEI deployment stages no .py (R53, ship.weights `code=False`), so that class
        # can never load: vLLM then loads for as long as its health check allows and the component fails with no
        # reason a person can act on. Measured 2026-11-22 on a vision-chat model whose architecture IS in vLLM's
        # table: 19 minutes of ml.p4d.24xlarge, then "The model did not pass the ping health check".
        if CONFIG_CLASS in (files.config.get("auto_map") or {}):
            raise GpuboxError(
                "preflight",
                "remote-code",
                f"the repo's config.json names its own config class ({CONFIG_CLASS} in auto_map), and a vLLM "
                f"deployment stages no .py file, so vLLM can't read config.json however well it serves "
                f"{shown(arch)}",
                remote_code_fix(task),
            )
        if served not in caps.architectures_for(task):
            raise GpuboxError(
                "preflight",
                "architecture-unsupported",
                f"the pinned vLLM {caps.version} doesn't serve {shown(arch) or 'this model'} for {task}",
                CUSTOM_FIX,
            )
        if task == "vision-chat" and not files.chat_template:
            raise GpuboxError(
                "preflight",
                "no-chat-template",
                "vision chat needs a chat template, and the repo has none",
                "pick the instruct variant of the model",
            )
        scheme = quant_scheme(loaded)
        if scheme and instances.compute_capability(instance_type) < SCHEME_MIN_CC[scheme]:
            need = ".".join(map(str, SCHEME_MIN_CC[scheme]))
            emulated = (
                (
                    "; on less, vLLM runs it with weight-only kernels, which isn't the model the checkpoint was made to be"
                )
                if scheme == W4A4
                else ""
            )
            raise GpuboxError(
                "preflight",
                "quantization-unsupported",
                f"the checkpoint is {SCHEME_NAMES[scheme]}, whose kernels in vLLM "
                f"{caps.version} need a GPU of compute capability {need} or more{emulated}",
                "pick the model's fp8, awq, gptq or weight-only FP4 variant",
            )
        if not on_arm:  # Graviton 3 and later have bfloat16
            _bf16(
                loaded,
                str(args.get("dtype") or ""),
                instances.compute_capability(instance_type),
                instance_type,
                caps.version,
            )
        if task == "embeddings":
            _vllm_pooling(files, args, caps.version)
        chat, proposed = _chat_warnings(task, files, args, caps)
        warnings += chat + _dtype_warnings(loaded, args, caps.version)
        texts = _prompts(files) if task == "embeddings" else ()
        names, more = _shown_prompts(texts)
        if any(t for n, t in texts if n in names):
            listed = "; ".join(f"{shown(n)}: {_prompt_text(t)}" for n, t in texts if t and n in names)
            warnings.append(
                {
                    "code": "embedding-prompts",
                    "message": "vLLM doesn't apply the model's prompts on "
                    f"/v1/embeddings: prepend the prompt to each input yourself ({listed})",
                }
            )
        if on_arm:
            warnings.append({"code": "served-on-cpu", "message": CPU_WARNING})
        where = "Graviton CPU" if on_arm else "GPU"
        why = f"vLLM {caps.version} on {where}: {task}" + (" (pooling runner)" if runner else "") + f"; goal {goal}"
        return Selection(
            task,
            "vllm",
            "cpu" if on_arm else "gpu",
            why,
            "",
            runner=runner,
            prompts=names,
            prompt_texts=texts,
            proposed_args=tuple(proposed),
            warnings=tuple(warnings),
            notes=(*cost, *more),
        )

    def _graviton(self, req: SelectionRequest) -> tuple[str, Selection | GpuboxError | None]:
        """cpu_llm_type's type, and vLLM's selection there or why its Graviton image refuses the model there; ("", None)
        when no type holds it under the cap."""
        t = cpu_llm_type(req.task, req.meta, req.files, req.args, req.sizes.staged, req.region)
        if not t:
            return "", None
        try:
            return t, self.select(replace(req, instance_type=t, graviton=True))
        except GpuboxError as e:
            return t, e


PICKLES = (".bin", ".pt", ".pth", ".ckpt")


def _dtype_warnings(loaded: RepoFiles, args: dict, version: str) -> list[dict]:
    """Final review F8: pickled weights only (no safetensors, so no Hub dtype count) and a config.json that names no
    dtype leave SM_VLLM_DTYPE unset (sizing.vllm_dtype), so vLLM's auto serves them at half precision, a float32
    checkpoint too: a quality change plan never makes in silence. Only the root's weights count (final re-review
    SEL-RR-4): a Dense folder's safetensors record nothing of a root pickle's dtype."""
    root = [n.lower() for n in _staged(loaded) if "/" not in n]
    pickled = any(n.endswith(PICKLES) for n in root)
    safetensors = any(n.endswith(".safetensors") for n in root)
    if not pickled or safetensors or checkpoint_dtype(loaded.config) or args.get("dtype") or quant_method(loaded):
        return []
    return [
        {
            "code": "dtype-unrecorded",
            "message": f"the weights are pickles and neither config.json nor the Hub "
            f"records their dtype: vLLM {version} serves them at half precision, which changes a float32 "
            "checkpoint's outputs; set [engine_args] dtype to the checkpoint's own (the model card says it; "
            "float32 needs --accept-quality-risk on plan and deploy)",
        }
    ]


def _chat_warnings(task: str, files: RepoFiles, args: dict, caps: engines.VllmCaps) -> tuple[list[dict], list]:
    warnings: list[dict] = []
    proposed: list[tuple[str, str]] = []
    if task not in {"chat", "vision-chat"}:
        return warnings, proposed
    template = files.chat_template
    if any(m in template for m in REASONING_MARKERS):
        off = (
            ' with "chat_template_kwargs": {"enable_thinking": false} in the request body (vLLM hands it to the '
            "chat template)"
            if "enable_thinking" in template
            else ""
        )
        warnings.append(
            {
                "code": "reasoning-max-len",
                "message": "the chat template has a thinking switch: answers "
                "may stop at max_model_len with finish_reason length; raise [engine_args] max_model_len, or "
                f"turn thinking off per request{off}",
            }
        )
        mt = str(files.config.get("model_type", "")).lower()
        parser = next(
            (p for p in sorted(caps.reasoning_parsers, key=len, reverse=True) if mt.startswith(p.lower())), ""
        )
        if parser and "reasoning_parser" not in args:
            proposed.append(("reasoning_parser", parser))  # data match: the model type and vLLM's parser names
        elif "reasoning_parser" not in args:
            warnings.append(
                {
                    "code": "reasoning-in-content",
                    "message": "no vLLM reasoning parser matches this model "
                    "type: the thinking text arrives in message.content; set [engine_args] reasoning_parser "
                    f"(one of {', '.join(sorted(caps.reasoning_parsers))})",
                }
            )
    if any(m in template for m in TOOL_MARKERS) and "tool_call_parser" not in args:
        warnings.append(
            {
                "code": "tools-off",
                "message": "the chat template takes tools, but no tool-call parser is set: "
                "requests with tools answer 400 until [engine_args] sets tool_call_parser (one of vLLM's: "
                "see the model card) and enable_auto_tool_choice = true",
            }
        )
    return warnings, proposed
