"""Hub metadata to a generic task kind and a hardware hint, and the refusals that are real constraints.

No model and no model library gets code of its own (human, 2026-10-13: "gpubox should be generic enough and allow us
to deploy any model in production grade"). The task kind is the Hub's pipeline_tag, as Hugging Face Inference
Endpoints reads it. It is recorded and printed as a hint, and it sizes the hardware; it never selects model code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from gpubox import instances
from gpubox.contracts import catalog
from gpubox.contracts.sizing import cpu_bytes
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.detect.configs import RepoFiles
    from gpubox.detect.hub import HubMeta

# A library family names the task only when the Hub gives no pipeline_tag, and only where the family is the task.
ENCODER_LIBRARY = "sentence-transformers"  # an encoder family: its models embed text
LIBRARY_TASKS = {ENCODER_LIBRARY: "feature-extraction"}
# Hub tasks whose models usually need a GPU to serve at a usable speed. Plan's default hardware for them; a hint only:
# `instance_type` in gpubox.toml decides.
GPU_TASKS = frozenset(
    {
        "text-generation",
        "image-text-to-text",
        "audio-text-to-text",
        "video-text-to-text",
        "any-to-any",
        "text-to-image",
        "image-to-image",
        "unconditional-image-generation",
        "text-to-video",
        "image-to-video",
        "text-to-speech",
        "text-to-audio",
        "text-to-3d",
        "image-to-3d",
    }
)
# The GPU tasks a production server for which is an LLM engine (vLLM: continuous batching, token streaming). Until the
# engine lands (product-decisions, "Production grade everywhere"), plan warns that the generic app serves them.
LLM_TASKS = frozenset(
    {"text-generation", "image-text-to-text", "audio-text-to-text", "video-text-to-text", "any-to-any"}
)


def task_of(m: HubMeta) -> str | None:
    """The Hub's pipeline_tag; without one, the library family's task where the family decides it; else unknown."""
    if m.pipeline_tag:
        return m.pipeline_tag
    family = m.library_name or next((t for t in m.tags if t in LIBRARY_TASKS), None)
    return LIBRARY_TASKS.get(family or "")


# A model's configs and tokenizer (config.json, tokenizer.json, vocab.txt, merges.txt, spiece.model, a chat template):
# model_files replaces the whole selection, so a selection must keep each one the default selection stages
SUPPORT_SUFFIXES = (".json", ".txt", ".model", ".tiktoken", ".jinja")


def support_files(files, *, code: bool = True) -> list[str]:
    """The configs and tokenizer files gpubox's default selection stages (pure), never a file the image would run as
    code (a requirements.txt)."""
    from gpubox.ship.weights import is_code, select

    return [n for n, _ in select(files, code=code) if n.lower().endswith(SUPPORT_SUFFIXES) and not is_code(n)]


def model_files_example(support: Sequence[str], rest: Sequence[str]) -> str:
    """`model_files = [...]` with a glob for each suffix of `support` first (each matches a file), then `rest`."""
    globs = sorted({"*" + PurePosixPath(n).suffix for n in support})
    return "model_files = [" + ", ".join(f'"{shown(g)}"' for g in [*globs, *rest]) + "]"


# What vLLM and TEI load; the default selection already drops ONNX and GGUF for them
ENGINE_WEIGHTS = (".safetensors", ".bin")
ENGINE_ONLY = "vLLM and TEI load only .safetensors or .bin weights"


def dropped_fix(files, formats: Sequence[str]) -> str:
    """The fix for a repo of only dropped formats: an example that keeps the default's configs and tokenizer and
    names the repo's first file in its first dropped format (a glob of the format would stage every quant), for the
    deploys that can load it. The engine isn't chosen yet here, so the fix says what vLLM and TEI need too."""
    first = next((n for n, _ in files if formats and n.lower().endswith(formats[0])), "model.gguf")
    return (
        f"set model_files in gpubox.toml (like {model_files_example(support_files(files), [first])}) to choose "
        f"the files for a Ray app or your own image; {ENGINE_ONLY}: for them, pick a variant of the model that "
        "has them"
    )


def engine_weights_fix(files) -> str:
    """The fix for an engine deploy's model_files that stages no weights vLLM or TEI load (pure): back to the default
    selection when it has them, else another variant."""
    from gpubox.ship.weights import select

    if any(n.lower().endswith(ENGINE_WEIGHTS) for n, _ in select(files, code=False)):
        return "remove model_files: gpubox's default selection stages the model's .safetensors or .bin weights"
    return (
        f"{ENGINE_ONLY}: pick a variant of the model that has them, or serve this one from a Ray app or your own image"
    )


def dropped_files(files, formats: Sequence[str], limit: int = 5) -> str:
    """Up to `limit` of the repo's files in the dropped formats, escaped, for a cause."""
    names = [n for n, _ in files if n.lower().endswith(tuple(formats))]
    return ", ".join(shown(n) for n in names[:limit]) + (" ..." if len(names) > limit else "")


def staged_bytes(m: HubMeta, patterns: Sequence[str] = ()) -> int:
    """What plan would stage at this revision: the files ship.weights selects (configs, tokenizers, weights), or the
    model_files globs' (`patterns`)."""
    from gpubox.ship.weights import select

    return sum(size for _, size in select(m.files, patterns=patterns))


def check_model_files(repo: str, files, patterns: Sequence[str], *, code: bool = True, engine: bool = False) -> None:
    """Spec 2.3: each model_files glob matches a file at the pinned sha, or plan lists the repo's files; without
    globs, a repo whose only weights are formats the default selection drops is refused naming them. `engine` (a vLLM
    or TEI deploy): the globs must stage .safetensors or .bin weights, what those engines load."""
    from gpubox.ship.weights import ALWAYS_DROP, OTHER_WEIGHTS, WEIGHT_SUFFIXES, dropped_formats, select, unmatched

    if patterns:
        missing = unmatched(files, patterns)
        if missing:
            listing = ", ".join(shown(n) for n, _ in files[:20]) + (" ..." if len(files) > 20 else "")
            raise GpuboxError(
                "preflight",
                "model-files-unmatched",
                f"model_files {', '.join(shown(p) for p in missing)} match no file of {shown(repo)}; it has: {listing}",
                "fix the globs",
            )
        picked = select(files, code=code, patterns=patterns)
        if not any(n.lower().endswith(WEIGHT_SUFFIXES + OTHER_WEIGHTS + ALWAYS_DROP) for n, _ in picked):
            names = ", ".join(shown(n) for n, _ in picked[:10]) or "no file"
            raise GpuboxError(
                "preflight",
                "no-weights",
                f"model_files matched no weight file of {shown(repo)}; it matched: {names}",
                'add a glob for the weight files (like "*.safetensors")',
            )
        if engine and not any(n.lower().endswith(ENGINE_WEIGHTS) for n, _ in picked):
            formats = sorted(
                {
                    PurePosixPath(n).suffix.lower()
                    for n, _ in picked
                    if n.lower().endswith(WEIGHT_SUFFIXES + OTHER_WEIGHTS + ALWAYS_DROP)
                }
            )
            raise GpuboxError(
                "preflight",
                "weights-not-for-engine",
                f"model_files stages only {', '.join(formats)} weights of {shown(repo)}, which vLLM and TEI don't load",
                engine_weights_fix(files),
            )
        left = sorted(set(support_files(files, code=code)) - {n for n, _ in picked})
        if left:
            raise GpuboxError(
                "preflight",
                "model-files-left-out",
                f"model_files leaves out {shown(repo)}'s "
                f"{', '.join(shown(n) for n in left[:10])}{' ...' if len(left) > 10 else ''}: configs "
                "and tokenizer files gpubox's default selection stages, without which the model can't load",
                f"add them (like {model_files_example(left, patterns)})",
            )
        return
    dropped = dropped_formats(files)
    if dropped:
        raise GpuboxError(
            "preflight",
            "weights-format-dropped",
            f"{shown(repo)}'s weights are only "
            f"{', '.join(dropped)} ({dropped_files(files, dropped)}), which gpubox's default selection doesn't stage",
            dropped_fix(files, dropped),
        )


def accelerator(task: str | None, staged: int, cpu_size: int) -> str:
    """ "gpu" for a GPU task, or for weights that fit no allowlisted CPU type as a CPU copy holds them
    (instances.run_bytes: the float32 `cpu_size`, sizing.cpu_bytes, and at least the `staged` bytes); else "cpu"."""
    if task in GPU_TASKS:
        return "gpu"
    return "cpu" if cpu_fits(staged, cpu_size) else "gpu"


def cpu_fits(staged: int, cpu_size: int) -> list[str]:
    """The allowlisted CPU types that hold the weights as a CPU copy does (instances.run_bytes), cheapest first, and
    only while they fit instances.CPU_AUTO_BYTES (so a catalog with bigger CPU types never moves a model off the GPU)."""
    cpu = instances.of_accelerator("cpu")
    return [
        t
        for t in cpu
        if instances.fit(instances.run_bytes(t, staged, cpu_size), t)["ok"]
        and instances.run_bytes(t, staged, cpu_size) * instances.FIT_HEADROOM <= instances.CPU_AUTO_BYTES
    ]


def check(
    m: HubMeta, *, sized: bool = True, config: dict | None = None, patterns: Sequence[str] = (), init: bool = False
) -> None:
    """Refuse a model only for what no app code can fix: no weights gpubox can stage, or (`sized`, the SageMaker
    target) weights too large for every allowlisted instance type, each as a copy there holds them
    (instances.run_bytes: on a CPU type the float32 bytes, from the Hub's count or `config`'s dtype, and never less
    than the staged ones). Other targets have their own limits: Bedrock and the providers host models no ml.* type
    fits. A gated or private repo the reader's login can't read never gets here (hub.fetch, M2b). `patterns`
    (gpubox.toml model_files) replace the default selection in the gate and the size; `init` lets a repo of dropped
    formats through (init warns, plan refuses)."""
    from gpubox.ship.weights import dropped_formats, has_weights, select, weight_formats

    if patterns:
        check_model_files(m.repo, m.files, patterns)  # the globs choose the weights: each must match a file
    elif not has_weights(select(m.files)):
        if dropped_formats(m.files):
            if init:  # init writes the app and warns (scaffold ModelInit): gpubox.toml is where model_files goes
                return
            check_model_files(m.repo, m.files, ())  # weights-format-dropped, with the model_files fix
        found = ", ".join(weight_formats(m.files)) or "none"
        raise GpuboxError(
            "preflight",
            "no-weights",
            f"{m.repo} has no weights gpubox can stage (weight formats found: {found})",
            "gpubox stages safetensors or PyTorch (.bin, .pt, .pth, .ckpt) weights; pick a revision or a variant of "
            "the model that has them",
        )
    if not sized:
        return
    size = staged_bytes(m, patterns)  # the size check sizes the selection that will be staged
    cpu_size = cpu_bytes(dict(m.dtypes), config or {}, size)  # what a CPU type holds: float32 (review I1)
    # the most a copy there holds: every GPU of the type (vLLM's tensor parallel, instances.max_gpus); plan's own
    # check (instance_walk.check_fit) holds the engine it selects to its own share
    fits = {
        t: instances.fit(instances.run_bytes(t, size, cpu_size), t, gpus=instances.gpu_count(t))
        for t in instances.load()
    }
    if not any(f["ok"] for f in fits.values()):
        largest = max(fits, key=lambda t: fits[t]["have_gb"])
        f = fits[largest]
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"{m.repo} needs about {f['need_gb']} GB, more than any allowed instance type has (the largest, "
            f"{largest}, has {f['have_gb']} GB of {f['against']})",
            "pick a smaller or quantized variant of the model, or set model_files in gpubox.toml to stage only the files "
            "you need, its configs and tokenizer included",
        )


@dataclass(frozen=True)
class TaskChoice:
    task: str  # a catalog task, a refused task, or "custom"
    reason: str  # one line: why, naming the file or tag it came from
    notes: tuple[str, ...] = ()  # hints init and plan print


SPARSE_MODULE = ".sparse_encoder."  # modules.json types of a sparse encoder
SPARSE_TAG = "sparse-encoder"  # the Hub tag the same library puts on them
DERIVED_TAGS = ("base_model:finetune:", "base_model:adapter:", "base_model:merge:", "base_model:quantized:")
CUSTOM_NOTE = 'write load and predict in app/deployment.py; set task = "oip-v2" for tensor I/O'


def text_quant(config: dict) -> dict | None:
    """A multimodal config keeps its quantization under text_config."""
    tc = config.get("text_config")
    q = tc.get("quantization_config") if isinstance(tc, dict) else None
    return q if isinstance(q, dict) else None


def is_one_label_scorer(files: RepoFiles) -> bool:
    """A sequence classifier with one label that isn't a regression head: TEI serves it as a reranker."""
    return (
        any(a.endswith("ForSequenceClassification") for a in files.architectures)
        and files.label_count == 1
        and not files.is_regression
    )


def _sparse_signal(meta: HubMeta, files: RepoFiles) -> str:
    """Where a sparse encoder shows itself, as a reason names it; "" for none."""
    if any(SPARSE_MODULE in str(m.get("type", "")) for m in files.modules):
        return "modules.json: a sparse encoder"
    if files.st_config.get("model_type") == "SparseEncoder":
        return "the embedding config's model_type: a sparse encoder"
    return f"the Hub tag {SPARSE_TAG}" if SPARSE_TAG in meta.tags else ""


def is_sparse(meta: HubMeta, files: RepoFiles) -> bool:
    return bool(_sparse_signal(meta, files))


def _embeds(meta: HubMeta) -> str | None:
    """The library family (library_name, else a tag) when it is one whose models embed text, else None."""
    family = meta.library_name or next((t for t in meta.tags if t in LIBRARY_TASKS), None)
    return family if LIBRARY_TASKS.get(family or "") == "feature-extraction" else None


def _custom(reason: str) -> TaskChoice:
    return TaskChoice("custom", reason, (CUSTOM_NOTE,))


def _derived(meta: HubMeta) -> bool:
    """Whether the Hub says this model was made from another (its `base_model:<relation>:<repo>` tag): a fine-tune,
    adapter or merge, or a quantized copy, which nearly always copies a post-trained model. `conversational` proves
    nothing: the Hub puts it on any model with a chat template, base models included."""
    return any(t.startswith(DERIVED_TAGS) for t in meta.tags)


def _from_tag(tag: str, meta: HubMeta, files: RepoFiles, where: str) -> TaskChoice:
    """A Hub pipeline tag (from the Hub, or a gpubox.toml an older init wrote) to its catalog task, with the study's
    promotions: the chat template decides chat or completion and vision chat, an embedding library's
    sentence-similarity is embeddings, and cross-encoder metadata makes a text classifier a reranker."""
    cat, template = catalog.load(), bool(files.chat_template)
    if tag == "text-generation":
        return TaskChoice(
            "chat" if template else "completion",
            f"{where} text-generation, {'with' if template else 'without'} a chat template",
            ("chat template found: a base model with a template may answer poorly; read the model card",)
            if template and not _derived(meta)
            else (),
        )
    if tag == "image-text-to-text" or (tag == "image-to-text" and template):
        return TaskChoice("vision-chat", f"{where} {tag}" + (" with a chat template" if tag == "image-to-text" else ""))
    if tag == "feature-extraction":
        return TaskChoice("embeddings", f"{where} feature-extraction")
    if tag == "sentence-similarity":
        if _embeds(meta):
            return TaskChoice("embeddings", f"{where} sentence-similarity, from a library whose models embed text")
        return TaskChoice("sentence-similarity", f"{where} sentence-similarity")
    if tag == "text-classification":
        if files.is_cross_encoder:
            return TaskChoice("text-ranking", f"config.json: cross-encoder metadata; {where} text-classification")
        notes = (
            ('a 1-label classifier: set task = "text-ranking" in gpubox.toml if it is a cross-encoder',)
            if is_one_label_scorer(files)
            else ()
        )
        return TaskChoice("text-classification", f"{where} text-classification", notes)
    if tag in cat.tasks or tag in cat.refused:
        return TaskChoice(tag, f"{where} {tag}")
    owners = [name for name, spec in cat.tasks.items() if tag in spec.hub]
    if len(owners) == 1:  # another Hub name for a catalog task (text-to-audio is text-to-speech)
        return TaskChoice(owners[0], f"{where} {tag}, which the {owners[0]} contract serves")
    return _custom(f"{where} {tag}, which has no gpubox contract: your own code serves it")


def choose_task(meta: HubMeta, files: RepoFiles, declared: str = "", *, hint: bool = False) -> TaskChoice:
    """The study's detection order (2.2): gpubox.toml's task, a sparse encoder, the Hub tag with its promotions, the
    1-label rule and the library family without a tag, else custom. A declared value that isn't a catalog task, or a
    `hint` (an older init wrote the Hub's tag: gpubox.toml v 1, Task 7 M5) that is that tag, is read as the tag; a v 1
    catalog task other than the tag was set by hand, so it is a choice. A declared task the detection agrees with keeps
    the detection's reason and notes."""
    cat = catalog.load()
    # Task 10 review M12: a v 1 init wrote task_of(meta); a catalog task there that isn't it was set by hand
    by_hand = hint and declared in cat.tasks and declared != task_of(meta)
    if declared and (not hint or by_hand) and (declared in cat.tasks or declared in cat.refused):
        found = choose_task(meta, files)
        why = "gpubox.toml sets task (v 1, not the Hub's tag: your choice)" if by_hand else "gpubox.toml sets task"
        return found if found.task == declared else TaskChoice(declared, why)
    sparse = _sparse_signal(meta, files)
    if sparse:
        return TaskChoice("sparse-embeddings", sparse)
    if declared:
        return _from_tag(declared, meta, files, "gpubox.toml's task")
    if meta.pipeline_tag:
        return _from_tag(meta.pipeline_tag, meta, files, "the Hub tag")
    if is_one_label_scorer(files):
        return TaskChoice("text-ranking", "config.json: a 1-label sequence classifier and no Hub tag (TEI's rule)")
    family = _embeds(meta)
    if family:
        return TaskChoice("embeddings", f"library {family}, whose models embed text, and no Hub tag")
    return _custom("no Hub tag and no library that names a task: your own code serves it")
