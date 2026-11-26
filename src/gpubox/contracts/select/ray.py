"""Ray Serve's selection (RaySelector): the task's contract runtime or the user's own code, and when an embedder or a
reranker the engines refused goes to the Ray app (E1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import engines, instances
from gpubox.contracts import catalog, engine_args as knobs
from gpubox.detect import rules
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from gpubox.contracts.select.request import SelectionRequest
    from gpubox.detect.configs import RepoFiles
from gpubox.contracts.select.request import (
    CANT_RUN,
    CLASSIFIER_SUFFIXES,
    CONFIG_CLASS,
    INIT_CUSTOM,
    NOT_HERE,
    Selection,
    _names,
    _speech_gpu_why,
    is_decoder,
    remote_code_fix,
)

SPM_FILES = (".model", ".spm")
TEXT_TOKENIZERS = ("tokenizer.json", "vocab.txt", "vocab.json")
RAW_WEIGHTS = (".pth", ".pt", ".ckpt")
MEDIA_TASKS = frozenset(
    {
        "image-classification",
        "image-feature-extraction",
        "object-detection",
        "image-segmentation",
        "audio-classification",
        "custom",
        "oip-v2",
    }
)


class RaySelector:
    """Ray's selection: the task's contract runtime, or the user's own code for task custom."""

    def check_args(self, req: SelectionRequest) -> None:
        knobs.check("ray", req.args)  # a Ray app sets its own settings: any [engine_args] is refused

    def select(self, req: SelectionRequest) -> Selection:
        """Ray's selection. Speech that req.gpu_bound puts on a GPU runs on Ray CUDA when Ray takes it from vLLM (F2:
        vLLM doesn't transcribe the architecture), and so does a declared engine = "ray", with a note (final re-review
        SEL-RR-3: the goal and the bound hold for it too); instance_type picks either."""
        task, meta, files, goal, instance_type = req.task, req.meta, req.files, req.goal, req.instance_type
        sizes, explicit, trust = req.sizes, req.explicit, req.trust_remote_code
        self.check_args(req)
        spec = catalog.load().task(task)
        archs, heads = files.architectures, tuple((spec.ray if spec else {}).get("heads", ()))
        warnings: list[dict] = []
        if task == "custom":
            # not when the repo names its own config class: vLLM then refuses the model outright (no engine stages a
            # .py), so advising task = "chat" would send the reader into that refusal
            own_config = CONFIG_CLASS in (files.config.get("auto_map") or {})
            if not own_config and (is_decoder(files) or meta.pipeline_tag in rules.LLM_TASKS):
                warnings.append(
                    {
                        "code": "generic-app-on-gpu",
                        "message": "this looks like an LLM served by your own Ray "
                        'app: no continuous batching and no token streaming; set task = "chat" for vLLM',
                    }
                )
        else:
            if files.config.get("auto_map") and not trust:
                raise GpuboxError(
                    "preflight",
                    "remote-code",
                    "the model needs its own remote code, which the task's default code never runs",
                    remote_code_fix(task),
                )
            own = files.config.get("auto_map") if trust else None  # the repo's own head: its Auto class names it
            if (
                heads
                and not any(a.endswith(heads) for a in archs)
                and not (isinstance(own, dict) and any(str(k).endswith(heads) for k in own))
            ):
                raise GpuboxError(
                    "preflight",
                    "head-mismatch",
                    f"{task} loads a {' or '.join('*' + h for h in heads)} head and config.json "
                    f"has {_names(archs)}: a random head would answer",
                    "pick the model fine-tuned for the task, or set task to what it is",
                )
            if task == "text-ranking" and (files.label_count != 1 or files.is_regression):
                raise GpuboxError(
                    "preflight",
                    "head-mismatch",
                    "a reranker needs a 1-label *ForSequenceClassification head that isn't a regression scorer",
                    f'set task = "text-classification" for a scorer, or for a generative reranker run {INIT_CUSTOM}',
                )
            if task == "embeddings":
                warnings += _ray_embeddings(files)
            if (
                task not in MEDIA_TASKS
                and not any(files.has(f) for f in TEXT_TOKENIZERS)
                and any(p.endswith(SPM_FILES) for p in files.present)
            ):
                raise GpuboxError(
                    "preflight",
                    "tokenizer-needs-sentencepiece",
                    "the tokenizer is only a sentencepiece file, which the pinned Ray image can't read",
                    'set task = "custom" and list sentencepiece in '
                    "requirements.txt (gpubox vendors it), or pick a model with a tokenizer.json",
                )
            no_config = not files.config.get("model_type") and not files.config.get("architectures")
            raw_only = any(p.endswith(RAW_WEIGHTS) for p in files.present) and not any(
                p.endswith(".safetensors") for p in files.present
            )
            if no_config or raw_only:  # the Hub library can't load it: init writes load() and predict() for you to fill
                found = "no model_type in config.json" if no_config else "only raw checkpoint files"
                reason = f"the task's default code loads models with the Hub library, and this repo has {found}"
                # reason: its own field, for init's README and text (never parsed out of the message)
                warnings.append(
                    {
                        "code": "default-load-unfit",
                        "reason": reason,
                        "message": f"{reason}: write load() and "
                        f"predict() for {task} in app/deployment.py (plan refuses app-not-written until you "
                        "do)",
                    }
                )
        accel = rules.accelerator(meta.pipeline_tag or task, sizes.staged, sizes.cpu)  # a Ray CPU copy runs float32
        notes: tuple[str, ...] = ()
        if task == "automatic-speech-recognition" and req.gpu_bound(""):
            if explicit and accel == "cpu" and not instance_type:  # SEL-RR-3: the declared engine keeps the goal too
                notes = (
                    f"Ray on a GPU: {_speech_gpu_why(goal, sizes)} puts speech on a GPU (instance_type picks a CPU)",
                )
            accel = "gpu"
        if instance_type:
            accel = "gpu" if instances.load()[instance_type].has_gpu else "cpu"
        why = f"Ray Serve on {accel.upper()}: " + (
            "your own code" if task == "custom" else f"the {task} contract runtime"
        )
        return Selection(task, "ray", accel, why, "", warnings=tuple(warnings), notes=notes)


def _ray_embeddings(files: RepoFiles) -> list[dict]:
    """The Ray embeddings app's checks (stub_embed): a base encoder, modules it runs, one pooling mode it runs, and
    the warning for a repo whose pooling it guesses."""
    from gpubox.serve_runtime import stub_embed  # lazy: the runtime's modules load only for a Ray embedder

    if any(a.endswith(CLASSIFIER_SUFFIXES) for a in files.architectures):
        raise GpuboxError(
            "preflight",
            "head-mismatch",
            "embeddings come from the base encoder, and this is a classifier",
            "pick the embedding model, or set task to the classifier's task",
        )
    bad = stub_embed.unknown_modules(files.modules)
    if bad:
        raise GpuboxError(
            "preflight",
            "module-unsupported",
            f"modules.json has {_names(bad)}, which the Ray embeddings app doesn't run, "
            "so its vectors would differ from the model's",
            f"run {INIT_CUSTOM} and run the modules there",
        )
    cfg = files.module_config("Pooling")
    if not files.modules and not cfg:
        return [
            {
                "code": "embeddings-pooling-guessed",
                "message": "the repo has no modules.json or "
                f"{stub_embed.POOLING}, so the Ray app pools by {stub_embed.GUESSED} and normalizes (TEI's default): "
                "check the model card's pooling, or write your own app",
            }
        ]
    try:
        stub_embed.pooling_of(cfg)
    except ValueError as e:
        raise GpuboxError(
            "preflight",
            "pooling-unsupported",
            f"the Ray embeddings app can't pool as the repo says: {e}",
            f"run {INIT_CUSTOM} and pool there",
        ) from None
    return []


def _ray_takes(files: RepoFiles, errors: list[tuple[str, GpuboxError]], trust: bool = False) -> bool:
    """E1: whether an embedder or a reranker the other engines refused goes to the Ray app: one of them can't run the
    model at all (CANT_RUN; TEI only for a model type it implements on no accelerator), and the rest only declined.
    With trust_remote_code and the repo's own code (auto_map), any refusal: the human chose to run that code."""
    if trust and files.config.get("auto_map") and errors:
        return True
    tei = engines.TeiCaps.load()
    known = str(files.config.get("model_type", "")) in tei.model_types("cpu") | tei.model_types("gpu")
    cant = [x.code in CANT_RUN and not (e == "tei" and known) for e, x in errors]
    return any(cant) and all(c or x.code == NOT_HERE for c, (_, x) in zip(cant, errors, strict=True))
