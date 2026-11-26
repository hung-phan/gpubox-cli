"""What select is asked and what it answers: the frozen SelectionRequest an engine's selector reads, the Selection or
SelectionRefused it gives, and the rules every engine shares (the task groups, the speech bound, the staged files)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from gpubox import engines, instances
from gpubox.contracts import catalog, engine_args as knobs
from gpubox.detect import rules
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from gpubox.detect.configs import RepoFiles
    from gpubox.detect.hub import HubMeta


GPU_GOALS = ("latency", "throughput")
DECODER_SUFFIXES = ("ForCausalLM", "LMHeadModel")
CLASSIFIER_SUFFIXES = ("ForSequenceClassification", "ForTokenClassification")
SEQ_HEAD = "ForSequenceClassification"
POOLING_TASKS = frozenset({"embeddings", "text-ranking"})  # vLLM's pooling runner; decision D6's tasks
NOT_HERE = "not-this-engine"  # an engine the model isn't for (an encoder on vLLM): the next engine is tried
# E1: an embedder or a reranker goes to the Ray app only when an engine can't run the model (CANT_RUN) and none
# refused it otherwise; one every engine only declined (not-this-engine) keeps its refusal, which names a fix
CANT_RUN = frozenset({"remote-code", "architecture-unsupported"})
CONFIG_CLASS = "AutoConfig"  # the auto_map entry that must load before any architecture is chosen
CUSTOM_FIX = 'set task = "custom" to serve it with your own code'
INIT_CUSTOM = "gpubox init <model> --custom --dir <new dir>, then load the model in app/deployment.py"


def remote_code_fix(task: str) -> str:
    """The remote-code refusals' fix: the task's Ray app with the human's opt-in where the catalog has one, else an
    own-code app init writes."""
    spec = catalog.load().task(task)
    if task != "custom" and spec is not None and "ray" in spec.engines:
        return (
            f"if the human agrees to run the repo's code, run gpubox init <model> --trust-remote-code --dir <new dir> "
            f"(it sets trust_remote_code = true, and the {task} Ray app runs the code); or run {INIT_CUSTOM}"
        )
    return f"run {INIT_CUSTOM} (add --trust-remote-code if the human agrees to run the repo's code)"


# Speech weights above this, in the float32 bytes a CPU copy runs (sizing.cpu_bytes), go to a GPU. From Task 16's T1
# measurement (docs/spikes/te/ray-cpu.json), 60 s of audio transcribed inside a 50 s target on 2 cores (5 s of headroom
# in the stubs' 55 s deadline); tests/unit/test_select_ray.py pins it to the slowest record (T1's `asr`, and the IC's
# `asr_ic` once Task 19 has measured it)
ASR_GPU_BYTES = 400_000_000


@dataclass(frozen=True)
class Selection:
    task: str
    engine: str  # ray | tei | vllm | sglang
    accelerator: str  # cpu | gpu
    reason: str  # why this engine, one line, for plan and consent
    task_reason: str  # TaskChoice.reason
    pooling: str = ""  # TEI POOLING: cls, mean, splade, last-token
    runner: str = ""  # vLLM: "" (generate) or "pooling"
    prompts: tuple[str, ...] = ()  # the embedding prompt names (RepoFiles.st_config "prompts")
    prompt_texts: tuple[tuple[str, str], ...] = ()  # (name, text) as the repo has them: vLLM doesn't apply them
    proposed_args: tuple[tuple[str, str], ...] = ()  # [engine_args] init writes (key, value): data matches only
    warnings: tuple[dict, ...] = ()
    notes: tuple[str, ...] = ()  # TaskChoice.notes, then select's: a cheaper engine, why not the goal's
    # Output changes select accepted under --accept-quality-risk that [engine_args] alone doesn't show (Task 10 review
    # I1: TEI's pooling against the repo's own): plan records them with engine_args.quality_risks in quality_risk
    accepted_risks: tuple[str, ...] = ()


class SelectionRefused(GpuboxError):  # noqa: N818  the interface's name (Task 10 catches it by it)
    """A refusal, with the engine whose check refused (init writes that engine's contract, so a later fix such as
    [engine_args] hf_overrides keeps the routes and the example it wrote). "" for a task no engine serves."""

    def __init__(self, err: GpuboxError, engine: str):
        super().__init__(err.cls, err.code, err.cause, err.fix)
        self.engine = engine


def _names(xs: list[str] | tuple[str, ...]) -> str:
    return ", ".join(shown(x) for x in xs) or "none"


def _as_loaded(files: RepoFiles, args: dict) -> RepoFiles:
    """The repo as vLLM loads it (I3): config.json after [engine_args] hf_overrides (engine_args.overridden)."""
    config = files.config
    loaded = knobs.overridden(config, args)
    return files if loaded is config else replace(files, docs={**files.docs, "config.json": loaded})


def is_decoder(files: RepoFiles) -> bool:
    return any(a.endswith(DECODER_SUFFIXES) for a in files.architectures) or files.config.get("is_decoder") is True


def is_llm(files: RepoFiles, key: str = "vllm") -> bool:
    """An LLM (decision D6: its embedders and rerankers run on vLLM's pooling runner): a decoder, or an architecture
    built on one of vLLM's text-generation architectures by vLLM's own suffix rule (an LLM's base model, its
    classifier head). Encoders have no causal LM in vLLM's registry. `key`: the vLLM image's lock key."""
    caps = engines.VllmCaps.load(key)
    return is_decoder(files) or any(caps.generative_base(a) for a in files.architectures)


def _gpu_has(instance_type: str, cc: tuple[int, ...]) -> str:
    """How a refusal names `cc` (instances.compute_capability's): the named type's GPU, or the best of the types plan may pick."""
    on = f"{instance_type}'s GPU has" if instance_type else "the GPU types plan may pick have at most"
    return f"{on} {'.'.join(map(str, cc))}"


@dataclass(frozen=True)
class Sizes:
    """The weights' sizes select's CPU-side checks read (Task 16 review I1): what plan stages (rules.staged_bytes) and
    the float32 bytes a CPU copy runs (sizing.cpu_bytes). The speech bound reads `cpu`; a CPU type's fit reads both
    (rules.cpu_fits: instances.run_bytes)."""

    staged: int
    cpu: int


def _staged(files: RepoFiles) -> frozenset[str]:
    """The repo's files as plan stages them for an engine (ship.weights.select with code=False, what vLLM and TEI read
    from their model dir): their weight checks read these, never the Hub listing alone, so a file staging leaves out
    never passes one (final review F1)."""
    from gpubox.ship import weights

    return frozenset(n for n, _ in weights.select([(p, 0) for p in files.present], code=False))


@dataclass(frozen=True)
class SelectionRequest:
    """What every engine's selector reads: the model, the task, [engine_args] (`args`), the goal and the sizes, and
    how select asks. `explicit`: gpubox.toml declares the engine. `d6`: TEI declines an LLM-family model (decision D6).
    `graviton` False: goal cost keeps vLLM on the GPU."""

    task: str
    meta: HubMeta
    files: RepoFiles
    args: dict
    goal: str
    instance_type: str
    sizes: Sizes
    explicit: bool = False
    accept_quality_risk: bool = False
    region: str = instances.HINT_REGION
    graviton: bool = True
    trust_remote_code: bool = False
    d6: bool = False

    def gpu_bound(self, instance_type: str) -> bool:
        """Whether speech (ASR, a task with a Ray CPU row too) goes to a GPU, vLLM's or Ray's: a GPU instance, a GPU
        goal, weights above ASR_GPU_BYTES as the CPU copy runs them (sizes.cpu: sizing.cpu_bytes, the unit the bound is
        measured in), or a model the size rule puts on a GPU. vLLM takes it when it transcribes the architecture; else
        Ray serves it on a GPU (final review F2). (engine = "vllm" in gpubox.toml skips this check.)"""
        if instance_type:
            return instances.load()[instance_type].has_gpu
        sizes = self.sizes
        over = sizes.cpu > ASR_GPU_BYTES
        return (
            self.goal in GPU_GOALS
            or over
            or rules.accelerator(self.meta.pipeline_tag or self.task, sizes.staged, sizes.cpu) == "gpu"
        )


class EngineSelector(Protocol):
    """One engine's selection: whether the model is the engine's (else a not-this-engine refusal), then its
    [engine_args] (check_args), so the flags written for one engine never refuse a model that is another's."""

    def check_args(self, req: SelectionRequest) -> None: ...

    def select(self, req: SelectionRequest) -> Selection: ...


def _speech_gpu_why(goal: str, sizes: Sizes) -> str:
    """What put speech on a GPU (SelectionRequest.gpu_bound with no instance type), for the note."""
    if goal in GPU_GOALS:
        return f"goal {goal}"
    if sizes.cpu > ASR_GPU_BYTES:
        return (
            f"the CPU speech bound ({sizes.cpu // 1_000_000} MB in float32, over {ASR_GPU_BYTES // 1_000_000} MB: "
            "too slow on a CPU copy)"
        )
    return "the size rule"
