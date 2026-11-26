"""What plan renders for an engine on an instance type: EngineRender, one planner per engine family (EnginePlanner
and the optional LayoutPlanner), and engine_render, the one dispatcher. vLLM's Layout of a copy over its GPUs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from gpubox import engines, instances
from gpubox.contracts import engine_args as knobs, select as selecting, sizing
from gpubox.contracts.diffusion_layout import sglang_layout
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.prepare import isolated_for
from gpubox.targets.sagemaker import engine_env, render
from gpubox.targets.sagemaker.instance_walk import check_fit, check_gpus, gpu_float32
from gpubox.targets.sagemaker.models import partition_too_small
from gpubox.templates.render import RAY_BATCH, task_batches

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.config import AppConfig
    from gpubox.detect.configs import RepoFiles


@dataclass(frozen=True)
class EngineRender:
    """What plan renders for the selected engine on the chosen instance (engine_render)."""

    engine: images.Engine
    args: dict[str, str]  # [engine_args] as engine_args.check gives them
    env: dict[str, str]  # the container env (engine_env); for Ray, plan's GPUBOX_BATCH over render._container's
    size: sizing.Sizing | None  # vLLM's sizing
    max_new_tokens: int | None  # vLLM's default output cap
    ic: dict | None  # render.Inputs.ic
    startup_s: int
    target: float
    isolated: bool
    input_tokens: int = 0  # TEI: the length it runs, which sizes its batch and queue (engine_env.tei_input_tokens)
    input_s: float = 0.0  # TEI: one input of that length's seconds on this copy (engine_env.tei_input_s: SEL-RR-1)
    fit_tokens: int = 0  # TEI: the longest input that runs inside QUEUE_S on this copy (engine_env.tei_fit_tokens)
    instance_gpus: int = 0  # the instance type's GPUs (the copy reserves ic's NumberOfAcceleratorDevicesRequired)
    layout: Layout | None = None  # vLLM on a GPU type: the copy's split (VllmPlanner.layout)
    sglang: sizing.SglangLayout | None = None  # SGLang: its replicas inside the one copy (sglang_layout)

    def reserved_gpus(self) -> tuple[int, int] | None:
        """(GPUs the copy reserves, GPUs the instance has), or None on a CPU type."""
        if not self.instance_gpus or not self.ic:
            return None
        return int(self.ic.get("NumberOfAcceleratorDevicesRequired", 0)), self.instance_gpus


@dataclass(frozen=True)
class Layout:
    """A vLLM copy's split of its instance (VllmPlanner.layout): k = the type's GPUs // `gpus` copies run on it."""

    gpus: int  # per copy: vLLM's tensor parallel size; expert parallel spans the same GPUs
    ep: bool
    fewest: int  # n_min: the fewest GPUs a copy that meets the filters takes (on PCIe: that fits)
    meets: bool  # the copy meets the goal's own KV target (False: plan warns, N7)
    per_gpu: float | None  # the pick's sequences a GPU at the longest length a layout keeps; None: KV unknown
    why: str  # the card's reason, one clause
    close: tuple[int, ...] = ()  # other GPUs-per-copy shown as "close" (from the evidence, or the copies end)
    full: int = 0  # unpinned: the fewest GPUs a copy keeps the longest context on (0: none, or the copy has it)


# The refusals that depend on the instance type (another type may fit); every other refusal holds on any type
FIT_CODES = frozenset(
    {
        "model-too-large",
        "kv-too-small",
        "gpus-dont-split",
        "expert-parallel-unusable",
        "too-many-gpus",
        "headroom-too-small",
    }
)


# The NVLink choice per (goal, MoE): the most GPUs a copy spans, as a multiple of the fewest it needs, and the spans
# shown as close; EP_FIRST: the goals where expert parallel measured faster than tensor parallel alone where both split
# the model. What tests/unit/test_layout.py's derive makes of the p4d benchmark (docs/spikes/te/vllm-layout.json),
# which its pin test holds them to: re-derive, never hand-tune.
LAYOUT_RULE: dict[tuple[str, bool], dict] = {
    ("balanced", False): {"span": 4, "close": (8,)},
    ("balanced", True): {"span": 2, "close": ()},
    ("latency", False): {"span": 8, "close": ()},
    ("latency", True): {"span": 1, "close": (2,)},
    ("throughput", False): {"span": 4, "close": (8,)},
    ("throughput", True): {"span": 1, "close": ()},
    ("cost", False): {"span": 4, "close": (8,)},
    ("cost", True): {"span": 2, "close": ()},
}
EP_FIRST: frozenset[str] = frozenset()
LAYOUT_MEASURED: str = "ml.p4d.24xlarge, 2026-10-23"
PCIE_WHY = "PCIe between GPUs: a copy splits only as far as the model needs, and copies fill the instance"
NVLINK_WHY = (
    "NVLink between GPUs: one copy over more GPUs stores the weights once, for more KV cache and less time per token "
    "(the default rule, not yet measured)"
)


def ep_unusable(why: str, experts: int | None) -> GpuboxError:
    """[engine_args] enable_expert_parallel = true where it can't run (`why`)."""
    divide = f", or set gpus to a size that divides its {experts} experts" if experts else ""
    return GpuboxError(
        "preflight",
        "expert-parallel-unusable",
        f"enable_expert_parallel = true, and {why}",
        f"remove enable_expert_parallel from [engine_args]{divide}",
    )


def _modes(experts: int | None, n: int, ep: bool | None) -> tuple[bool, ...]:
    """The expert-parallel settings tried at `n` GPUs: `ep` alone where [engine_args] sets it, else tensor parallel
    only and, for an MoE at 2 or more GPUs, expert parallel too."""
    if ep is not None:
        return (ep,)
    return (False, True) if experts and n >= 2 else (False,)


def _or(sizes: list[int]) -> str:
    """[2, 4, 8] as "2, 4 or 8"."""
    *head, tail = map(str, sizes)
    return f"{', '.join(head)} or {tail}" if head else tail


def ray_batches(sel: selecting.Selection, goal: str, gpu: bool) -> bool:
    """PS4: Serve's dynamic batching only for a task whose default batches (task_batches), on a GPU (unless the goal
    is latency) or with goal = "throughput"; one call at a time otherwise."""
    return task_batches(sel.task) and (goal == "throughput" or (gpu and goal != "latency"))


class EngineFamily(str, Enum):
    """The engines engine_render plans (Selection.engine); an own image renders through target.image_render."""

    RAY = "ray"
    VLLM = "vllm"
    TEI = "tei"
    SGLANG = "sglang"

    __str__ = str.__str__
    __format__ = str.__format__


@dataclass(frozen=True)
class RenderRequest:
    """engine_render's inputs: the selection on `instance`, with `engine` the image it renders for (see engine_render
    for each field)."""

    sel: selecting.Selection
    cfg: AppConfig
    files: RepoFiles
    instance: str
    engine: images.Engine
    weights_bytes: int
    accept_quality_risk: bool = False
    where: Path | None = None
    cpu_size: int | None = None
    params: dict[str, int] | None = None
    isolated: bool | None = None
    staged: Sequence[tuple[str, int]] = ()
    nodes: int = 1

    @cached_property
    def gpu(self) -> dict | None:
        """The instance type's GPU, or None on a CPU type."""
        return instances.load()[self.instance].gpu

    @property
    def accel(self) -> str:
        return "gpu" if self.gpu else "cpu"

    @property
    def part(self) -> str:
        """MIG: the named type's partition; other types size whole."""
        return self.cfg.partition if self.instance == self.cfg.instance_type else ""

    def refuse_partition(self) -> None:
        """Every engine's preamble: a partition serves vLLM or TEI, on one GPU."""
        cfg, part = self.cfg, self.part
        if part and self.sel.engine not in {"vllm", "tei"}:
            raise GpuboxError(
                "preflight",
                "partition-engine",
                f"a partition serves vllm or tei, and {cfg.model} selects {self.sel.engine}",
                'set engine = "vllm" or "tei", or remove `partition`',
            )
        if part and (cfg.gpus not in (None, 1) or cfg.engine_args.get("enable_expert_parallel") is True):  # noqa: PLR6201  gpus is an int or "all"
            raise GpuboxError(
                "preflight",
                "partition-tp",
                f"{cfg.model} asks for more than one GPU, and a {part} "
                "partition is a slice of one GPU: tensor and expert parallel don't run there",
                "remove `gpus` and enable_expert_parallel, or remove `partition`",
            )

    def checked_args(self) -> dict[str, str]:
        """[engine_args] as engine_args.check gives them (every engine but Ray)."""
        return knobs.check(
            self.sel.engine,
            dict(self.cfg.engine_args),
            accept_quality_risk=self.accept_quality_risk,
            image=self.engine.key,
        )

    def timeouts(self, vllm_target: int) -> tuple[int, float]:
        """(startup_s, the scaling target): render.ic_settings's, with the user's startup timeout (spec 2.2)."""
        startup, target = render.ic_settings(self.sel.engine, self.accel, vllm_target)
        return self.cfg.startup_timeout_s or startup, target

    def copy_ic(self, gpus: int, *, cpu_llm: bool = False) -> dict | None:
        """The GPUs this copy reserves, with CPU and memory in proportion (render.gpu_ic): one but for vLLM's TP; vLLM
        on a Graviton type half the vCPUs and memory (render.cpu_ic); a partition one GPU's share until the layout is
        known."""
        if self.part:
            return render.partition_ic(self.instance, self.part, instances.gpu_count(self.instance))
        return render.gpu_ic(self.instance, gpus) if self.gpu else render.cpu_ic(self.instance) if cpu_llm else None


class EnginePlanner(Protocol):
    """One engine family's render on an instance type, after engine_render's preamble."""

    def render(self, req: RenderRequest) -> EngineRender: ...


@runtime_checkable
class LayoutPlanner(Protocol):
    """A planner that lays a copy out over the type's GPUs (vLLM, SGLang): the walk records and ranks its layouts."""

    def layout_of(self, eng: EngineRender) -> Layout | sizing.SglangLayout | None: ...

    def prefers(self, layout: Layout | sizing.SglangLayout | None, goal: str) -> bool: ...


class RayPlanner:
    """The app's own code: no [engine_args] check; Serve's batching (ray_batches) and its env."""

    def render(self, req: RenderRequest) -> EngineRender:
        cfg, sel, instance, gpu = req.cfg, req.sel, req.instance, req.gpu
        startup, target = req.timeouts(0)
        batches = ray_batches(sel, cfg.goal, gpu is not None)
        if batches:  # perf study 2.4: a batch of RAY_BATCH fills a copy before the scaling target adds one
            target = float(RAY_BATCH)
        env = {"GPUBOX_BATCH": str(RAY_BATCH if batches else 1)}  # the app's @serve.batch size (render: inp.env)
        if cfg.trust_remote_code:  # the library writes the repo's modules here: /opt/ml/model is read-only
            env |= {"GPUBOX_TRUST_REMOTE_CODE": "1", "HF_MODULES_CACHE": "/tmp/gpubox-modules"}  # noqa: S108
        if cfg.rerank_template:
            env |= {"GPUBOX_RERANK_TEMPLATE": cfg.rerank_template}
        ic = (
            render.gpu_ic(instance, instances.max_gpus(instance, "ray", cfg.gpus)) if gpu else None
        )  # gpus: the app spreads the model
        return EngineRender(
            req.engine,
            {},
            env,
            None,
            None,
            ic,
            startup,
            target,
            isolated_for(sel, req.where or Path(), cfg) if req.isolated is None else req.isolated,
            instance_gpus=instances.gpu_count(instance),
        )


class SglangPlanner:
    """SGLang: sized from the staged files (sizing.diffusion_size), split by sglang_layout, in one copy that reserves
    every GPU (k = 1: a job's state lives in its copy)."""

    def render(self, req: RenderRequest) -> EngineRender:
        cfg, sel, instance = req.cfg, req.sel, req.instance
        args = req.checked_args()
        raw = dict(cfg.engine_args)
        count = instances.gpu_count(instance)
        streamed = engines.SglangCaps.load().layerwise_modes(cfg.model, str(raw.get("model_id") or ""))
        lay = sglang_layout(
            instance,
            sizing.diffusion_size(req.staged, req.files.dit_config),
            goal=cfg.goal,
            gpus=cfg.gpus,
            video=engine_env.SGLANG_OUTPUT[sel.task] == "video",
            raw_args=raw,
            layerwise=streamed,
        )
        env = engine_env.sglang_env(
            sel, lay, deployment=cfg.deployment, model=cfg.model, revision=cfg.revision, args=args
        )
        startup, target = render.ic_settings("sglang", "gpu", 0)  # the default target: k = 1, at most one copy (I3)
        return EngineRender(
            req.engine,
            args,
            env,
            None,
            None,
            render.gpu_ic(instance, count),
            cfg.startup_timeout_s or startup,
            target,
            True,
            instance_gpus=count,
            sglang=lay,
        )

    def layout_of(self, eng: EngineRender) -> sizing.SglangLayout | None:
        return eng.sglang

    def prefers(self, layout: Layout | sizing.SglangLayout | None, goal: str) -> bool:
        """Whether the walk ranks a type among the first (I3, N1): its layout holds the weights on the GPUs (offloading
        them is much slower). Goal cost and a type with no layout recorded: always."""
        return goal == "cost" or layout is None or not isinstance(layout, sizing.SglangLayout) or layout.fits


@dataclass(frozen=True)
class VllmPlanner:
    """vLLM, sized from config.json as it loads it ([engine_args] hf_overrides applied), on a GPU type split by
    `layout` under `rule` (LAYOUT_RULE: the NVLink spans per goal), or vllm-cpu on a Graviton type."""

    rule: Mapping[tuple[str, bool], dict] = field(default_factory=lambda: LAYOUT_RULE)

    def render(self, req: RenderRequest) -> EngineRender:
        cfg, sel, files, instance, gpu, part = req.cfg, req.sel, req.files, req.instance, req.gpu, req.part
        args = req.checked_args()
        raw = dict(cfg.engine_args)
        engine = req.engine
        cpu_llm = gpu is None  # vllm-cpu on a Graviton type (images.for_instance: none on x86)
        loaded = knobs.overridden(files.config, raw)
        quant = selecting.quant_method(replace(files, docs={**files.docs, "config.json": loaded}))
        user_dtype = str(raw.get("dtype") or "")
        stored = sizing.stored_bytes(req.params or {}, req.weights_bytes)
        kv = None
        ep = raw.get("enable_expert_parallel")
        if cpu_llm:  # the weights as vLLM serves them, then the KV cache in what the copy's half leaves (decision C)
            if ep is True:  # M14
                raise ep_unusable(f"{instance} is a CPU type: vllm-cpu has no GPUs to spread experts over", None)
            served = sizing.gpu_weights(loaded, stored, user_dtype, repo_config=files.config, quant=quant)
            check_fit(cfg.model, served, instance, cpu_size=served, family="vllm")
            kv = instances.cpu_kv_bytes(instance, served)

        def size_on(n: int) -> sizing.Sizing:
            return sizing.size_vllm(
                loaded,
                stored,
                (instances.partition_gb(part) if part else gpu["memory_gb"]) if gpu else 0,
                cap=knobs.length_cap(raw),
                dtype=user_dtype,
                tokenizer_config=files.tokenizer_config,
                encoder_config=files.encoder_config,
                pooling=sel.runner == "pooling",
                repo_config=files.config,
                quant=quant,
                kv_cache_dtype=str(raw.get("kv_cache_dtype") or ""),
                gpus=n,
                kv_bytes=kv,
                image=engine.key,
            )

        # one copy, as size_on sizes (multigpu-1)
        if req.nodes > 1:
            nodes = req.nodes
            count = instances.gpu_count(instance)
            if why := sizing.tp_skip_reason(loaded, count, ep=ep is True):
                raise GpuboxError(
                    "preflight",
                    "model-too-large",
                    f"the model needs more than one {instance} node, "
                    f"and tensor parallel over a node's {count} GPUs doesn't split it: {why}",
                    "pick a smaller or quantized variant of the model",
                )
            # shortcut: sized as tensor parallel over every node's GPUs, so a KV head past the node's GPUs is counted
            # copied more than vLLM's pipeline stages copy it (fewer tokens than fit), upgrade: size stages per node
            size = size_on(count * nodes)
            layout = Layout(
                count,
                ep is True,
                count,
                sizing.meets_kv(size, cfg.goal, count * nodes, size.max_model_len),
                None,
                f"pipeline parallel over {nodes} nodes, tensor parallel over each node's GPUs",
            )
        elif part:  # one partition, tensor parallel 1; --gpu-memory-utilization is of the partition's memory
            try:
                size = size_on(1)
            except GpuboxError as e:
                if e.code not in FIT_CODES:
                    raise
                raise partition_too_small(part, cfg.model, e.cause) from e
            layout = Layout(
                1, False, 1, sizing.meets_kv(size, cfg.goal, 1, size.max_model_len), None, f"one {part} partition"
            )
        else:
            layout, size = (
                (Layout(1, False, 1, True, None, ""), size_on(1))
                if cpu_llm
                else self.layout(instance, loaded, size_on, goal=cfg.goal, gpus=cfg.gpus, ep=ep)
            )
        gpus = layout.gpus
        calibration = sizing.decode_calibration(str((gpu or {}).get("model") or ""))
        bandwidth = gpu["bandwidth_gbs"] if gpu else sizing.CPU_DECODE_GBS
        if part:  # a partition has its memory units' share of the bandwidth
            u = instances.partition_units(instance, part)
            bandwidth = bandwidth * u[1] / u[3]
        max_new = (
            None
            if sel.runner
            else sizing.non_stream_tokens(size, bandwidth_gbs=bandwidth, gpus=gpus, calibration=calibration)
        )
        env = engine_env.vllm_env(
            sel,
            size,
            deployment=cfg.deployment,
            model=cfg.model,
            goal=cfg.goal,
            args=args,
            dtype=sizing.vllm_dtype(loaded, user_dtype, quant),
            max_new_tokens=max_new or 0,
            gpus=gpus,
            ep=layout.ep,
            image=engine.key,
            cpu=(render.cpu_ic(instance)["NumberOfCpuCoresRequired"], kv // 2**30) if kv else None,
        )
        startup, target = req.timeouts(sizing.target(size, gpus))
        return EngineRender(
            engine,
            args,
            env,
            size,
            max_new,
            req.copy_ic(gpus, cpu_llm=cpu_llm),
            startup,
            target,
            True,
            instance_gpus=instances.gpu_count(instance),
            layout=layout if gpu else None,
        )

    def layout_of(self, eng: EngineRender) -> Layout | None:
        return eng.layout

    def prefers(self, layout: Layout | sizing.SglangLayout | None, goal: str) -> bool:
        """Whether the walk ranks a type among the first (I3, N1): its layout holds the goal's KV target a GPU, and
        never less than balanced's (goal latency never walks to a slower GPU just because 2 sequences fit). Goal cost,
        a type with no layout recorded and a KV cache gpubox can't size: always."""
        return (
            goal == "cost"
            or not isinstance(layout, Layout)
            or layout.per_gpu is None
            or layout.per_gpu >= max(sizing.KV_SEQS[goal], sizing.KV_SEQS["balanced"])
        )

    @staticmethod
    def pin_refusal(config: dict, gpus: int, ep: bool | None, count: int) -> GpuboxError | None:
        """An int `gpus` pin's refusal, whatever the type (N6), or None: `expert-parallel-unusable` where
        enable_expert_parallel = true can't run over `gpus`, else `gpus-dont-split` when no setting `_modes` tries
        splits the model over them. The fix names the sizes from 1 to `count` (the most GPUs a type has)
        that split it."""
        experts = sizing.experts(config)
        if ep and (why := sizing.ep_skip_reason(config, gpus)):
            return ep_unusable(why, experts)
        reasons = [sizing.tp_skip_reason(config, gpus, ep=m) for m in _modes(experts, gpus, ep)]
        if not all(reasons):
            return None
        tp = [n for n in range(1, count + 1) if sizing.tp_ok(config, n)]
        split = [n for n in range(2, count + 1) if experts and sizing.tp_ok(config, n, ep=True)]
        sizes = _or(tp) + (f"; {_or(split)} with expert parallel" if split else "")
        return GpuboxError(
            "preflight",
            "gpus-dont-split",
            f"gpus = {gpus}: {reasons[0]}",
            f"set gpus to a size that splits it ({sizes}), or remove gpus to let plan pick",
        )

    def layout(
        self,
        instance: str,
        config: dict,
        size_on: Callable[[int], sizing.Sizing],
        *,
        goal: str,
        gpus: int | str | None = None,
        ep: bool | None = None,
    ) -> tuple[Layout, sizing.Sizing]:
        """(the copy's layout, its sizing) on `instance` (the plan's §2). The candidates: each tensor parallel size
        (sizing.tp_sizes), or the one `gpus` pins ("all": every GPU), with expert parallel as `_modes` tries it. Those
        that split the model (sizing.tp_skip_reason) and fit (`size_on`, sizing.size_vllm at that size: no other fit
        check; it sizes one copy of the weights as stored) survive. The choice: the pin; on PCIe (or one GPU) the fewest
        that fit, whatever the KV target, so copies fill the instance (tensor parallel over PCIe is the wiki's
        anti-pattern: ml-training/inference-optimization "12. Anti-Patterns"); on NVLink, of those whose cache holds
        sizing.KV_SEQS[goal] full sequences a GPU at the longest length any survivor keeps (sizing.meets_kv), else of
        the longest length, then the most KV a GPU, the most up to `self.rule`'s span times the fewest. A
        pick short of the target isn't `meets`: plan warns. Expert parallel where set, or where only it splits, or both
        do and the goal is in EP_FIRST. Past every candidate: the last size's refusal, or the heads (or the quantized
        shards) that no larger size splits, or `expert-parallel-unusable`."""
        rule = self.rule
        count, experts = instances.gpu_count(instance), sizing.experts(config)
        pin = count if gpus == "all" else gpus if isinstance(gpus, int) else None
        if pin is not None and (refused := self.pin_refusal(config, pin, ep, count)):
            raise refused
        last, last_n, top = None, 0, 0  # top: the most GPUs no setting splits the model over
        skipped: list[str] = []
        kept: list[tuple[int, bool, sizing.Sizing]] = []
        for n in [pin] if pin is not None else sizing.tp_sizes(count):
            modes = []
            for m in _modes(experts, n, ep):
                why = sizing.tp_skip_reason(config, n, ep=m)
                if why:
                    skipped.append(why)
                else:
                    modes.append(m)
            if not modes:
                top = n
                continue
            try:
                size = size_on(n)
            except GpuboxError as e:
                if e.code not in {"model-too-large", "kv-too-small"}:
                    raise
                last, last_n = e, n
                continue
            kept += [(n, m, size) for m in modes]
        if not kept:
            if pin is not None and last is not None:  # the pin splits it (pin_refusal), so its size refused it
                raise GpuboxError(
                    last.cls, last.code, last.cause, "raise gpus or remove it" if isinstance(gpus, int) else last.fix
                )
            if ep and all(sizing.ep_skip_reason(config, n) for n in sizing.tp_sizes(count)):
                raise ep_unusable(skipped[-1], experts)
            if last is None or top > last_n:  # the sizes that split it are too small, and no larger one splits it
                raise GpuboxError(
                    "preflight",
                    "model-too-large",
                    f"the model fits {instance} only across more GPUs than {last_n if last_n > 1 else 'one'}, and no "
                    f"larger tensor parallel size splits it: {'; '.join(skipped)} (vLLM's size must divide the "
                    "attention heads and a quantized layer's groups)",
                    "pick a smaller or quantized variant of the model",
                )
            raise last
        longest = max(s.max_model_len for _, _, s in kept)
        # sequences a GPU at longest
        per = {n: s.kv_tokens / longest / n for n, _, s in kept if s.kv_tokens is not None}
        meeting = [c for c in kept if sizing.meets_kv(c[2], goal, c[0], longest)]
        best = max(kept, key=lambda c: (c[2].max_model_len, per.get(c[0], 0)))[0]
        ok = meeting or [c for c in kept if c[0] == best]  # none meets: the longest length, then the most KV a GPU
        link, key = images.nvlink(instance), (goal, experts is not None)
        sizes = sorted({c[0] for c in (ok if link else kept)})  # PCIe: never a wider split for KV
        fewest = sizes[0]
        if pin is not None:
            n, why = pin, f"gpus = {json.dumps(gpus)} in gpubox.toml"
        elif not link:
            n, why = fewest, PCIE_WHY
        else:
            n = max(x for x in sizes if x <= min(count, fewest * rule[key]["span"]))
            why = (
                f"NVLink between GPUs: goal {goal}'s best split in the benchmark ({LAYOUT_MEASURED})"
                if LAYOUT_MEASURED
                else NVLINK_WHY
            )
        at = [(m, s) for x, m, s in kept if x == n]
        use = at[0][0] if len(at) == 1 else goal in EP_FIRST
        if use and ep is None:
            why += (
                f"; expert parallel: measured faster for goal {goal}"
                if len(at) > 1
                else "; expert parallel: tensor parallel would cut its experts into partial quantization blocks"
            )
        spans = rule[key]["close"]
        near = [s * fewest for s in spans] if spans or LAYOUT_MEASURED else [fewest]  # unmeasured: where the copies end
        close = () if pin is not None or not link else tuple(x for x in near if x in sizes and x != n)
        full = min(c[0] for c in kept if c[2].max_model_len == longest)
        return Layout(
            n,
            use,
            fewest,
            any(c[0] == n for c in meeting),
            per.get(n),
            why,
            close,
            full if pin is None and not link and full > n else 0,
        ), at[0][1]


class TeiPlanner:
    """TEI (and any engine not planned above): its DTYPE from the checkpoint's (engine_env.tei_dtype), its queue on a
    CPU type sized on `cpu_size` (sizing.cpu_bytes: its CPU image runs float32, Task 16 review I1)."""

    def render(self, req: RenderRequest) -> EngineRender:
        cfg, sel, files, instance, gpu, part = req.cfg, req.sel, req.files, req.instance, req.gpu, req.part
        args = req.checked_args()
        weights_bytes, cpu_size = req.weights_bytes, req.cpu_size
        model_type = str(files.config.get("model_type") or "")
        dtype = sizing.checkpoint_dtype(files.config)
        held = weights_bytes if gpu or cpu_size is None else cpu_size  # the bytes the copy computes with
        tokens = engine_env.tei_input_tokens(files.config, files.tei_encoder_config, args)
        cc = images.version_tuple(str((gpu or {}).get("compute_capability") or ""))
        env = engine_env.tei_env(
            sel, args=args, weights_bytes=held, dtype=dtype, model_type=model_type, input_tokens=tokens, cc=cc
        )
        input_s, fit = engine_env.tei_input_s(held, req.accel, tokens), engine_env.tei_fit_tokens(held, req.accel)
        if part:  # check_fit's rule, against the partition's memory
            need = instances.FIT_HEADROOM * instances.run_bytes(
                instance, weights_bytes, cpu_size or weights_bytes, gpu_float32=gpu_float32(sel, files)
            )
            if need > instances.partition_gb(part) * 1e9:
                raise partition_too_small(part, cfg.model, f"it needs about {need / 1e9:.2f} GB")
        startup, target = req.timeouts(0)
        return EngineRender(
            req.engine,
            args,
            env,
            None,
            None,
            req.copy_ic(1),
            startup,
            target,
            True,
            tokens,
            input_s,
            fit,
            instances.gpu_count(instance),
        )


PLANNERS: Mapping[str, EnginePlanner] = {  # keyed on EngineFamily, read by Selection.engine
    EngineFamily.RAY: RayPlanner(),
    EngineFamily.VLLM: VllmPlanner(),
    EngineFamily.TEI: TeiPlanner(),
    EngineFamily.SGLANG: SglangPlanner(),
}


def engine_render(
    sel: selecting.Selection,
    cfg: AppConfig,
    files: RepoFiles,
    *,
    instance: str,
    weights_bytes: int,
    accept_quality_risk: bool = False,
    where: Path | None = None,
    cpu_size: int | None = None,
    params: dict[str, int] | None = None,
    isolated: bool | None = None,
    staged: Sequence[tuple[str, int]] = (),
    engine: images.Engine | None = None,
    nodes: int = 1,
) -> EngineRender:
    """The selection's image, env, IC settings and isolation on `instance` (pure), by its family's planner after the
    one preamble every engine shares (the type's GPUs, the image, the MIG refusals). `engine`: the image to render
    for instead of the instance's pinned one (EKS's ray-llm: its own vLLM contract file, M4b ruling 35). vLLM is sized
    from config.json as it loads it ([engine_args] hf_overrides applied) with the user's max_model_len as the cap, and
    SM_VLLM_DTYPE has one writer (sizing.vllm_dtype through engine_args.merge); TEI's DTYPE comes from the checkpoint's
    (engine_env.tei_dtype). `where` is the app dir (a Ray app's isolation reads it). TEI's queue on a CPU type is sized
    on `cpu_size` (sizing.cpu_bytes: its CPU image runs float32, Task 16 review I1); None takes `weights_bytes` as that
    size. vLLM's GPU weights are one copy as stored (sizing.stored_bytes from `params`, HubMeta.dtypes: F9), else
    `weights_bytes`. `isolated` is plan's one value for the Ray branch (None: isolated_for decides here). SGLang is
    sized from the `staged` files (sizing.diffusion_size) and splits the instance by sglang_layout, in one copy that
    reserves every GPU (k = 1: a job's state lives in its copy). `nodes` past 1 (EKS's pipeline parallel, llm_render):
    one vLLM copy over that many `instance` nodes, tensor parallel over each node's GPUs, sized over all of them."""
    check_gpus(cfg, sel.engine, instance)
    req = RenderRequest(
        sel,
        cfg,
        files,
        instance,
        engine or images.for_instance(instance, sel.engine),
        weights_bytes,
        accept_quality_risk,
        where,
        cpu_size,
        params,
        isolated,
        staged,
        nodes,
    )
    req.refuse_partition()
    return (PLANNERS.get(sel.engine) or PLANNERS[EngineFamily.TEI]).render(req)  # every other engine: TEI's branch
