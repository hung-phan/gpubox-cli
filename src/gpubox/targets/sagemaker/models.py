"""[models.<name>]: extra engine models on the main model's endpoint (part D), each in its own slot, and their MIG
partitions."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gpubox import config, instances
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import Defaults, smoke_request
from gpubox.scaffold.invoke import init_invoke  # init's own engine-preset defaults
from gpubox.ship import weights
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker import (
    preflight,
    render,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.ledger import LedgerState
    from gpubox.targets.base import PlanContext

from gpubox.targets.prepare import plan_contract, prepare, sized_selection

if TYPE_CHECKING:
    from gpubox.engines.planners import EngineRender


def extra_reads(
    dep: str, fresh: list[dict], wake: str, st: LedgerState, slot: int | None = None
) -> list[tuple[str, str]]:
    """What plan reads that the render doesn't name (render.unrendered), the all-at-once scale-in only where the
    ledger records it (a k > 1 deploy made it), so a k = 1 plan reads nothing more (pure)."""
    made = {(r.resource_kind, r.name) for r in st.live()}
    return sorted(render.unrendered(dep, fresh, wake, slot) - (render.idle_pair(dep, slot) - made))


def partition_doc(inp: render.Inputs, names: Sequence[str]) -> dict:
    """The engine doc's `partitions` (not hashed: the requests carry them): the layout per GPU, and each IC's
    partition by its model's name ("" for one model, "main" for the main model of [models])."""
    who = ["main" if names else "", *names]
    each = [
        [n, str((x.ic or {}).get("AcceleratorPartitionType"))] for n, x in zip(who, (inp, *inp.models), strict=True)
    ]
    return {"layout": list(inp.partitions), "each": each}


# Part D: [models.<name>], extra engine models on the main model's endpoint, one inference component each in its own
# slot (render.ResourceNames: gpubox-<dep>-m1 to -m3; the main model's is -m0, and so is the endpoint)
MODELS_FIX = "set `gpus` in each [models.<name>] table (and the main model's) so their GPUs add up to the instance's"


def mode_change(dep: str, made: set[tuple[str, str]], multi: bool) -> GpuboxError | None:
    """A live endpoint under the other mode's names (pure): single and [models] names can't both fit one session
    policy, so a switch goes through down."""
    other = render.ResourceNames.of(dep, None if multi else 0).endpoint
    if ("endpoint", other) not in made:
        return None
    was, now = ("one model", "[models]") if multi else ("[models]", "one model")
    return GpuboxError(
        "preflight",
        "models-mode-change",
        f"{dep} is deployed with {was}, and this gpubox.toml has "
        f"{now}: their AWS names differ, so the deployment can't switch in place",
        "run gpubox down, then gpubox deploy",
    )


def model_slots(names: Sequence[str], deployed: Sequence[dict]) -> dict[str, int]:
    """Each [models] name's slot (pure): the one it was deployed in, else the lowest free one of 1 to 3."""
    was = {d.get("name"): d.get("slot") for d in deployed}
    out = {n: s for n in names if isinstance(s := was.get(n), int) and 0 < s < render.SLOTS}
    free = iter(s for s in range(1, render.SLOTS) if s not in out.values())
    return {n: out[n] if n in out else next(free) for n in names}


def partition_too_small(part: str, model: str, why: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "partition-too-small",
        f"{model} doesn't fit a {part} partition ({instances.partition_gb(part):g} GB): {why}",
        "pick a bigger partition in gpubox.toml, or remove `partition` to use whole GPUs",
    )


def partitioned(inp: render.Inputs, region: str) -> render.Inputs:
    """MIG (spec 2026-11-09, pure): the endpoint's partitions on each GPU from each IC's partition and copies (a
    [models] model's max copies; one model's copies an instance), and each IC's CPU and memory over the instance's
    partitions. Refused before any AWS call: a region without MIG, a layout over one GPU, an AMI the layout can't run."""
    if region not in instances.PARTITION_REGIONS:
        raise GpuboxError(
            "preflight",
            "partition-region",
            f"SageMaker has GPU partitions (MIG) in {', '.join(instances.PARTITION_REGIONS)}, not {region}",
            "set region in gpubox.toml to one of them, or remove `partition`",
        )
    t, each = inp.instance_type, (inp, *inp.models)
    types = [str((x.ic or {}).get("AcceleratorPartitionType")) for x in each]
    copies = [x.max_copies for x in each] if inp.models else [inp.per_instance]
    layout = instances.partition_layout(t, list(zip(types, copies, strict=True)))
    need, ami = instances.partition_ami(t, layout), images.ami_for(inp.engine, t)[0]
    if need and ami != need:
        raise GpuboxError(
            "preflight",
            "partition-ami",
            f"{', '.join(dict.fromkeys(layout))} on {t} needs the AMI "
            f"{need}, and the {inp.engine.key} image runs on {ami}",
            "pick another partition, or remove `partition`",
        )
    slots = instances.gpu_count(t) * len(layout)
    ics = [render.partition_ic(t, p, slots) for p in types]
    return replace(
        inp,
        partitions=layout,
        ic=ics[0],
        models=tuple(replace(x, ic=ic) for x, ic in zip(inp.models, ics[1:], strict=True)),
    )


def models_fit(
    gpus: Sequence[int], count: int, names: Sequence[str], copies: Sequence[int] | None = None
) -> GpuboxError | None:
    """The models' min copies, at least one each, fit one instance by the GPUs they reserve (pure): `gpus` is each
    copy's, the main model's first; their CPU and memory follow the GPUs (render.gpu_ic). `copies`: each model's min
    copies (F2, own bounds); None: one copy each, part D's check."""
    copies = [max(1, c) for c in copies] if copies is not None else [1] * len(gpus)
    if sum(c * g for c, g in zip(copies, gpus, strict=True)) <= count:
        return None
    each = ", ".join(
        f"{n} {g}" if c == 1 else f"{n} {c}x{g}"
        for n, g, c in zip(("the main model", *names), gpus, copies, strict=True)
    )
    total = sum(c * g for c, g in zip(copies, gpus, strict=True))
    return GpuboxError(
        "preflight",
        "models-dont-fit",
        f"the models reserve {total} GPUs ({each}) and the instance has {count}",
        MODELS_FIX,
    )


def model_smoke(task: str, engine: str, dep: str, mask: object) -> dict:
    """An extra model's smoke request: the [invoke] and example init writes for its task on its engine."""
    inv, body = init_invoke(task, engine, dep, mask)
    return smoke_request(
        Defaults(
            content_type=inv.content_type or "application/json",
            accept=inv.accept,
            custom_attributes=inv.custom_attributes,
            example=body,
        )
    )


def models_inputs(
    ctx: PlanContext, main: render.Inputs, eng: EngineRender, session, region: str
) -> tuple[render.Inputs, list[dict]]:
    """The main model's Inputs with each [models] model's (part D), and their plan doc entries. Each model is
    prepared and rendered as a deployment of its own on the main model's instance, then checked against the main one:
    an engine (never Ray), the same AMI and isolation, and every copy's GPUs on one instance."""
    from gpubox.engines.planners import engine_render  # planners imports models

    cfg, instance = ctx.app, main.instance_type
    if not instances.load()[instance].gpu:
        raise GpuboxError(
            "preflight",
            "models-need-gpu",
            f"[models] share one GPU instance, and {instance} has no GPU",
            "set instance_type to a GPU type, or deploy each model on its own",
        )
    slots = model_slots([m.name for m in cfg.models], DeployedRecord(cfg.deployment).facts().get("models") or [])
    ami = images.ami_for(eng.engine, instance)[0]
    subs, docs, gpus = [], [], [(eng.reserved_gpus() or (0, 0))[0]]
    for m, found in zip(cfg.models, ctx.model_reads, strict=True):
        sub = replace(
            cfg,
            model=m.model,
            revision=m.revision,
            task=m.task,
            engine=m.engine,
            engine_args=dict(m.engine_args),
            gpus=m.gpus,
            model_files=m.model_files,
            models=(),
            env={},
            code=None,
            image="",
            from_run="",
            invoke=None,
            network="",
            instance_type=instance,
            weights={},
            trust_remote_code=False,
            rerank_template="",  # the main model's own: only its Ray rerank app reads it, and a slot is never Ray
            partition=m.partition,
        )
        if m.preset:  # F2: its own bounds
            sub = replace(sub, preset=m.preset, scale_min=m.scale_min, scale_max=m.scale_max)
        region_of = ctx.region or cfg.region or ctx.user.aws.region or instances.HINT_REGION  # prepare's
        if sized_selection(sub, found.meta, found.files, ctx.accept_quality_risk, region_of)[0].engine == "ray":
            raise GpuboxError(
                "preflight",
                "models-need-engine",
                f"[models.{m.name}] selects a Ray app, and [models] serves engine models only (vllm, tei, sglang)",
                'set its `engine`, or serve it in a pipeline app ([weights], task = "custom")',
            )
        p = prepare(replace(ctx, app=sub, detection=found, model_reads=(), extras={}))
        e = engine_render(
            p.sel,
            sub,
            p.files,
            instance=instance,
            weights_bytes=p.size,
            accept_quality_risk=ctx.accept_quality_risk,
            params=dict(found.meta.dtypes),
            staged=p.selected,
        )
        e = replace(e, engine=images.served(session, e.engine, region))  # `session`: images.served's reader
        if images.ami_for(e.engine, instance)[0] != ami:
            raise GpuboxError(
                "preflight",
                "models-ami-mismatch",
                f"[models.{m.name}]'s {e.engine.key} image needs "
                "another AMI than the main model's, and one endpoint runs one AMI",
                "deploy that model on its own",
            )
        if e.isolated != eng.isolated:
            raise GpuboxError(
                "preflight",
                "models-isolation-mismatch",
                f"[models.{m.name}] runs network isolated "
                "and the main model doesn't, and one endpoint has one network setting",
                'remove network = "open", or deploy that model on its own',
            )
        gpus.append((e.reserved_gpus() or (0, 0))[0])
        meta, picked = found.meta, {n for n, _ in p.selected}
        smoke = model_smoke(m.task, p.sel.engine, cfg.deployment, found.files.tokenizer_config.get("mask_token"))
        lo, hi = config.bounds(m) if m.preset else (main.min_copies, main.max_copies)  # k = 1: copies are instances
        x = replace(
            main,
            min_copies=lo,
            max_copies=hi,
            model=m.model,
            revision=meta.sha,
            engine=e.engine,
            env=e.env,
            ic=e.ic,
            startup_s=e.startup_s,
            target=e.target,
            isolated=e.isolated,
            weights_files=tuple(n for n, _ in p.selected),
            weights_sizes=tuple(p.selected),
            weights_oids=tuple((n, o) for n, o in meta.oids if n in picked),
            model_files=m.model_files,
            weights_left_out=tuple(weights.left_out(meta.files, p.selected)) if m.model_files else (),
            bundle_sha256=p.bundle.sha256 if p.bundle else None,
            bundle_files=p.bundle.files if p.bundle else (),
            bundle_file_sha256=p.bundle.file_sha256 if p.bundle else (),
            user_env={},
            entrypoint=None,
            code_dir="app",
            deps=None,
            one_prefix=None,
            run_prefix=None,
            run_files=(),
            # audit 2026-11-17: every [models] repo is a Hub read (targets/__init__: detect with no source), so its
            # weights entry must carry no Source. Inheriting the main model's sent the extra's staging at the main's
            # folder or prefix with the extra's own Hub oids, which stage_one then refused as hub-mismatch: a deploy
            # that could never succeed, found only after the person approved it.
            weights_source={},
            slot=slots[m.name],
            models=(),
            extras=(),
        )
        subs.append(x)
        docs.append(
            {
                "name": m.name,
                "slot": x.slot,
                "model": m.model,
                "revision": meta.sha,
                "engine": e.engine.key,
                "gpus": gpus[-1],
                "ic": render.ResourceNames.of(cfg.deployment, x.slot).ic,
                "smoke": smoke,
                "contract": plan_contract(p.sel, sub, p.files, e.env, smoke).to_dict(),
                **({"min_copies": lo, "max_copies": hi} if m.preset else {}),
            }
        )
    own = any(m.preset for m in cfg.models)  # F2: each model's own min copies; else part D's one copy each
    copies = [main.min_copies, *(x.min_copies for x in subs)] if own else None
    # with partitions the layout's check holds every model's max copies (partitioned)
    if not cfg.partition and (
        err := models_fit(gpus, instances.gpu_count(instance), [m.name for m in cfg.models], copies)
    ):
        raise err
    return replace(main, slot=0, models=tuple(subs)), docs


def models_lives(aws, fresh: list[dict], st: LedgerState, dep: str, wake: str) -> dict[int, render.Live]:
    """One Live per slot the render or the ledger names (part D): a removed model's slot is read for its deletes."""
    made = {(r.resource_kind, r.name) for r in st.live()}
    rendered = {
        s for r in fresh if r["kind"] == "inference-component" and (s := render.slot_of(dep, r["name"])) is not None
    }
    lives: dict[int, render.Live] = {}
    for s in sorted(rendered | {x for x in render.live_slots(dep, made) if x is not None}):
        if s in rendered:
            sub = render.slot_requests(fresh, dep, s)
            lives[s] = preflight.live_state(aws, sub, extra=extra_reads(dep, sub, wake, st, s))
        else:
            lives[s] = preflight.live_state(aws, [], extra=render.slot_reads(dep, s))
        lives[s].applied_min = LedgerView(st).applied_floor()
    return lives
