"""The SageMaker target (spec section 4): one real-time endpoint per deployment, with one inference component.

`plan` is read-only. `apply` (deploy, stop, start) and `teardown` (down) run only after consent; each re-renders the
plan and refuses a changed hash before it makes any call that writes.
"""

from __future__ import annotations

import base64
import json
import math
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gpubox import config, engines, instances, state, targets
from gpubox.config import APP_FILE, AppConfig, TargetName, load_app
from gpubox.contracts import catalog, engine_args as knobs, select as selecting, sizing
from gpubox.engines import images
from gpubox.engines.planners import (
    FIT_CODES,
    LAYOUT_MEASURED,
    PLANNERS,
    EngineRender,
    Layout,
    LayoutPlanner,
    VllmPlanner,
    engine_render,
)
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import Ledger
from gpubox.serve_runtime import routes
from gpubox.sglang_adapter import adapter
from gpubox.ship import model_dir, weights
from gpubox.ship.sources import request_fields
from gpubox.targets.aws_session import reads
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.prepare import (
    DeployPrepared,
    code_root,
    deps_block,
    entrypoint_for,
    isolated_for,
    not_offered,
    pipeline_fit,
    plan_contract,
    prepare,
    select_engine,
)
from gpubox.targets.sagemaker import (
    allowlist,
    engine_env,
    logs as sagemaker_logs,
    names_lint,
    own_image,
    preflight,
    render,
)
from gpubox.targets.sagemaker.aws import (
    Aws,
    Stack,
    approve_operator,
    approved_types,
    connect,
    operator_policy,
)
from gpubox.targets.sagemaker.instance_walk import (
    InstanceWalk,
    Walk,
    check_fit,
    check_gpus,
    engine_error,
    gpu_float32,
    graviton_fix,
    graviton_off,
    graviton_types,
    pool_fallbacks,
    pools_price,
    recommended_rows,
    recommender_types,
    row_quotas,
    stack_keeps,
)
from gpubox.targets.sagemaker.lifecycle import fresh_session, idle_tail_for, plan_down, plan_lifecycle
from gpubox.targets.sagemaker.models import (
    extra_reads,
    mode_change,
    models_inputs,
    models_lives,
    partition_doc,
    partitioned,
)
from gpubox.targets.sagemaker.plan_warnings import (
    _direct,
    ami_warnings,
    cores_warning,
    logs_ok,
    logs_warning,
    not_enabled_warning,
    not_run_warnings,
    plan_warnings,
    pool_quota_warning,
    quality_risk,
    route_warnings,
    staged_bytes,
)
from gpubox.targets.sagemaker.update import (
    COPY_BYTES_PER_S,
    MEASURED_ON,
    STAGE_BYTES_PER_S,
    UPDATE_DOWN_ESTIMATED,
    UPDATE_DOWN_MIN,
    carried,
    cold_start_min,
    live_per_of,
    surge_checks,
    update_facts,
    update_mode,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.events import Emitter
    from gpubox.ledger import LedgerState
    from gpubox.serve_runtime.contract import Contract


METRICS = "/metrics"  # vLLM's Prometheus text, reachable by route= (R60), mounted outside vllm.json's routers
# engine_doc's `metrics` is `{"detailed": bool}`, [metrics] detailed (render.METRICS_CONFIG, on by default since
# 2026-11-09): no price estimate, as CloudWatch bills each metric and the count varies by GPUs and engine.
# vllm.json route conditions that hold without a flag, an env var or a file gpubox never sets (engine_args.FORBIDDEN,
# engine_env.FORBIDDEN_ENV): "always", or the runner's supported tasks only
GATED = ("envs.", "getattr(", "profiler_config", "static_dir", "unregistered")
RUNNER_TASKS = {"": ("'generate' in supported_tasks",), "pooling": ("POOLING_TASKS",)}
ENTRY = ("/invocations",)  # SageMaker's own entry: what route= is read from, never a route


def check_stack_isolation(stack: Stack, cfg: AppConfig, *, isolated: bool) -> bool:
    """RequireNetworkIsolation=true (bootstrap 0.10, Task 12): IAM denies an open render's CreateModel and
    CreateEndpointConfig, so plan refuses it first, before any read, with the fix the file's version needs (pure).
    Returns `isolated`: plan's one value for this refusal, engine_render's and the image path's."""
    if isolated or stack.parameters.get("RequireNetworkIsolation") != "true":
        return isolated
    if cfg.v >= config.VERSION:
        fix = 'remove network = "open" from gpubox.toml'
    else:  # v1/v2: open by today's rule (custom code, or app/code/requirements.txt listing a package); no network key
        fix = (
            "run gpubox init --upgrade: a v 3 file is isolated, its requirements.txt vendored at plan (a catalog "
            "app can instead empty app/code/requirements.txt)"
        )
    raise GpuboxError(
        "preflight",
        "network-required-by-stack",
        "this account's gpubox stack has RequireNetworkIsolation on: IAM refuses new Models and endpoint configs "
        "without network isolation",
        fix,
    )


def fit_error(
    cfg: AppConfig,
    p: DeployPrepared,
    meta,
    t: str,
    *,
    cpu_size: int,
    accept: bool,
    layouts: dict[str, Layout | sizing.SglangLayout] | None = None,
) -> GpuboxError | None:
    """check_fit's refusal on `t`, or None; for an engine that lays a copy out (LayoutPlanner) also its render's
    (engine_render: for vLLM the KV cache's room, a split of the heads, expert parallel that can run), with the layout
    recorded in `layouts` (the walk's preference). SGLang sizes over the type's GPUs by its own layout alone
    (sglang_layout, C1), and a type with fewer GPUs than `gpus` is skipped too. No `meta`: nothing to size."""
    if (
        cfg.instance_type == t
    ):  # the named type's own refusal (gpus), before a fit message about memory it never reaches
        check_gpus(cfg, p.sel.engine, t)
    if meta is None:
        return None
    try:
        if p.sel.engine != "sglang":
            check_fit(
                cfg.model,
                p.size,
                t,
                cpu_size=cpu_size,
                gpu_float32=gpu_float32(p.sel, p.files),
                family=p.sel.engine,
                gpus=cfg.gpus,
                accelerator=p.sel.accelerator,
                can_narrow=p.sel.engine == "ray" and not cfg.model_files,
            )
        if isinstance(planner := PLANNERS.get(p.sel.engine), LayoutPlanner):
            eng = engine_render(
                p.sel,
                cfg,
                p.files,
                instance=t,
                weights_bytes=p.size,
                accept_quality_risk=accept,
                cpu_size=cpu_size,
                params=dict(meta.dtypes),
                staged=p.selected,
            )
            if layouts is not None and (lay := planner.layout_of(eng)):
                layouts[t] = lay
    except GpuboxError as e:
        if e.code not in FIT_CODES:
            raise
        return e
    return None


def availability(
    family: str,
    accelerator: str,
    *,
    bounds: tuple[int, int] = (render.MIN_COPIES, render.MAX_COPIES),
    update: dict | None = None,
    instance: str | None = None,
    per_instance: int = 1,
    stage_bytes: int = 0,
    copy_bytes: int = 0,
    endpoint_up: bool = False,
) -> dict:
    """D3, stated plainly: up to `bounds[1]` instances, each running `per_instance` copies, scale to zero when the
    floor is 0, the measured cold start and update downtime (and whether that downtime is an estimate). Task 17A,
    with `update` (update_facts): how an update goes, `rolling` with the surge instance's estimate, or `recreate`
    with why. `scale_in` "idle" at k > 1 with room to scale: it scales in only when idle, all at once. This deploy's
    own minutes (`deploy_min`, an estimate) when it stages weights (`stage_bytes`, at STAGE_BYTES_PER_S) or copies them
    into a new model prefix (`copy_bytes`, at COPY_BYTES_PER_S), then the cold start, or on a live endpoint
    (`endpoint_up`) the new copy's start (`update_down_min`)."""
    lo, hi = bounds
    out: dict[str, Any] = {
        "copies": hi * per_instance,
        "instances": hi,
        "scale_to_zero": lo == 0,
        "cold_start_min": cold_start_min(family, accelerator),
        "update_down_min": UPDATE_DOWN_MIN[family, accelerator],
    }
    if per_instance > 1 and lo < hi:  # render's DisableScaleIn
        out["scale_in"] = "idle"
    if stage_bytes or copy_bytes:
        stage, copy = (
            math.ceil(n / rate / 60) for n, rate in ((stage_bytes, STAGE_BYTES_PER_S), (copy_bytes, COPY_BYTES_PER_S))
        )
        start = out["update_down_min"] if endpoint_up else out["cold_start_min"]
        out |= {
            "weights_bytes": max(stage_bytes, copy_bytes),
            "stage_min": stage,
            "copy_min": copy,
            "start": "update" if endpoint_up else "cold",
            "deploy_min": stage + copy + start,
        }
    if update is not None and update.get("mode") == "rolling":
        out |= {"update": "rolling", "update_extra_min": update["extra_min"], "update_extra_usd": update["extra_usd"]}
    elif update is not None:
        out |= {"update": "recreate", "update_reason": update["reason"]}
    if carried(instance, accelerator):
        out["carried_over_from"] = MEASURED_ON[accelerator]  # the cold start and downtime were run on that type
    return out | ({"update_down_estimate": True} if (family, accelerator) in UPDATE_DOWN_ESTIMATED else {})


def smoke_checks(contract: Contract, smoke: dict, example: bytes) -> list[dict]:
    """The smoke request against the contract plan shows, before any AWS call: its route is one of the contract's (or
    absent on TEI), vLLM gets an explicit route= (its body-shape dispatch is no contract), and the example carries the
    keys the route's shape needs (Catalog.required). Returns warnings; raises smoke-route or smoke-shape."""
    out: list[dict] = []
    raw = routes.route_of(smoke.get("custom_attributes"))
    if contract.engine == "tei":
        if raw:
            out.append(
                {
                    "code": "smoke-route",
                    "message": f"TEI takes no route=: the smoke request's route={shown(raw)} "
                    "is ignored; remove custom_attributes from [invoke]",
                }
            )
        spec = contract.primary
    else:
        if raw is None and contract.engine == "vllm":
            raise GpuboxError(
                "preflight",
                "smoke-route",
                "[invoke] sends no route=, and vLLM's routes are chosen by route=",
                f'set [invoke] custom_attributes = "route={contract.primary.path}"',
            )
        try:
            spec = contract.route(routes.normalize(raw)) if raw else contract.primary
        except routes.RouteError:
            spec = None
        if spec is None or spec.proxy_only:
            raise GpuboxError(
                "preflight",
                "smoke-route",
                f"[invoke] sends route={shown(str(raw))}, which isn't a route "
                f"of this deployment ({', '.join(_direct(contract))})",
                "fix [invoke] custom_attributes",
            )
    need = catalog.load().required.get(spec.shape, ())
    try:
        doc = json.loads(example) if need else {}
    except (ValueError, RecursionError):
        doc = None
    missing = [k for k in need if not isinstance(doc, dict) or k not in doc]
    if missing:
        raise GpuboxError(
            "preflight",
            "smoke-shape",
            f"the [invoke] example has no {', '.join(missing)}, which {spec.path} ({spec.shape}) needs",
            f"use the example gpubox init writes for {spec.path} "
            "(init the model into a new directory and copy examples/ and [invoke])",
        )
    return out


def reachable_routes(contract: Contract, runner: str, key: str = "vllm") -> list[str]:
    """R36, R60 (D2): the vLLM routes any principal with sagemaker:InvokeEndpoint reaches by route= besides the
    contract's: every route the image's contract file (lock key `key`: vllm.json, vllm-cpu.json) registers
    unconditionally or for the runner's tasks (none gated by a flag, an env var or a file gpubox never sets), and
    /metrics. gpubox ui's /r/ and gpubox invoke send only the contract's."""
    if contract.engine != "vllm":
        return []
    marks = RUNNER_TASKS.get(runner, ())
    found = {
        str(r["path"])
        for r in engines.VllmCaps.load(key).routes
        if r["condition"] == "always"
        or (not any(g in r["condition"] for g in GATED) and any(m in r["condition"] for m in marks))
    }
    return sorted((found | {METRICS}) - set(contract.paths()) - set(ENTRY))


def walk_prefer(
    sel: selecting.Selection, goal: str, layouts: Mapping[str, Layout | sizing.SglangLayout]
) -> Callable[[str], bool]:
    """The walk's preference (I3, N5): for an engine that lays a copy out (LayoutPlanner: vLLM, SGLang) on a GPU, the
    types whose layout `fit_error` recorded holds what its planner prefers; for any other engine or accelerator, none.
    Never by instance_type, so approve's re-render (which pins the planned type) ranks as plan did."""
    planner = PLANNERS.get(sel.engine)
    if isinstance(planner, LayoutPlanner) and sel.accelerator == "gpu":
        return lambda t: planner.prefers(layouts.get(t), goal)
    return lambda _t: True


def wants_one_prefix(v: int, engine_key: str) -> bool:
    """Whether a deploy with a bundle renders the model's one S3 prefix (pure): a v 3 file's Ray app (not an image,
    vLLM or TEI)."""
    return v >= config.VERSION and engine_key in render.RAY_ENGINES


def selection_doc(sel: selecting.Selection, goal: str) -> dict:
    """The plan's `selection` (not hashed: the requests and the contract are): why this task and engine."""
    return {
        "task": sel.task,
        "task_reason": sel.task_reason,
        "engine_reason": sel.reason,
        "goal": goal,
        "pooling": sel.pooling,
        "prompts": list(sel.prompts),
        "notes": list(sel.notes),
    }


def whole(x: float | None) -> float | int | None:
    """A whole float as an int (Task 10 review M2): Python prints 1.0, JavaScript 1, so the plan holds 1."""
    return int(x) if isinstance(x, float) and x.is_integer() else x


def engine_doc(
    eng: EngineRender,
    sel: selecting.Selection,
    contract: Contract | None = None,
    *,
    metrics: bool = True,
    image: own_image.Pinned | None = None,
    bounds: tuple[int, int] = (render.MIN_COPIES, render.MAX_COPIES),
    update: dict | None = None,
    instance: str | None = None,
    per_instance: int = 1,
    deploy: dict | None = None,
) -> dict:
    """The plan's `engine` (not hashed: the image, env and isolation are in the requests): what plan and consent
    print, vLLM's sizing and reachable routes, TEI's batch and queue, whether the endpoint config turns enhanced
    metrics and detailed observability on (`metrics`, [metrics] detailed: what it turns on is in that request, which
    the plan hash covers), and D3's availability, with how an update goes (`update`, Task 17A) and this
    deploy's own phases (`deploy`: availability's stage_bytes, copy_bytes and endpoint_up)."""
    doc: dict[str, Any] = {
        "family": eng.engine.family,
        "version": eng.engine.version,
        "image_tag": eng.engine.tag,
        "accelerator": eng.engine.accelerator,
        "network": "isolated" if eng.isolated else "open",
        "engine_args": dict(eng.args),
        "availability": availability(
            eng.engine.family,
            eng.engine.accelerator,
            bounds=bounds,
            update=update,
            instance=instance,
            per_instance=per_instance,
            **(deploy or {}),
        ),
        "startup_s": eng.startup_s,
        "start_bound_min": render.start_bound_min(2 * eng.startup_s + render.IC_MARGIN_S),
    }
    reserved = eng.reserved_gpus()
    if reserved and reserved[1] > 1:  # a multi-GPU type: the GPUs this copy reserves (vLLM's TP size, else the app's)
        doc["gpus"] = {"reserved": reserved[0], "instance": reserved[1]}
        if (lay := eng.layout) and lay.gpus:
            g = reserved[1]
            doc["layout"] = {
                "copies": g // lay.gpus,
                "gpus": lay.gpus,
                "ep": lay.ep,
                "link": "nvlink" if instance and images.nvlink(instance) else "pcie",
                "why": lay.why,
                "measured": bool(LAYOUT_MEASURED),
                "close": [{"copies": g // m, "gpus": m} for m in lay.close],
            }
    if (sg := eng.sglang) and instance:  # one copy holds the instance; SGLang's replicas of `gpus` GPUs run inside it
        doc["layout"] = {
            "copies": 1,
            "gpus": sg.gpus,
            "replicas": sg.replicas,
            "split": list(sg.split) if sg.split else None,
            "fsdp": sg.fsdp,
            "fits": sg.fits,
            "streams": sg.streams,
            "mode": sg.mode,
            "link": "nvlink" if images.nvlink(instance) else "pcie",
            "gpu_gib": round((instances.load()[instance].gpu or {})["memory_gb"] * 1e9 / 2**30, 1),
            "why": sg.why,
        }
    if sg:  # the adapter's own limits (sglang_adapter.adapter); one instance at most (jobs-one-instance)
        doc["jobs"] = {
            "max_instances": 1,
            "part_bytes": adapter.PART,
            "queue": adapter.QUEUE_PER_REPLICA * sg.replicas,
            "keep_s": adapter.KEEP_S,
            "output": engine_env.SGLANG_OUTPUT[sel.task],
        }
    if eng.size is not None:
        doc |= {
            "max_model_len": eng.size.max_model_len,
            "kv": "estimated" if eng.size.kv_per_token else "unknown",
            "kv_tokens": eng.size.kv_tokens,
            "concurrency": whole(eng.size.concurrency),
            **({"max_new_tokens": eng.max_new_tokens} if eng.max_new_tokens else {}),
        }
    if contract is not None and contract.engine == "vllm":
        doc["reachable"] = reachable_routes(contract, sel.runner, eng.engine.key)
    if eng.engine.family == "tei" and eng.env:
        doc |= {
            "tei_batch": int(eng.env["MAX_CLIENT_BATCH_SIZE"]),
            "tei_in_flight": int(eng.env["MAX_CONCURRENT_REQUESTS"]),
            "tei_input_tokens": eng.input_tokens,
        }
        if eng.input_s > engine_env.QUEUE_S:  # SEL-RR-1: consent gives the estimate, not "about 50 s of work"
            doc |= {"tei_input_s": round(eng.input_s), "tei_fit_tokens": eng.fit_tokens}
    doc["metrics"] = {"detailed": metrics}
    if image is not None:  # an own image: the digest plan pinned (the Model names it, so the hash covers it)
        doc["image"] = {
            "uri": image.uri,
            "tag": image.ref.tag,
            "pushed_at": image.pushed_at,
            "bytes": image.size,
            "checked": image.config is not None,
        }
    return doc


def smoke_example(smoke: dict) -> bytes:
    """The smoke request's body (smoke_request base64-encodes the [invoke] example)."""
    return base64.b64decode(smoke.get("body_base64", ""))


def image_render(p: own_image.Pinned, cfg: AppConfig, *, instance: str, isolated: bool) -> EngineRender:
    """An image's render on `instance` (pure): its Engine and AMI (own_image.engine_for), the default IC, cfg's
    startup timeout, and the isolation plan_deploy computed once (Task 12's `iso`)."""
    check_gpus(cfg, "image", instance)
    engine = own_image.engine_for(p, instance, cfg.gpu_ami)
    ic = (
        render.gpu_ic(instance, instances.max_gpus(instance, "image", cfg.gpus))
        if cfg.gpus and instances.gpu_count(instance)
        else render.default_ic(instance)
    )
    return EngineRender(
        engine,
        {},
        {},
        None,
        None,
        ic,
        cfg.startup_timeout_s or render.STARTUP_S,
        5.0,
        isolated,
        instance_gpus=instances.gpu_count(instance),
    )


def gpu_fix(
    cfg: AppConfig,
    sel: selecting.Selection,
    meta,
    p: DeployPrepared,
    region: str,
    stack: Stack,
    *,
    accept: bool,
    cpu_size: int,
) -> str:
    """What a quota refusal adds where goal cost put vLLM on Graviton (final review I4): the GPU route, never a switch
    to it; its type is the cheapest GPU type the stack allows that serves and holds the model, else "a GPU type"."""
    if sel.engine != "vllm" or sel.accelerator != "cpu" or cfg.instance_type:
        return ""
    t = ""
    with suppress(GpuboxError):
        gpu = select_engine(cfg, meta, p.files, p.size, accept, region, graviton=False)
        on_gpu = replace(p, sel=gpu)
        ranked = InstanceWalk(
            instances.of_accelerator("gpu"),
            region=region,
            engine_check=lambda x: engine_error(cfg, gpu, meta, p.files, p.size, accept, region, x),
            fit_check=lambda x: fit_error(cfg, on_gpu, meta, x, cpu_size=cpu_size, accept=accept),
        ).ranked()
        t = next((x for x in ranked if stack_keeps(stack, x)), "")
    to = f'instance_type = "{t}"' if t else "instance_type to a GPU type"
    return f'; or set {to} in gpubox.toml (or goal = "balanced") to serve on a GPU'


@dataclass(frozen=True)
class QuotaReads:
    """The instance quotas plan reads, each when the walk or the rows first ask (lazy, so every render of a plan reads
    the same ones in the same order): a type's endpoint quota against this account's `used` instances of it and the
    most instances the deploy `needed`."""

    client: Any  # service-quotas
    region: str
    used: Mapping[str, int]
    needed: int

    def value(self, t: str):
        return preflight.quota_value(self.client, instances.load()[t].quota_code)

    def check(self, t: str) -> dict:
        return preflight.quota_check(t, self.region, self.value(t), self.used.get(t, 0), needed=self.needed)


@dataclass(frozen=True)
class Picked:
    """What plan_deploy picked and read, beside the requests: finish's inputs. `quota_checks`: the type's and the
    account-wide ones; `unreadable`: endpoints with no config to count; `image`: an own image's pinned digest; `update`
    (update_facts, Task 17A); `row_quotas` and `row_types`: what the recommender ranks (None: no quota read / every
    default type); `gate`: a deploy --from-run's eval gate (hashed, R9); `alternatives`: the walk's (not hashed)."""

    instance: str
    quota_checks: Sequence[dict] = ()
    unreadable: int = 0
    image: own_image.Pinned | None = None
    extra_warnings: Sequence[dict] = ()
    update: dict | None = None
    row_quotas: Mapping[str, dict] | None = None
    gate: dict | None = None
    alternatives: Sequence[str] = ()
    row_types: Sequence[str] | None = None
    models: Sequence[dict] = ()
    fallbacks: Sequence[str] = ()  # the instance pools after `instance` (pool_fallbacks), priced in finish


@dataclass(frozen=True)
class DeployRequests:
    """DeployPlanner.requests' result: the render inputs, the reconciled requests, how an update goes, the [models]."""

    inp: render.Inputs
    reqs: list[dict]
    update: dict
    models: list[dict]


@dataclass(frozen=True)
class DeployPlanner:
    """A deploy plan's reads and render, in plan_deploy's order (the AWS reads, lazy quota reads included, must stay in
    it, or plan and approve hash differently). `prepared` is final: graviton_off's reselect happens in `of`.
    `layouts`: the layout fit_check records per type, which the walk's preference reads."""

    ctx: PlanContext
    prepared: DeployPrepared
    aws: Aws
    ledger: LedgerState
    deployed: str | None  # the deployed instance type, if any
    layouts: dict[str, Layout | sizing.SglangLayout] = field(default_factory=dict)

    @classmethod
    def of(cls, ctx: PlanContext) -> DeployPlanner:
        """prepare, the pins' refusal before any AWS call, then the session, the ledger and the deployed type."""
        cfg, p = ctx.app, prepare(ctx)
        cls.check_pins(cfg, p)
        aws = connect(ctx.user, region=ctx.region, deployment=cfg.deployment, write=False, profile=ctx.profile)
        st = Ledger(state.ledger_path(cfg.deployment)).replay()
        LedgerView(st).check_identity(aws.account, aws.region)
        if changed := mode_change(cfg.deployment, {(r.resource_kind, r.name) for r in st.live()}, bool(cfg.models)):
            raise changed
        deployed = DeployedRecord(cfg.deployment).facts().get("instance_type")
        meta = ctx.detection.meta if ctx.detection else None
        if graviton_off(cfg, p.sel, meta, p, aws.region, aws.stack, deployed):  # a deployed GPU type, or none enabled
            sel = select_engine(cfg, meta, p.files, p.size, ctx.accept_quality_risk, aws.region, graviton=False)
            p = replace(p, sel=sel)
        return cls(ctx, p, aws, st, deployed)

    @staticmethod
    def check_pins(cfg: AppConfig, p: DeployPrepared) -> None:
        """N6: an int `gpus` pin's split for vLLM, before any AWS call."""
        if p.sel.engine == "vllm" and isinstance(cfg.gpus, int):
            refused = VllmPlanner.pin_refusal(
                knobs.overridden(p.files.config, cfg.engine_args),
                cfg.gpus,
                cfg.engine_args.get("enable_expert_parallel"),
                max(map(instances.gpu_count, instances.load())),
            )
            if refused:
                raise refused

    @property
    def meta(self):
        """The Hub's facts; None: a blank app (init --blank) has no model."""
        return self.ctx.detection.meta if self.ctx.detection else None

    @cached_property
    def cpu_size(self) -> int:
        """float32 on CPU (I1)."""
        p, meta = self.prepared, self.meta
        return sizing.cpu_bytes(dict(meta.dtypes), p.files.config, p.size) if meta else 0

    @cached_property
    def bounds(self) -> tuple[int, int]:
        """(min, max) instances; F2: max is the most of one model's."""
        cfg = self.ctx.app
        lo, hi = config.bounds(cfg)
        return lo, max([hi, *(config.bounds(m)[1] for m in cfg.models if m.preset)])

    def engine_check(self, t: str) -> GpuboxError | None:
        p = self.prepared
        return engine_error(
            self.ctx.app, p.sel, self.meta, p.files, p.size, self.ctx.accept_quality_risk, self.aws.region, t
        )

    def fit_check(self, t: str) -> GpuboxError | None:
        return fit_error(
            self.ctx.app,
            self.prepared,
            self.meta,
            t,
            cpu_size=self.cpu_size,
            accept=self.ctx.accept_quality_risk,
            layouts=self.layouts,
        )

    def pick_instance(self, quotas: QuotaReads) -> Walk:
        """The walk over the selection's accelerator's types, whatever type this render is pinned to (approve's
        re-render pins the planned one), so every render of a plan walks the same types and reads the same quotas. A
        quota refusal adds the Graviton and GPU routes to its fix."""
        cfg, p, aws = self.ctx.app, self.prepared, self.aws
        sel = p.sel
        prefer = walk_prefer(sel, cfg.goal, self.layouts)
        try:
            return InstanceWalk(
                instances.of_accelerator(sel.accelerator),
                region=aws.region,
                engine_check=self.engine_check,
                fit_check=self.fit_check,
                explicit=cfg.instance_type,
                prefer=prefer,
            ).pick(stack=aws.stack, quota_of=quotas.check, deployed=self.deployed)
        except GpuboxError as e:
            if e.code == "quota":
                e.fix += graviton_fix(
                    sel, graviton_types(cfg, sel, self.meta, p, aws.region, aws.stack, self.engine_check)[1]
                )
                e.fix += gpu_fix(
                    cfg,
                    sel,
                    self.meta,
                    p,
                    aws.region,
                    aws.stack,
                    accept=self.ctx.accept_quality_risk,
                    cpu_size=self.cpu_size,
                )
            raise

    def render_engine(self, instance: str, pinned: own_image.Pinned | None, iso: bool) -> EngineRender:
        """An own image's render, else the selection's (engine_render) with the region's copy of the pinned image."""
        cfg, p, aws = self.ctx.app, self.prepared, self.aws
        if pinned is not None:
            return image_render(pinned, cfg, instance=instance, isolated=iso)
        eng = engine_render(
            p.sel,
            cfg,
            p.files,
            instance=instance,
            weights_bytes=p.size,
            accept_quality_risk=self.ctx.accept_quality_risk,
            where=p.where,
            cpu_size=self.cpu_size,
            params=dict(self.meta.dtypes) if self.meta else None,
            isolated=iso,
            staged=p.selected,
        )
        return replace(eng, engine=images.served(aws.source or aws.session, eng.engine, aws.region))

    def training_run(self, eng: EngineRender):
        """R15: a run's output serves only through a v 3 Ray app's one prefix, as gpubox-run/ (R19); None: no
        from_run."""
        cfg, p, meta = self.ctx.app, self.prepared, self.meta
        if not cfg.from_run:
            return None
        if p.bundle is None or not wants_one_prefix(cfg.v, eng.engine.key):
            raise GpuboxError(
                "preflight",
                "from-run-needs-ray-app",
                f"from_run serves a training run's output "
                f"through your own Ray app code (GPUBOX_RUN), and {cfg.deployment} runs "
                f"{eng.engine.key}",
                "serve the run from a v 3 app with your own code (gpubox init "
                "--blank, or a task's app), or remove from_run from gpubox.toml",
            )
        from gpubox.targets.sagemaker.train import run_source

        vendored = [f"{q.name}=={q.version}" for q in p.deps.lock.vendored] if p.deps else []
        return run_source(
            cfg.from_run,
            self.aws,
            engine_uri=eng.engine.uri,
            shipped=vendored,
            model=cfg.model,
            revision=meta.sha if meta else "",
        )

    def requests(
        self, instance: str, eng: EngineRender, run, base: list[dict], ceiling, fallbacks: Sequence[str] = ()
    ) -> DeployRequests:
        """The render inputs, the fresh requests reconciled with what is live (its reads), how an update goes, and
        this deployment's earlier model prefixes to release. `base`: the type's and the account-wide quota checks;
        `fallbacks`: the instance pools after the type (pool_fallbacks)."""
        ctx, cfg, p, aws, meta, st = self.ctx, self.ctx.app, self.prepared, self.aws, self.meta, self.ledger
        sel = p.sel
        lo, hi = self.bounds
        picked = {n for n, _ in p.selected}  # the staged files: the apply checks each against the Hub oid pinned (G10)
        one_prefix = None
        if p.bundle is not None and wants_one_prefix(cfg.v, eng.engine.key):
            model_dir.check_files(p.bundle.files)  # a reserved top-level name stops the plan before any AWS call
            weights_pfx = (
                render.weights_prefix(cfg.model, meta.sha, code=True, files=cfg.model_files)
                if cfg.model and meta
                else None
            )
            one_prefix = model_dir.ModelDirSpec(
                p.bundle.sha256,
                p.deps.packed.sha256 if p.deps else None,
                weights_pfx,
                {n: o for n, o in meta.oids if n in picked} if meta else {},
                run={"prefix": run.prefix, "etags": dict(run.files)} if run else None,
                extras={e.name: {"weights": e.prefix, "oids": dict(e.oids)} for e in p.extras} or None,
            ).digest()
        # copies an instance runs; lo, hi stay instances for the quotas. Part D: 1, every model's copy shares it
        k = 1 if cfg.models else render.per_instance(instance, eng.ic)
        inp = render.Inputs(
            deployment=cfg.deployment,
            app=cfg.app,
            model=cfg.model,
            revision=meta.sha if meta else "",
            instance_type=instance,
            engine=eng.engine,
            bucket=aws.stack.bucket,
            runtime_role_arn=aws.stack.runtime_role_arn,
            weights_files=tuple(n for n, _ in p.selected),
            bundle_sha256=p.bundle.sha256 if p.bundle else None,
            bundle_files=p.bundle.files if p.bundle else (),
            bundle_file_sha256=p.bundle.file_sha256 if p.bundle else (),
            weights_oids=tuple((n, o) for n, o in meta.oids if n in picked) if meta else (),
            weights_sizes=tuple(p.selected),  # each staged file's Hub size: staging's room check (weights.stage)
            weights_source=request_fields(meta) if meta else {},
            wake=cfg.wake,
            warm_s=cfg.warm_s,
            min_copies=lo * k,
            max_copies=hi * k,
            instance_ceiling=ceiling,
            surge=render.SURGE if all(c["ok"] for c in surge_checks(base)) else 0,
            idle_after_s=cfg.idle_after_s,
            routing=cfg.routing,
            user_env=dict(cfg.env),
            entrypoint=entrypoint_for(cfg, code_root(cfg, p.where)) if sel.engine == "ray" else None,
            code_dir=config.code_of(cfg).dir,
            deps=(p.deps.packed.sha256, p.deps.packed.size, p.deps.lock.sha256) if p.deps else None,
            model_files=cfg.model_files,
            weights_left_out=tuple(weights.left_out(meta.files, p.selected)) if cfg.model_files and meta else (),
            one_prefix=one_prefix,
            run_prefix=run.prefix if run else None,
            run_files=run.files if run else (),
            env=eng.env,
            isolated=eng.isolated,
            ic=eng.ic,
            startup_s=eng.startup_s,
            target=cfg.scale_target if cfg.scale_target is not None else eng.target,
            extras=p.extras,
            log_retention_days=cfg.log_retention_days if logs_ok(aws.stack) else None,
            metrics=cfg.detailed_metrics,
            fallbacks=tuple(fallbacks),
        )
        models: list[dict] = []
        if cfg.models:
            inp, models = models_inputs(ctx, inp, eng, aws.source or aws.session, aws.region)
        if cfg.partition:  # MIG, the person's choice: config holds the main model and every [models] to one, or none
            inp = partitioned(inp, aws.region)
        fresh = render.deploy_requests(inp)
        # wake = "start" renders no wake path: a deployment from before P6 may still have one (G11, design 11.3-4); a
        # render with no window may follow one that set it (I-2). Either is read too, and deleted.
        lives = models_lives(aws, fresh, st, cfg.deployment, inp.wake) if cfg.models else {}
        live = lives.get(0) or preflight.live_state(aws, fresh, extra=extra_reads(cfg.deployment, fresh, inp.wake, st))
        # review I2: a leftover hold's MinCapacity 1 isn't the old floor
        live.applied_min = LedgerView(st).applied_floor()
        ep_config = next(r for r in fresh if r["kind"] == "endpoint-config")
        variant = ep_config["request"]["ProductionVariants"][0]
        # what this update meets: the live max too, in instances
        surge_now = surge_checks(base, live_max=render.instances_for(live.target_max or 0, k))
        mode = update_mode(
            live,
            stack_version=aws.stack.version,
            region=aws.region,
            surge=surge_now,
            max_instances=variant["ManagedInstanceScaling"]["MaxInstanceCount"],
            max_copies=inp.max_copies,
            per_instance=k,
            live_per=live_per_of(live, ep_config),
        )
        if cfg.models:  # part D: a changed IC is recreated while the other models serve
            mode = {"mode": "recreate", "reason": None, "why": None}  # no update in place in v1
            reqs = render.reconcile_models(fresh, lives, dep=cfg.deployment, wake=inp.wake)
        else:
            reqs = render.reconcile(fresh, live, wake=inp.wake, can_roll=mode["mode"] == "rolling")
        ic_req = next(r for r in fresh if r["kind"] == "inference-component")
        update = update_facts(
            mode,
            instance=instance,
            region=aws.region,
            ic_req=ic_req,
            max_copies=inp.max_copies,
            live_max=live.target_max or 0,
            per_instance=k,
        )
        from gpubox.targets.sagemaker.teardown import plan_releases

        if one_prefix:  # Task 15: this deployment's earlier model prefixes, removed after ready (hashed, on the card)
            gone = plan_releases(
                st,
                model_dir.prefix(one_prefix),
                cfg.deployment,
                aws.account,
                aws.region,
            )
            reqs += gone
        return DeployRequests(inp, reqs, update, models)

    def plan(self) -> TargetPlan:
        """The checks that need no read, then every read in its order, the render and finish."""
        ctx, cfg, p, aws, meta = self.ctx, self.ctx.app, self.prepared, self.aws, self.meta
        sel = p.sel
        iso = check_stack_isolation(aws.stack, cfg, isolated=isolated_for(sel, p.where or Path(), cfg))
        ref = own_image.parse(cfg.image) if cfg.image else None
        # all three before any read; the digest is pinned here, never in the apply's session (no ECR)
        if ref is not None:
            own_image.check_location(ref, account=aws.account, region=aws.region)
            own_image.require_bootstrap(aws.stack, ref)
        if cfg.instance_type and not instances.offered(cfg.instance_type, aws.region):
            raise not_offered(cfg.instance_type, aws.region)
        pinned = None
        recorded = DeployedRecord(
            cfg.deployment
        ).ceiling()  # Task 17's ledger setting: the ceiling when the config is gone
        with reads("read the account's endpoints, quotas and this deployment's resources"):
            if ref is not None:
                pinned = own_image.pin(aws.client("ecr"), ref)
            endpoint = render.ResourceNames.of(cfg.deployment, 0 if cfg.models else None).endpoint
            used, unreadable = preflight.usage(aws.client("sagemaker"), endpoint)
            quotas = QuotaReads(aws.client("service-quotas"), aws.region, used, self.bounds[1])
            w = self.pick_instance(quotas)
            instance, checks = w.instance, w.checks
            # goal cost on the GPU: a Graviton type that would serve it, which the stack leaves out (graviton_off)
            cpu, cpu_allowed = (
                ("", "")
                if cfg.goal != "cost" or sel.accelerator != "gpu"
                else graviton_types(cfg, sel, meta, p, aws.region, aws.stack, self.engine_check)
            )
            # the recommender's types, with the walk's quotas and, past them, row_quotas' lazy reads in their order:
            # every render of a plan ranks the same quotas (Task 19 round 2)
            row_types = recommender_types(
                w.ranked,
                region=aws.region,
                stack=aws.stack,
                goal=cfg.goal,
                accelerator=sel.accelerator,
                engine=sel.engine,
                engine_check=self.engine_check,
                fit_check=self.fit_check,
            )
            rows_quota = row_quotas(
                quotas.value, aws.region, used, quotas.needed, known=checks, engine=sel.engine, order=row_types
            )
            # max instances against the two account-wide quotas too (Task 17; Task 17A adds its surge to this list)
            account_checks, account_warnings = preflight.account_checks_or_skip(
                aws.region,
                {
                    k: preflight.account_quota_value(quotas.client, code)
                    for k, code in allowlist.account_quotas().items()
                },
                sum(used.values()),
                needed=quotas.needed,
            )
            if not all(c["ok"] for c in account_checks):
                raise preflight.quota_error([c for c in account_checks if not c["ok"]])
            # Task 17A: the live ceiling (Task 17's ledger setting only when the config is gone), and the surge a new
            # endpoint renders (max + 1: no live target to read yet)
            ceiling = preflight.endpoint_ceiling(aws, endpoint, recorded=recorded)
            base = [checks[instance], *account_checks]
            eng = self.render_engine(instance, pinned, iso)
            # instance pools: the same GPU host's types, so an InsufficientCapacity on the type falls back to them
            pooled, short = pool_fallbacks(
                instance,
                w.ranked,
                rates=instances.rates(aws.region),
                quota_of=lambda t: checks[t] if t in checks else quotas.check(t),
                ami_of=lambda t: images.ami_for(eng.engine, t)[0],
            )
            fallbacks = [t for t, _ in pooled]
            cores = cores_warning(
                instance,
                sel.engine,
                (eng.ic or render.CPU_IC)["NumberOfCpuCoresRequired"],
                region=aws.region,
                stack=aws.stack,
                quota_of=lambda t: checks[t] if t in checks else quotas.check(t),
            )
            run = self.training_run(eng)
            built = self.requests(instance, eng, run, base, ceiling, fallbacks)
            mine = {
                "deployment": cfg.deployment,
                "account": aws.account,
                "region": aws.region,
                "instance_type": instance,
            }
            if not policy_fits(aws.stack, {**mine, "requests": built.reqs}):
                fallbacks, pooled, short = [], [], []  # the apply's session policy has no room for the pool types
                built = self.requests(instance, eng, run, base, ceiling)
                operator_policy(aws.stack, {**mine, "requests": built.reqs})  # one type must fit too, or refuse now
        inp = built.inp
        tp = finish(
            ctx,
            p,
            eng,
            built.reqs,
            {"account": aws.account, "region": aws.region},
            Picked(
                instance,
                [checks[instance], *(c for _, c in pooled), *account_checks],
                unreadable,
                image=pinned,
                extra_warnings=[
                    *account_warnings,
                    *([pool_quota_warning(instance, short)] if short else []),
                    *ami_warnings(eng.engine, instance),
                    *([cores] if cores else []),
                    *not_run_warnings(eng.engine, instance),
                    *(
                        pipeline_fit(cfg, code_root(cfg, p.where), inp.ic or render.default_ic(instance))
                        if sel.engine == "ray"
                        else []
                    ),
                    *(run.warnings if run else ()),
                    *([] if logs_ok(aws.stack) else [logs_warning(aws.stack)]),
                    *(
                        [not_enabled_warning(w.not_enabled, instance, aws.region, stack=aws.stack)]
                        if w.not_enabled
                        else []
                    ),
                    *(
                        [not_enabled_warning(w.no_quota, instance, aws.region, checks[w.no_quota])]
                        if w.no_quota
                        else []
                    ),
                    *(
                        [not_enabled_warning(cpu, instance, aws.region, stack=aws.stack)]
                        if cpu and not cpu_allowed
                        else []
                    ),
                ],
                update=built.update,
                row_quotas=rows_quota,
                gate=run.gate if run else None,
                alternatives=w.alternatives,
                row_types=row_types,
                models=built.models,
                fallbacks=fallbacks,
            ),
        )
        if inp.partitions and tp.engine is not None:  # what plan and the card print (card.lines.partition_lines)
            tp.engine["partitions"] = partition_doc(inp, [m.name for m in cfg.models])
        return tp


def policy_fits(stack: Stack, plan: dict) -> bool:
    """Whether the apply's session policy (operator_policy) of `plan` fits STS's limit (pure): a long deployment ID's
    from-run deploy has no room for its instance pools' types (session_policy.MAX_CHARS), so it keeps one type. With
    no pool type to drop the plan can't be made to fit, so the refusal is raised here, at plan time, instead of
    inside the approved apply's session (audit 2026-11-17: a long ID or S3 source prefix overflows with one type)."""
    try:
        operator_policy(stack, plan)
    except GpuboxError as e:
        if e.code != "session-policy-too-long" or not isinstance(approved_types(plan), list):
            raise
        return False
    return True


def plan_deploy(ctx: PlanContext) -> TargetPlan:
    """The task picks the contract and, with the goal, the engine (contracts/select/); the instance's accelerator
    picks the engine's image. vLLM and TEI deployments are env-only containers, weights at /opt/ml/model, network
    isolated; Ray deployments run the app's code. No model ID picks anything (product-decisions, 2026-10-13). A v 3
    Ray app's from_run adds the training run's output to its one prefix, and its eval gate to the plan (Task 11b)."""
    return DeployPlanner.of(ctx).plan()


def finish(
    ctx: PlanContext,
    p: DeployPrepared,
    eng: EngineRender,
    reqs: list[dict],
    target_fields: dict,
    picked: Picked,
) -> TargetPlan:
    """The deploy plan from its requests (pure but for the deployed facts it compares with): lint, validation, the
    contract and its smoke checks, and the warnings plan, plan --json and both consent surfaces show. `picked`: the
    type and what plan_deploy read beside the requests (Picked); its `update` goes in the warnings and the engine
    doc."""
    cfg, sel, instance, update = ctx.app, p.sel, picked.instance, picked.update
    k = 1 if cfg.models else render.per_instance(instance, eng.ic)  # part D: the models share each instance
    render.lint(reqs, engine=eng.engine)
    render.validate(reqs)
    # A Ray app's contract is the one its bundle holds (R26); vLLM's and TEI's take the env plan rendered.
    contract = p.contract or plan_contract(sel, cfg, p.files, eng.env, p.smoke)
    warnings = route_warnings(p.smoke.get("custom_attributes")) + [dict(w) for w in p.warnings]
    warnings += [dict(w) for w in picked.extra_warnings]
    warnings += smoke_checks(contract, p.smoke, smoke_example(p.smoke))
    if p.deps:
        warnings += [dict(w) for w in p.deps.warnings]
    if picked.unreadable:
        warnings.append(
            {
                "code": "usage-unknown",
                "message": f"{picked.unreadable} other endpoint(s) in this account have no endpoint config to read "
                "(it was deleted while the endpoint runs), so the quota check may count too few",
            }
        )
    warnings += plan_warnings(
        cfg.deployment,
        sel,
        eng,
        instance,
        reqs,
        contract,
        cfg.engine_args,
        region=target_fields["region"],
        v=cfg.v,
        image=picked.image,
        idle=cfg.idle,
        update=update,
        goal=cfg.goal,
    )
    if p.bundle and any(r["kind"] == "model-dir" for r in reqs):  # Task 15: S3 keeps no exec bit
        lost = model_dir.exec_warning(model_dir.executables(p.bundle, p.deps.packed.path if p.deps else None))
        if lost:
            warnings.append(lost)
    # Task 19: the recommender's rows, ranked in code with no AWS call. The quota of each type is what plan_deploy
    # read for it (the walk's and row_quotas'); without them (a bare finish) it is "unknown".
    meta = ctx.detection.meta if ctx.detection else None
    cpu_size = sizing.cpu_bytes(dict(meta.dtypes), p.files.config, p.size) if meta else 0
    # None: no quota read, every row's is unknown
    quotas = dict(picked.row_quotas) if picked.row_quotas is not None else None
    rows, no_pick = recommended_rows(
        cfg,
        sel,
        p.files,
        p.size,
        cpu_size,
        region=target_fields["region"],
        meta=meta,
        accept=ctx.accept_quality_risk,
        quotas=quotas,
        types=picked.row_types,
    )
    new = {r["kind"] for r in reqs if r["action"] == "create"}  # a reused weights or model prefix moves nothing
    deploy = {
        "stage_bytes": staged_bytes(reqs, "create"),
        "copy_bytes": staged_bytes(reqs) * ("model-dir" in new),
        "endpoint_up": any(r["kind"] == "endpoint" and r["action"] == "none" for r in reqs),
    }
    return TargetPlan(
        target_fields=dict(target_fields),
        requests=reqs,
        instance_type=instance,
        price_per_hour=pools_price(instance, picked.fallbacks, target_fields["region"]),
        # The measured tail of the type's family: when the instance, and its billing, goes. At k > 1 the idle alarm
        # releases the copy, not target tracking, so the tail is that alarm's (audit 2026-11-17).
        idle_tail=idle_tail_for(instance, cfg.idle_after_s, k),
        hold_s=cfg.hold_s,
        idle_after_s=cfg.idle_after_s,
        quota_checks=list(picked.quota_checks),
        warnings=warnings,
        excluded=list(p.bundle.excluded) if p.bundle else [],  # R7
        wake=cfg.wake,
        warm_s=cfg.warm_s,
        smoke=p.smoke,
        contract=contract.to_dict(),
        engine=engine_doc(
            eng,
            sel,
            contract,
            image=picked.image,
            bounds=config.bounds(cfg),
            update=update,
            instance=instance,
            per_instance=k,
            deploy=deploy,
            metrics=cfg.detailed_metrics,
        ),
        selection=selection_doc(sel, cfg.goal),
        quality_risk=quality_risk(sel, cfg.engine_args),
        recommendation=rows[0].to_dict() if rows and rows[0].feasible else None,
        recommendation_note=no_pick,
        alternatives=[t for t in picked.alternatives if t not in picked.fallbacks],  # a pool already fell back
        deps=deps_block(p, reqs, eng.isolated),
        gate=picked.gate,
        per_instance=k,
        models=list(picked.models),
    )


def deployed_config(dep: str) -> AppConfig:
    """The config of what is deployed, from the ledger header and the deploy's carried plan fields: `stop`, `start`
    and `down` plan from it, never from gpubox.toml, so an edit that isn't deployed yet (another model or app)
    can't reach their plans or start's smoke, and a moved, deleted or broken gpubox.toml blocks none of them (spec
    8.3 for down). `app` isn't hashed, so the ID stands in.

    The wake and window are the last approved deploy's or start's (targets.last_window), never a stop's own None, so a
    start after a stop re-arms the window (I1); a deployment from before P6 moves to the defaults on its next
    consented start (design 11.3-4). The idle is the approved one (N1); a window recorded before idle was can only be
    (start, None) for idle = "off" (make_plan refuses it otherwise), so that is the idle it infers."""
    record = DeployedRecord(dep)
    st, facts = record.ledger(), record.facts()
    h = st.header or {}  # ledger() refused a ledger with none
    window = targets.last_window(dep)
    wake, warm_s = window.get("wake", config.WAKE_DEFAULT), window.get("warm_s", config.WARM_DEFAULT_S)
    idle = window.get("idle") or ("off" if (wake, warm_s) == ("start", None) else "on")
    if "min_copies" in st.settings and st.settings.get("idle") in {"on", "off"}:
        # The applied setting (arm_scaling, idle.run) wins over the last deploy's or start's: `gpubox idle on` after a
        # warm deploy leaves a window-less record. A start then needs the window the setting implies (config's rule).
        idle = st.settings["idle"]
        if idle == "on" and warm_s is None and wake == "start":
            warm_s = config.WARM_DEFAULT_S
    if idle == "off":
        warm_s = None  # config's own rule: always warm has no window, whatever the last deploy or start put
    try:
        target = TargetName(h.get("target", TargetName.SAGEMAKER))
    except ValueError:  # only a hand-edited or damaged ledger names no gpubox target
        raise GpuboxError(
            "preflight",
            "damaged-ledger",
            f"{dep}'s ledger header names the target '{shown(str(h.get('target')))}', which isn't a gpubox target",
            f"restore {dep}'s ledger.ndjson from a backup, or gpubox init a new deployment",
        ) from None
    return AppConfig(
        deployment=dep,
        app=dep,
        model=facts.get("model", ""),
        revision=facts.get("revision", ""),
        template=facts.get("template", ""),
        task=facts.get("task", ""),
        target=target,
        region=h["region"],
        idle=idle,
        preset="warm" if idle == "off" else "demo",
        wake=wake,
        warm_s=warm_s,
    )


def _no_plan(command: str) -> GpuboxError:
    """plan() for a command that runs without a plan (invoke, logs, status): they ship, so no milestone is named."""
    return GpuboxError(
        "preflight",
        "not-implemented",
        f"SageMaker has no plan for `{command}`",
        f"only deploy, stop, start and down are planned; run `gpubox {command}` itself, without a plan",
    )


def _not_applied(command: str) -> GpuboxError:
    """apply() for a plan it doesn't run: deploy, stop and start apply here; a down plan applies through teardown(),
    which gpubox down calls."""
    return GpuboxError(
        "preflight",
        "not-implemented",
        f"SageMaker's apply doesn't run a `{command}` plan",
        "a down plan applies through teardown: run gpubox down",
    )


class SageMakerTarget:
    name = TargetName.SAGEMAKER
    logs = staticmethod(sagemaker_logs.read)

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        if ctx.command in {"stop", "start"}:
            return plan_lifecycle(ctx)
        if ctx.command == "idle":
            from gpubox.targets.sagemaker import idle
            from gpubox.targets.sagemaker.wake import scaling_armed

            st = DeployedRecord(ctx.app.deployment).ledger()  # refused not-deployed with no ledger
            return idle.plan_idle(
                ctx,
                on=ctx.app.idle == "on",
                facts=DeployedRecord(ctx.app.deployment).facts(),
                armed=all(
                    scaling_armed(st, ctx.app.deployment, s)
                    for s in render.live_slots(ctx.app.deployment, {(r.resource_kind, r.name) for r in st.live()})
                ),  # every [models] slot's
                st=st,
            )
        if ctx.command == "benchmark":
            from gpubox import bench

            # not-deployed with no ledger
            return bench.plan_benchmark(ctx, st=DeployedRecord(ctx.app.deployment).ledger())
        raise _no_plan(ctx.command)

    def apply(self, plan: dict, approval, emit: Emitter) -> dict:
        aws = approve_operator(plan, approval, emit)
        if plan["command"] == "deploy":
            from gpubox.targets.sagemaker.apply import deploy

            return deploy(
                plan,
                emit,
                aws=aws,
                app_dir=state.indexed_app_dir(plan["deployment"]),
                reconnect=fresh_session(plan, approval),
            )
        if plan["command"] in {"stop", "start"}:
            from gpubox.targets.sagemaker.lifecycle import run

            return run(plan, emit, aws=aws, reconnect=fresh_session(plan, approval))
        if plan["command"] == "idle":
            from gpubox.targets.sagemaker import idle

            return idle.run(plan, emit, aws=aws)
        if plan["command"] == "benchmark":
            from gpubox import bench

            return bench.run(plan, emit, aws=aws)
        raise _not_applied(plan["command"])

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """The config a re-render uses: gpubox.toml for `deploy`; `down`, `stop` and `start` plan what is deployed
        (deployed_config), so the planner and the approval's re-render agree whatever gpubox.toml says. `invoke` calls
        what is deployed too, and never a deployment that `down` took away (it would only fail in AWS)."""
        if command == "invoke":
            DeployedRecord(deployment).refuse_if_deleted()
            return deployed_config(deployment)
        if command in targets.FROM_DEPLOYED:  # the commands that plan what is deployed, not gpubox.toml
            return deployed_config(deployment)
        return load_app(state.indexed_app_dir(deployment) / APP_FILE)

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        from gpubox.targets.sagemaker.status import status

        return status(deployment, profile=profile, serving=serving)

    def teardown(self, plan: dict, approval, emit: Emitter) -> dict:
        return approved_down(plan, approval, emit)


def approved_down(plan: dict, approval, emit: Emitter) -> dict:
    """An endpoint's approved down (SageMaker's, and a training run's: its jobs' kinds are in the plan)."""
    from gpubox.targets.sagemaker.teardown import check_down_plan, down

    check_down_plan(plan)  # before the operator role is assumed
    names_lint.check(plan["requests"], plan["deployment"], account=plan["account"], region=plan["region"])
    return down(plan, emit, aws=approve_operator(plan, approval, emit))
