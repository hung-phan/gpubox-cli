"""The SageMaker instance walk (research 5): the types a deployment may run on, ranked and read for quota
(InstanceWalk), the fit and stack checks it runs on each type, and the recommender's rows."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import instances
from gpubox.contracts import select as selecting, sizing
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import (
    allowlist,
    engine_env,
    preflight,
    recommend,
)
from gpubox.targets.sagemaker.aws import (
    Stack,
    caps_are_patterns,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.config import AppConfig

from gpubox.targets.prepare import DeployPrepared, blank_selection, select_engine, sized_selection, staged_files


def gpu_float32(sel: selecting.Selection, files: RepoFiles) -> bool:
    """Whether the engine serves the weights at float32 on a GPU from a checkpoint stored narrower (final review F7):
    TEI CUDA serves a checkpoint that isn't float16 at float32 (engine_env.tei_dtype)."""
    if sel.engine != "tei":
        return False
    dtype = sizing.checkpoint_dtype(files.config)
    model_type = str(files.config.get("model_type") or "")
    return dtype in sizing.HALF_DTYPES and engine_env.tei_dtype(dtype, "gpu", model_type) == engine_env.TEI_FLOAT32


def copy_fit(
    t: str, size: int, *, cpu_size: int, gpu_float32: bool = False, family: str = "", gpus: int | str | None = None
) -> dict:
    """instances.fit for one copy on `t` as check_fit counts it (its docstring): over the GPUs the copy reserves, and
    never on a type with fewer GPUs than `gpus` asks (a CPU type too)."""
    run = size if family == "vllm" else instances.run_bytes(t, size, cpu_size, gpu_float32=gpu_float32)
    n = instances.max_gpus(t, family, gpus)
    if gpus is not None and instances.gpu_count(t) < (gpus if isinstance(gpus, int) else 1):
        return {
            "ok": False,
            "need_gb": instances.fit(run, t, gpus=n, family=family)["need_gb"]
            if family == "vllm"
            else round(run * instances.FIT_HEADROOM / 10**9, 2),
            "have_gb": 0,
            "against": f"GPUs ({gpus} wanted)",
        }
    return instances.fit(run, t, gpus=n, family=family)


def check_fit(
    model: str,
    size: int,
    instance: str,
    *,
    cpu_size: int,
    gpu_float32: bool = False,
    family: str = "",
    gpus: int | str | None = None,
    accelerator: str = "",
    can_narrow: bool = False,
) -> None:
    """The M1a fit check on the type plan picked; the fix names the cheapest types the model fits that plan may pick
    for the engine `family` (instances.picks, of its accelerators: vLLM's are GPUs; a "gpu" `accelerator`, the app's
    own, keeps the fix to GPU types), and with `can_narrow` (a Ray app with no model_files: it stages every copy of the
    weights the repo has) says model_files can stage fewer. Each type holds
    the weights as its copy runs them (instances.run_bytes): `cpu_size` (sizing.cpu_bytes, float32) on a CPU type,
    the staged `size` on a GPU type, or `cpu_size` there too when the engine serves float32 on it (`gpu_float32`),
    across as many of the type's GPUs as the engine `family` splits a copy over (instances.max_gpus: vLLM all, else
    one, or the app's `gpus` where it has one: a type with fewer GPUs than that count holds nothing). vLLM serves
    `size` on either (a Graviton CPU type: instances.fit's CPU rule for it)."""
    fit_on = partial(copy_fit, size=size, cpu_size=cpu_size, gpu_float32=gpu_float32, family=family, gpus=gpus)
    fit = fit_on(instance)
    if fit["ok"]:
        return
    # vLLM: GPU (picks holds no Graviton type), and on a Graviton type the Graviton types too, cheapest first
    accels = ("gpu",) if accelerator == "gpu" else images.FAMILIES.get(family, ("cpu", "gpu"))
    usable = {t for acc in accels if acc in {"cpu", "gpu"} for t in instances.picks(acc)}
    if family == "vllm" and images.vllm_key(instance) != "vllm":
        usable |= {t for t in instances.load() if images.vllm_key(t) != "vllm"}
    fits = [t for t in instances.load() if t in usable and fit_on(t)["ok"]]
    narrow = (
        "; or set model_files in gpubox.toml to stage only the files you load (one precision, not every copy of the weights)"
        if can_narrow
        else ""
    )
    raise GpuboxError(
        "preflight",
        "model-too-large",
        f"{model} needs about {fit['need_gb']} GB, and {instance} has {fit['have_gb']} GB of {fit['against']}",
        (
            f"set instance_type in gpubox.toml (or pass --instance-type) to a type it fits: {', '.join(instances.shortlist(fits))}"
            if fits
            else "pick a smaller or quantized variant of the model: no allowlisted instance type holds it"
        )
        + narrow,
    )


def check_gpus(cfg: AppConfig, engine: str, instance: str) -> None:
    """The refusals of gpubox.toml's `gpus` (an own image's, a Ray app's or vLLM's GPUs a copy, SGLang's a replica) on the
    planned type."""
    if cfg.gpus is None:
        return
    count = instances.gpu_count(instance)
    if engine == "tei":
        raise GpuboxError(
            "preflight",
            "gpus-not-for-engine",
            f"gpus is set, and {cfg.deployment} runs {engine}",
            "remove gpus: TEI runs on one GPU",
        )
    if not count:
        raise GpuboxError(
            "preflight",
            "gpus-on-cpu",
            f"gpus is set, and {instance} has no GPU",
            f"set instance_type in gpubox.toml to a GPU type, for example {instances.picks('gpu')[0]}",
        )
    if isinstance(cfg.gpus, int) and cfg.gpus > count:
        raise GpuboxError(
            "preflight",
            "too-many-gpus",
            f"gpus = {cfg.gpus}, and {instance} has {count} GPUs",
            'lower gpus, use gpus = "all", or set instance_type to a type with more GPUs',
        )


def admin_step(types: list[str], stack: Stack | None = None) -> str:
    """What a type the stack leaves out needs first (fix round 1, multigpu-2): plan refuses a type the stack's
    AllowedInstanceTypes leaves out (allowed_by_stack). A patterns stack (0.14.0-draft on) allows every type by
    default, so one that leaves a type out was narrowed by its admin (trial 3: README says the default allows all)."""
    why = (
        "an admin narrowed this stack's AllowedInstanceTypes from the default, every type"
        if stack is not None and caps_are_patterns(stack)
        else "this stack leaves it out"
    )
    return f"{', '.join(types)} only once an admin adds it to the gpubox stack's AllowedInstanceTypes ({why})"


def usable(
    candidates: list[str], region: str, *, named: bool, catalog: dict | None = None, rates: Mapping | None = None
) -> list[str]:
    """The candidates with a rate in `region` and a known quota code (pure). A named type without a code is refused
    (instance-not-allowed); an unnamed one is dropped quietly; none left is instance-not-offered. `catalog`: the rows
    (instances.load() by default); `rates`: the region's (instances.rates by default)."""
    catalog = catalog or instances.load()
    rates = instances.rates(region) if rates is None else rates
    if named and not catalog[candidates[0]].quota_code:
        raise GpuboxError(
            "preflight",
            "instance-not-allowed",
            f"gpubox has no Service Quotas code for {candidates[0]}, so it cannot check your quota",
            "name another instance type",
        )
    kept = [t for t in candidates if t in rates and catalog[t].quota_code]
    if not kept:
        raise GpuboxError(
            "preflight",
            "instance-not-offered",
            f"no instance type to pick from is offered in {region}",
            f"deploy in a region that offers one of: {', '.join(instances.shortlist(candidates))}",
        )
    return kept


def allowed_by_stack(stack: Stack, candidates: list[str]) -> list[str]:
    """The candidates the stack's AllowedInstanceTypes (IAM's StringLike cap on CreateEndpointConfig; patterns, ml.*
    by default) allows, in order; all of them on a stack without it (pure). None allowed: refused before any read, so
    no apply stages the weights and makes the Model only to be refused AccessDenied."""
    if "AllowedInstanceTypes" not in stack.parameters:
        return candidates
    cap, like = stack.parameters["AllowedInstanceTypes"], caps_are_patterns(stack)
    kept = [t for t in candidates if allowlist.stack_allows(cap, t, like=like)]
    if kept:
        return kept
    others = instances.shortlist(t for t in instances.picks() if allowlist.stack_allows(cap, t, like=like))
    raise GpuboxError(
        "preflight",
        "instance-not-allowed",
        f"this account's gpubox stack leaves {', '.join(instances.shortlist(candidates))} out of its AllowedInstanceTypes: IAM refuses an "
        "endpoint config on it",
        f"ask an admin to add {', '.join(instances.shortlist(candidates))} to the gpubox stack's AllowedInstanceTypes"
        + (
            f", or set instance_type in gpubox.toml (or pass --instance-type) to one it allows: {', '.join(others)}"
            if others
            else ""
        ),
    )


PICK_READS = 24  # the pick's search: the most types, best-ranked first (the preferred, then the rest, each that


# many), whose quota it reads (research 5 step 8)
ALT_READS = 4  # past the pick's rank position, the most types read for its next 2 alternatives


ROW_READS = 6  # the recommender's: the most row types row_quotas looks at


@dataclass(frozen=True)
class Walk:
    """walk's result: the type plan approves, the quota checks it read (by type), the types the stack allows that
    hold the model and serve its engine (best first), the best 2 others it read with quota, a better type the stack
    leaves out ("recommended, not enabled"), and the best-ranked better type it read whose quota has no room."""

    instance: str
    checks: dict[str, dict]
    ranked: list[str]
    alternatives: list[str]
    not_enabled: str | None
    no_quota: str | None


@dataclass(frozen=True)
class InstanceWalk:
    """The walk over `candidates` in `region` (research 5): the checks each type must pass (`engine_check`: plan's
    select, run for each type; `fit_check`: the weights fit), a named type (`explicit`), the rows and rates read
    (instances.load() and instances.rates(region) by default) and the types `prefer` holds first."""

    candidates: list[str]
    region: str
    engine_check: Callable[[str], GpuboxError | None] = lambda _t: None
    fit_check: Callable[[str], GpuboxError | None] = lambda _t: None
    explicit: str | None = None
    catalog: dict[str, instances.Instance] | None = None
    rates: Mapping[str, float] | None = None
    prefer: Callable[[str], bool] = lambda _t: True

    def ranked(self) -> list[str]:
        """The walk's steps 1-5 (pure but for the checks): `candidates` that `region` offers (usable), minus the types the
        engine can't serve it on (`engine_check`: plan's select, run for each type), minus GPUs below compute capability
        8.0 unless named (decision B), minus the types the weights don't fit (`fit_check`), ranked with the types `prefer`
        holds first (vLLM's: its layout meets the goal's KV floor, prefers), then by $/h with ties to a type gpubox has
        run, then by name: never by whether one is named, so approve's re-render (which names the planned type) ranks as
        plan did. A named type a step drops is refused with that step's error, and so is the first type when a step drops
        them all."""
        candidates, region, explicit, prefer = self.candidates, self.region, self.explicit, self.prefer
        catalog = self.catalog or instances.load()
        rates = instances.rates(region) if self.rates is None else self.rates
        if explicit:
            candidates = [explicit, *(t for t in candidates if t != explicit)]
        kept = usable(candidates, region, named=bool(explicit), catalog=catalog, rates=rates)

        def below_cc(t: str) -> GpuboxError | None:
            if t == explicit or instances.auto(catalog[t]):
                return None
            cc = (catalog[t].gpu or {}).get("compute_capability")
            return GpuboxError(
                "preflight",
                "instance-not-allowed",
                f"{t}'s GPU has compute capability {cc}, and plan picks one below 8.0 only when it is named",
                f"set instance_type in gpubox.toml (or pass --instance-type) to {t} to use it",
            )

        for problem in (self.engine_check, below_cc, self.fit_check):
            errors = {t: problem(t) for t in kept}
            first = errors[kept[0]]
            if first is not None and (explicit or all(errors.values())):
                raise first
            kept = [t for t in kept if errors[t] is None]
        return sorted(kept, key=lambda t: (not prefer(t), rates[t], not catalog[t].tested, t))  # one accelerator

    def pick(self, *, stack: Stack, quota_of: Callable[[str], dict], deployed: str | None = None) -> Walk:
        """The instance plan approves (research 5, steps 2-9), pure but for the callables, in this order:
        1-5. ranked: offered, served by the engine, CC 8.0 unless named, fits, ranked by `prefer`, then $/h;
        6. split by the stack's AllowedInstanceTypes (allowed_by_stack); a type it leaves out that ranks above the pick
           is `not_enabled`;
        7. quotas read lazily (`quota_of`, preflight.quota_check's shape), by rank position alone, so plan and approve's
           re-render (which names the planned type) read the same set: the `deployed` type first; then in rank order up
           to the first with quota, the preferred types, then the rest, PICK_READS each; then up to ALT_READS more past
           it, until 2 more have quota; then a named type, if not read yet. A failed read fails the plan only for the
           type it deploys or searches for: in a named plan, only the named type's;
        8. preflight.choose over what was read: a named type, which never falls back, else the deployed one if it has
           quota, else the best-ranked that has. None has: refused with the 3 best-ranked codes read, the best first.
        `alternatives`: the best 2 others with quota among those read; `no_quota`: the best-ranked read type ranked above
        the pick whose quota has no room (a "recommended, not enabled" row). plan_deploy refuses a named type the region
        doesn't offer before this."""
        explicit, prefer = self.explicit, self.prefer
        ranked = self.ranked()
        if explicit:
            allowed_by_stack(stack, [explicit])  # a named type the stack leaves out is refused, as before
        allowed = allowed_by_stack(stack, ranked)  # every one left out: refused, naming the 3 best
        checks: dict[str, dict] = {}

        def read(t: str, *, advice: bool = False) -> bool:
            if t not in checks:
                try:
                    checks[t] = quota_of(t)
                except (ClientError, BotoCoreError):
                    if not advice:
                        raise
                    return False  # advice (an alternative, or a named plan's other types): a failed read leaves it out
            return checks[t]["ok"]

        advice = bool(explicit)  # a named plan's own read is the only one that can fail it
        if deployed in allowed:
            read(deployed, advice=advice and deployed != explicit)
        # the preferred types first, then the rest, each capped: 24 preferred types without quota never hide the cheap one
        n = sum(map(prefer, allowed))  # allowed is ranked preferred-first
        search = [*allowed[: min(n, PICK_READS)], *allowed[n : n + PICK_READS]]
        found = next((i for i, t in enumerate(search) if read(t, advice=advice and t != explicit)), None)
        if found is not None:
            more = 0
            for t in allowed[allowed.index(search[found]) + 1 :][:ALT_READS]:
                more += read(t, advice=True)
                if more == 2:
                    break
        if explicit:
            read(explicit)
        order = sorted(checks, key=allowed.index)  # rank order: a refusal names the best-ranked read first
        if not explicit and found is None and not (deployed in checks and checks[deployed]["ok"]):
            e = preflight.quota_error([checks[t] for t in instances.shortlist(order)])
            if len(search) < len(allowed):
                e.fix += (
                    f"; plan read only the best-ranked types' quotas ({len(search)} of {len(allowed)}): set "
                    "instance_type in gpubox.toml (or pass --instance-type) to name another with quota "
                    "left"
                )
            raise e
        instance = preflight.choose(order, checks, explicit, deployed)
        alternatives = [t for t in order if checks[t]["ok"] and t != instance][:2]
        not_enabled = next((t for t in ranked[: ranked.index(instance)] if t not in allowed), None)
        no_quota = next((t for t in order[: order.index(instance)] if not checks[t]["ok"]), None)
        return Walk(instance, checks, allowed, alternatives, not_enabled, no_quota)


MAX_FALLBACKS = 2  # instance pools: the planned type, then up to this many (SageMaker takes 5)


def same_host(a: instances.Instance, b: instances.Instance) -> bool:
    """Whether `b` runs what was planned for `a` unchanged (pure): the same GPU model and count (so the same engine
    layout and copies an instance), the same arch, and at least `a`'s vCPUs and memory (so `a`'s IC reservation
    fits)."""
    return bool(
        a.gpu
        and b.gpu
        and (a.gpu["model"], a.gpu["count"], a.arch) == (b.gpu["model"], b.gpu["count"], b.arch)
        and b.vcpu >= a.vcpu
        and b.memory_gib >= a.memory_gib
    )


def pool_fallbacks(
    instance: str,
    ranked: Sequence[str],
    *,
    rates: Mapping[str, float],
    quota_of: Callable[[str], dict],
    ami_of: Callable[[str], str | None],
    catalog: Mapping[str, instances.Instance] | None = None,
) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """The instance pools' fallbacks after `instance` (spike 2026-11-17), pure but for the callables: the types the
    walk ranked (offered, served, fit, the stack allows) on the same host shape (same_host) with the same AMI, the
    cheapest first, up to MAX_FALLBACKS with quota. Returns them and the ones whose quota has no room, each with its
    quota check: plan lists the first's checks and names the second. A failed quota read leaves a type out quietly,
    as an alternative's does. A CPU type has none."""
    catalog = catalog or instances.load()
    ami = ami_of(instance)
    same = sorted(
        (t for t in ranked if t != instance and same_host(catalog[instance], catalog[t]) and ami_of(t) == ami),
        key=lambda t: (rates[t], t),
    )
    kept: list[tuple[str, dict]] = []
    short: list[tuple[str, dict]] = []
    for t in same:
        if len(kept) == MAX_FALLBACKS:
            break
        try:
            check = quota_of(t)
        except (ClientError, BotoCoreError):
            continue
        if check["ok"]:
            kept.append((t, check))
        else:
            short.append((t, check))
    return kept, short


def pools_price(instance: str, fallbacks: Sequence[str], region: str) -> dict:
    """The plan's rate (pure): the type's; with instance pools the most expensive pool's, since any may run (so the
    cost line and the receipt stay upper bounds), and every pool's rate by priority in `parts`."""
    if not fallbacks:
        return instances.price(instance, region)
    rates, types = instances.rates(region), [instance, *fallbacks]
    top = max(types, key=lambda t: rates[t])
    price = instances.price(top, region)
    return {
        **price,
        "source": f"{price['source']} of {top}, the most expensive of {len(types)} instance pools",
        "parts": "instance pools by priority, the next when one has no capacity: "
        + ", ".join(f"{t} ${rates[t]}/h" for t in types),
    }


def engine_error(
    cfg: AppConfig, sel: selecting.Selection, meta, files: RepoFiles, size: int, accept: bool, region: str, t: str
) -> GpuboxError | None:
    """Why `sel`'s engine can't serve the deployment on `t` (plan's own select, run for that type, then the image's
    hardware rules: images.for_instance), or None. A blank app (no `meta`) runs its own code on either accelerator,
    and an own image is the user's: before plan reads it, only its host is known (an x86 one; own_image.engine_for
    checks the rest)."""
    if sel.engine == "image":
        return images.arch_problem("your image", instances.load()[t])
    if meta is not None:
        try:
            other = select_engine(replace(cfg, instance_type=t), meta, files, size, accept, region)
        except GpuboxError as e:
            return GpuboxError(e.cls, e.code, f"{sel.engine} can't serve it on {t}: {e.cause}", e.fix)
        if other.engine != sel.engine:
            return GpuboxError(
                "preflight",
                "instance-not-allowed",
                f"on {t} it would be served by {other.engine}, not {sel.engine}",
                "set instance_type in gpubox.toml (or pass --instance-type) to another type",
            )
    try:
        images.for_instance(t, sel.engine)
    except GpuboxError as e:
        return e
    return None


def stack_keeps(stack: Stack, instance_type: str) -> bool:
    """Whether the stack's AllowedInstanceTypes allows the type (allowed_by_stack's predicate, pure)."""
    with suppress(GpuboxError):
        return bool(allowed_by_stack(stack, [instance_type]))
    return False


def graviton_off(
    cfg: AppConfig,
    sel: selecting.Selection,
    meta,
    p: DeployPrepared,
    region: str,
    stack: Stack,
    deployed: str | None = None,
) -> bool:
    """Whether plan selects again with graviton=False and walks the GPU types, where goal cost picked Graviton with no
    type named (decision C): the deployment is deployed on a GPU type (`deployed`: DeployedRecord.facts', the walk's own),
    which keeps its accelerator and the walk its type; or the stack's AllowedInstanceTypes keeps no Graviton type that
    holds the model, and graviton_types' type is a "recommended, not enabled" row. The ledger's plan and the stack's
    list decide, never a quota, so it is deterministic; approve's re-render names the GPU type."""
    if sel.engine != "vllm" or sel.accelerator != "cpu" or cfg.instance_type:
        return False
    row = instances.load().get(deployed or "")
    return (row is not None and row.gpu is not None) or not selecting.cpu_llm_type(
        sel.task, meta, p.files, dict(cfg.engine_args), p.size, region, allowed=lambda t: stack_keeps(stack, t)
    )


def graviton_types(
    cfg: AppConfig,
    sel: selecting.Selection,
    meta,
    p: DeployPrepared,
    region: str,
    stack: Stack,
    engine_check: Callable[[str], GpuboxError | None],
) -> tuple[str, str]:
    """Decision C for a vLLM selection: (the cheapest Graviton type that holds the model, under select's cap
    (select.cpu_llm_type), and that plan's select serves it on (`engine_check`, past a cheaper one it refuses); the
    cheapest of those the stack allows), each "" when none (any other task: cpu_llm_type's text generation is vLLM's
    alone)."""

    def cheapest(allowed: Callable[[str], bool]) -> str:
        return selecting.cpu_llm_type(
            sel.task,
            meta,
            p.files,
            dict(cfg.engine_args),
            p.size,
            region,
            allowed=lambda t: allowed(t) and engine_check(t) is None,
        )

    return cheapest(lambda _t: True), cheapest(lambda t: stack_keeps(stack, t))


def graviton_fix(sel: selecting.Selection, allowed: str) -> str:
    """What a GPU quota refusal of vLLM adds for a small chat model (decision C): graviton_types' type the stack
    allows, never a switch to it; else ""."""
    return f"; {selecting.GRAVITON_FIX.format(allowed)}" if allowed and sel.accelerator == "gpu" else ""


def recommender_types(
    ranked: list[str],
    *,
    region: str,
    stack: Stack,
    goal: str,
    accelerator: str,
    engine: str,
    engine_check: Callable[[str], GpuboxError | None],
    fit_check: Callable[[str], GpuboxError | None],
) -> list[str]:
    """The types the recommender ranks in plan (pure but for the checks): the walk's `ranked` and, for an engine it
    ranks (not RANKLESS), the other accelerator's types that serve the deployment, hold it and the stack allows
    (InstanceWalk.ranked, refusing nothing: a cheaper CPU type for a named GPU one is the recommender's saving), the goal's
    accelerator first, then $/h (recommend.order)."""
    other: list[str] = []
    with suppress(GpuboxError):  # advice: none of them serves it, holds it or is allowed
        if engine not in RANKLESS:
            types = instances.of_accelerator("cpu" if accelerator == "gpu" else "gpu")
            other = allowed_by_stack(stack, InstanceWalk(types, region, engine_check, fit_check).ranked())
    rates, rows = instances.rates(region), instances.load()
    return sorted(
        [*ranked, *other],
        key=lambda t: recommend.order(goal, accelerator, "gpu" if rows[t].gpu else "cpu", rates[t]),
    )


def row_quotas(
    value_of: Callable[[str], float],
    region: str,
    used: Mapping[str, int],
    needed: int,
    *,
    known: Mapping[str, dict],
    engine: str,
    order: Sequence[str] | None = None,
) -> dict[str, dict]:
    """One quota check per recommender row type, read lazily in `order` (plan's: recommender_types; else the
    catalog's), in quota_check's shape, until 3 pass (the pick and 2 more rows), ROW_READS types at most, and every
    check in `known`, so the planned type's row never reads "unknown" past ROW_READS:
    plan and every re-render of it (approve, the ui, the apply) feed the recommender the same set and the pick depends
    on AWS state alone. `value_of(type)`: the type's endpoint-usage quota (Service Quotas, read-only); `known`: the
    checks plan already made for its candidates, reused rather than read again. The recommendation is advice: a read
    that fails for a type plan isn't deploying (denied, throttled, a network error) leaves that type out, so its row
    reads "unknown", and never fails the plan; a quota never raised reads AWS's default 0 (quota_value). An engine the
    recommender doesn't rank (RANKLESS) makes no extra read."""
    if engine in RANKLESS:
        return {}
    out = {}
    for t in list(instances.load() if order is None else order)[:ROW_READS]:
        if sum(c["ok"] for c in out.values()) == 3:
            break
        if t in known:
            out[t] = dict(known[t])
            continue
        try:
            out[t] = preflight.quota_check(t, region, value_of(t), used.get(t, 0), needed=needed)
        except (ClientError, BotoCoreError):
            continue
    return out | {t: dict(c) for t, c in known.items() if t not in out}


# Two questions used to share one answer. RANKLESS is "do not walk the other accelerator's types for this engine":
# a vLLM deployment stays on GPUs, so costing CPU types for it would spend checks on rows nobody wants. UNRANKED is
# "this engine gets no rows at all", which holds for an own image (nothing says what it holds) and for SGLang (its
# sizing is a job's, not a copy's). vLLM sat in both, so `gpubox recommend` answered the commonest first-day
# question -- "what will this cost?" -- with an empty list for the flagship case, and pointed at `gpubox plan`,
# which needs credentials and the account stack that a first-time user does not have yet (cold-start trial,
# 2026-11-19). The fit rule for vLLM was already here (copy_fit's family="vllm", the same instances.fit that plan
# uses), so the rows cost no new machinery: ml.g6.xlarge $1.1267/h for a 0.6B model, ml.g7e.2xlarge for a 32B one.
RANKLESS = frozenset({"vllm", "image", "sglang"})
UNRANKED = frozenset({"image", "sglang"})


SGLANG_NOTE = "an sglang deployment's sizing is plan's own (gpubox plan); the recommender ranks non-generative tasks"


IMAGE_NOTE = "your own image: nothing says what it holds, so no instance fit can be ranked"


def recommended_rows(
    cfg: AppConfig,
    sel: selecting.Selection,
    files: RepoFiles,
    size: int,
    cpu_size: int,
    *,
    region: str,
    meta=None,
    accept: bool = True,
    quotas: dict[str, dict] | None = None,
    types: Sequence[str] | None = None,
) -> tuple[list[recommend.Row], str]:
    """The recommender's rows for this deployment (Task 19; recommend.rank, no AWS call) and, when no row can be the
    pick, why. The first row is the pick only if it is feasible: its type serves the engine (plan's own select, run
    for that type: a TEI head that only loads on CPU stays there), holds the model (`size` of staged bytes, `cpu_size`
    of float32, over the GPUs gpubox.toml's `gpus` reserves: copy_fit, plan's own check), and has quota (`quotas`: the checks plan read, by type; None, as in gpubox recommend, reads none, so
    every quota is "unknown"). `types`: plan's recommender_types (None: recommend.rank's, instances.picks()). A vLLM
    deployment is ranked like any other, on GPU types only (RANKLESS), because a price before the account exists is
    what a first-time user asks for first; its rows carry `fit_evidence` "estimate", and plan still decides. No rows
    for the engines in UNRANKED: an own image (nothing says what it holds) and SGLang (a job's sizing, not a
    copy's)."""
    if sel.engine in UNRANKED:
        return [], SGLANG_NOTE if sel.engine == "sglang" else IMAGE_NOTE
    float32 = gpu_float32(sel, files)

    def engine_problem(t: str) -> str:
        e = engine_error(cfg, sel, meta, files, size, accept, region, t)
        return e.cause if e else ""

    rows = recommend.rank(
        goal=cfg.goal,
        region=region,
        accelerator_hint=sel.accelerator,
        run_bytes_of=lambda t: instances.run_bytes(t, size, cpu_size, gpu_float32=float32),
        measured=recommend.MEASURED,
        engine=sel.engine,
        engine_problem=engine_problem,
        quota_of=quotas.get if quotas is not None else None,
        types=types,
        fit_of=partial(copy_fit, size=size, cpu_size=cpu_size, gpu_float32=float32, family=sel.engine, gpus=cfg.gpus),
    )
    return rows, "" if rows and rows[0].feasible else recommend.pick_note(rows)


def substituted_region(asked: str, priced: str) -> str:
    """The note for rows priced in another region (pure): which region they came from, and what confirms them.

    gpubox ships rates for a few regions and reads the rest from the Price List, which needs credentials. Refusing
    here left a first-time user anywhere else with no price at all and a fix that pointed back at a command they
    could not run, so these rows are an estimate from the reference region, labelled as one."""
    return (
        f"gpubox has no {asked} rates on this machine, so every rate, fit and type below is {priced}'s: "
        f"the real {asked} rates and the types it offers come from `gpubox plan` once the account is set up, and "
        f"they differ by region"
    )


def recommend_for(cfg: AppConfig, detection, region: str) -> tuple[list[recommend.Row], str]:
    """`gpubox recommend`: the rows for gpubox.toml's deployment, and a note when there is no pick. The same inputs
    plan ranks with (sized_selection and staged_files, as prepare uses them), read from the Hub when there is a model
    and from nothing when there is not (a blank app: its fit is unknown). It applies nothing, so a quality risk in
    [engine_args] is plan's to gate (accept). No AWS call."""
    if cfg.image:
        return [], IMAGE_NOTE
    if cfg.model and detection is not None:
        meta, files = detection.meta, detection.files
        sel, _ = sized_selection(cfg, meta, files, True, region)
        size = sum(n for _, n in staged_files(cfg, meta, sel))
        cpu_size = sizing.cpu_bytes(dict(meta.dtypes), files.config, size)
        return recommended_rows(cfg, sel, files, size, cpu_size, region=region, meta=meta)
    return recommended_rows(cfg, blank_selection(cfg), RepoFiles.EMPTY, 0, 0, region=region)
