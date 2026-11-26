"""The warnings a SageMaker deploy plan carries (plan_warnings and the *_warning checks it collects)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import config, instances, state
from gpubox.contracts import engine_args as knobs, select as selecting, sizing
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import Ledger
from gpubox.serve_runtime import routes
from gpubox.serve_runtime.contract import Contract
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import (
    engine_env,
    own_image,
    render,
)
from gpubox.targets.sagemaker.aws import (
    LOGS_MIN_VERSION,
    Stack,
    version_tuple,
)

if TYPE_CHECKING:
    from collections.abc import Callable

from gpubox.targets.sagemaker.instance_walk import admin_step, allowed_by_stack
from gpubox.targets.sagemaker.update import ZERO_COPIES, carried, cold_start_min, down_minutes

if TYPE_CHECKING:
    from gpubox.engines.planners import EngineRender


CORES_FOR_VLLM = 3  # physical cores vLLM 0.31.1 wants for one GPU: API server, engine core, worker (perf study 3.2)


# Spike V's aggregate decode at 8 streams on ml.g6.xlarge, tokens/s, by reserved vCPU (docs/spikes/te/v.json a, a2):
# the reservation didn't change it. The penalty of g6.xlarge's 2 physical cores against g6.2xlarge's 4 isn't measured.
V_DECODE = {1: 1000, 3: 990}  # spike V's 1017.5 and 989.3 tok/s, rounded DOWN to 10 tok/s (human, 2026-11-23)


# R67 (spike R, docs/spikes/te/r.json): a Ray copy's /ping is healthy about 85 s before its app has loaded, at the IC's
# start and at every wake alike (1 of 24 calls got a 424 at IC start). Structural, so on for every Ray deployment. It
# names the still-starting answer (invoke.errors.STILL_STARTING, Task 14): the two 424s spike R2 recorded (r2.
# start_errors and, with RAYSERVE_BACKEND_TIMEOUT=58, r2.backend_58.start_errors), and the `timeout` gpubox reports.
COPY_START_ERRORS = {
    "code": "copy-start-errors",
    "message": "a Ray copy answers SageMaker's health check about 85 s before its app has loaded, so a request that "
    "reaches it while it starts (after a deploy, a zero-downtime update too: SageMaker moves the calls to the new copy "
    "once it passes that check, and at every wake from zero) can wait and then get the still-starting answer after "
    "about 60 s: InvokeEndpoint's 424 ModelError (SageMaker's container timeout, or the Ray adapter's 504 "
    '{"error": "Request timeout"}), which gpubox invoke and gpubox ui\'s /r/ report as timeout (504, "it is still '
    'loading"): retry it',
}


def not_enabled_warning(
    instance_type: str, pick: str, region: str, check: dict | None = None, stack: Stack | None = None
) -> dict:
    """A "recommended, not enabled" row: a type that holds the model and ranks above the pick, which the stack's
    AllowedInstanceTypes leaves out (walk's `not_enabled`) or, given its quota `check`, whose quota has no room
    (walk's `no_quota`); plan never deploys it."""
    rates = instances.rates(region)
    usd, code = rates[instance_type], instances.load()[instance_type].quota_code
    cost = (
        f"costs ${rates[pick] - usd:.2f}/h less than {pick}"
        if usd < rates[pick]  # trial 3: say how much
        else f"costs the same as {pick}"
        if usd == rates[pick]
        else f"costs ${usd - rates[pick]:.4f}/h more than {pick}, for a copy that meets the goal's KV target"
    )
    step = (
        admin_step([instance_type], stack)
        if check is None
        else (
            f"{instance_type} only once AWS raises {code} to at least {check['raise_to']} (approval can take days): "
            f"{check['request_url']}"
        )
    )
    return {
        "code": "instance-not-enabled",
        "message": f"Recommended, not enabled: {instance_type} (${usd}/h, quota: {code}): it holds the model and "
        f"{cost}, which this plan deploys; {step}",
        "recommended_not_enabled": {"type": instance_type, "usd_per_hour": usd, "quota_code": code},
    }


def pool_quota_warning(instance: str, short: list[tuple[str, dict]]) -> dict:
    """`instance-pool-no-quota`: types that would be instance pool fallbacks for `instance` (same GPU host) but whose
    endpoint quota has no room, so the plan leaves them out (each type needs its own quota)."""
    names = ", ".join(t for t, _ in short)
    steps = "; ".join(
        f"{t}: raise {c['quota_code']} to at least {c['raise_to']} at {c['request_url']}" for t, c in short
    )
    return {
        "code": "instance-pool-no-quota",
        "message": f"{names} would be a fallback if {instance} has no capacity (the same GPU), but its quota has no "
        f"room, so this plan leaves it out; to add it, ask AWS ({steps}) and plan again",
    }


def ami_warnings(e: images.Engine, instance: str) -> list[dict]:
    """`ami-untested`, where the image runs on another AMI than its own (images.ami_for: Ray CUDA on p6, g7, g7e)."""
    ami, own = images.ami_for(e, instance)
    if own:
        return []
    return [
        {
            "code": "ami-untested",
            "message": f"{e.key} runs on {ami} on {instance}, since AWS doesn't list {e.ami} "
            f"for {images.instance_family(instance)}: gpubox hasn't run {e.key} on {ami} (untested; a newer driver "
            "runs CUDA 12 code)",
        }
    ]


def not_run_warnings(e: images.Engine, instance: str) -> list[dict]:
    """`engine-not-run`, where the row's `tested` lacks the engine (an own image has none to test)."""
    if e.family == "image" or e.key in instances.load()[instance].tested:
        return []
    family = images.instance_family(instance)
    return [
        {
            "code": "engine-not-run",
            "message": f"gpubox has not run {e.key} on {family}; inference components are untested there",
        }
    ]


def _direct(c: Contract) -> list[str]:
    return [r.path for r in c.routes if not r.proxy_only]


def contract_warning(dep: str, new: Contract) -> dict | None:
    """A change of engine or routes against what is deployed (Review Focus 5): contract_change against the last
    approved plan's contract; none when nothing is deployed."""
    old = DeployedRecord(dep).facts().get("contract")
    return contract_change(Contract.from_dict(old), new) if old else None


def contract_change(before: Contract, new: Contract) -> dict | None:
    """The contract-change warning from `before` (deployed) to `new` (pure): clients of a lost route break. A route
    InvokeEndpoint loses that gpubox ui's /r/ still serves, translated (D1), is named so."""
    lost = [p for p in _direct(before) if p not in _direct(new)]
    added = [p for p in _direct(new) if p not in _direct(before)]
    if before.engine == new.engine and not lost and not added:
        return None
    translated = [p for p in lost if (spec := new.route(p)) is not None and spec.proxy_only]
    parts = [f"engine {shown(before.engine)} to {new.engine}"] if before.engine != new.engine else []
    if lost:
        kept = f" (gpubox ui's /r/ still serves {', '.join(translated)}, translated)" if translated else ""
        parts.append(f"routes lost: {', '.join(shown(p) for p in lost)}{kept}")
    parts += [f"routes added: {', '.join(added)}"] if added else []
    return {"code": "contract-change", "message": "the API changes for clients of this deployment: " + "; ".join(parts)}


def rolling_warning(u: dict, accelerator: str, family: str = "") -> dict:  # u["instance"]: the type, for the label
    """Task 17A, spike K: an update in place keeps serving. At one copy calls move in one step (no bake, no time when
    both answer); at 2 or more, a copy at a time after a 2 min bake. The surge instance's cost (an estimate), what
    happens when the new version can't start, and gpubox's rollback after a failed smoke."""
    per = u.get("per_instance", 1)
    unit, ones = ("copy", "copies") if per == 1 else ("instance", "instances")
    batches = (
        (
            f"; at 2 or more {ones} it replaces "
            + ("one copy" if per == 1 else "up to one instance's copies")
            + " at a time, each after a 2 min bake, and both versions answer calls meanwhile"
        )
        if u["max_copies"] > per
        else ""
    )
    longer = (
        f" At 2 or more {ones} the second instance stays up for every batch, so longer than that." if batches else ""
    )
    start = "the new version on a second" if per == 1 else "the new version's copies on a second"
    move = (
        "while the current one serves, then moves every call to it"
        if per == 1
        else "while the current ones serve, then moves every call to them"
    )
    return {
        "code": "update-rolling",
        "message": f"this update keeps the deployment serving while a copy runs: at one {unit} SageMaker starts "
        f"{start} {u['instance']} {move} in one step "
        f"once it passes the health check, so the two never answer side by side{batches}. The second instance bills "
        f"about {u['extra_min']} min (about ${u['extra_usd']}, an estimate: one update measured once, on TEI at one "
        f"copy), or up to about {u['fail_min']} min (about ${u['fail_usd']}) when the new version can't start: "
        f"SageMaker waits out its startup timeouts, then keeps the current version serving.{longer} If gpubox's smoke "
        "fails after the switch, gpubox rolls back the same way (the plan's second inference-component update, sent "
        f"only then), and the new version answers calls until then (the smoke's wait, then about "
        f"{cold_start_min(family, accelerator)} min{carried(u['instance'], accelerator)}). About 10 min after the update SageMaker releases the second instance, and "
        "a plan made while it does waits for it (busy)",
    }


def update_warning(
    reqs: list[dict], family: str, accelerator: str, update: dict | None = None, instance: str | None = None
) -> dict | None:
    """R11, D3: a plan that recreates the live IC (its delete is among the requests) takes the deployment down for one
    IC start, and a failed start doesn't roll back (one instance; quota 1 on g6). Task 17A: an update in place keeps
    serving (rolling_warning); a recreate says why one doesn't apply, and at 0 copies that nothing serving goes down
    (ZERO_COPIES). `update` (update_facts) None gives the words from before this task."""
    if any(r["kind"] == "endpoint" and r["action"] == "delete" for r in reqs):  # d1: render._reconcile's replace
        return {
            "code": "update-downtime",
            "message": "this update replaces the endpoint (the instance type or endpoint settings changed): gpubox "
            "deletes the inference component, its scaling and the endpoint, then makes them again, so the deployment "
            f"is down for about {cold_start_min(family, accelerator)} min{carried(instance, accelerator)} plus the time the old endpoint takes to go, and if "
            "the new one fails to start nothing serves until you fix it and deploy again (no rollback); later updates "
            "on the new endpoint go as the update line says",
        }
    rolled = any(r.get("api") == render.ROLL_API and not r.get("step") for r in reqs)
    if update is not None and update.get("mode") == "rolling" and rolled:
        return rolling_warning(update, accelerator, family)
    if not any(r["kind"] == "inference-component" and r["action"] == "delete" for r in reqs):
        return None
    if update is not None and update.get("reason") == "zero-copies":
        return {
            "code": "update-downtime",
            "message": ZERO_COPIES.format(minutes=down_minutes(family, accelerator, instance)),
        }
    why = f"; zero-downtime updates don't apply here: {update['why']}" if update and update.get("reason") else ""
    return {
        "code": "update-downtime",
        "message": f"this update recreates the inference component: the deployment is down for about "
        f"{down_minutes(family, accelerator, instance)} while the new one starts, and if it fails to start nothing serves until "
        f"you fix it and deploy again (no rollback){why}",
    }


def cores_suggestion(instance: str, region: str) -> str | None:
    """D4: the cheapest catalog type `region` offers with the same GPU model as `instance` and CORES_FOR_VLLM or more
    physical cores (pure)."""
    rows, rates = instances.load(), instances.rates(region)
    model = (rows[instance].gpu or {}).get("model")
    return next(
        (
            t
            for t in sorted(rates, key=lambda t: rates[t])
            if t in rows
            and rows[t].gpu
            and (rows[t].gpu or {}).get("model") == model
            and rows[t].cores >= CORES_FOR_VLLM
        ),
        None,
    )


def cores_warning(
    instance: str, family: str, cores_reserved: int, *, region: str, stack: Stack, quota_of: Callable[[str], dict]
) -> dict | None:
    """D4: vLLM on a type with fewer physical cores than it wants for one GPU (the row's `cores`), with the cheapest
    catalog type that has enough suggested: enabled when the stack allows it and its quota has room (one lazy read,
    `quota_of`: plan and approve read the same one), else "recommended, not enabled" with what it needs. What is
    measured of the penalty is said, and that it isn't measured on the suggestion."""
    cores = instances.load()[instance].cores
    if family != "vllm" or cores >= CORES_FOR_VLLM:
        return None
    t = cores_suggestion(instance, region)
    measured = (
        f"spike V measured {V_DECODE[1]} and {V_DECODE[3]} tokens/s at 8 streams with 1 and 3 reserved vCPU "
        f"on ml.g6.xlarge; the penalty isn't measured on {t}"
    )
    out = {
        "code": "vllm-cpu-cores",
        "message": f"vLLM wants {CORES_FOR_VLLM} physical cores for one GPU; {instance} has {cores} and this copy "
        f"reserves {cores_reserved} vCPU: throughput and latency may be lower than the GPU allows ({measured})",
    }
    if t is None:
        return out
    usd, code = instances.rates(region)[t], instances.load()[t].quota_code
    known = f"{t} (${usd}/h, quota: {code})"
    try:
        allowed_by_stack(stack, [t])
    except GpuboxError:
        out["message"] += f". Recommended, not enabled: {known}; {admin_step([t], stack)}"
        return out | {"recommended_not_enabled": {"type": t, "usd_per_hour": usd, "quota_code": code}}
    try:
        check = quota_of(t)
    except (ClientError, BotoCoreError):  # advice: a failed read leaves it out, as the walk's alternatives do
        check = None
    if check and check["ok"]:
        return out | {
            "message": out["message"] + f". Available: {known} has the quota; set instance_type to {t}",
            "recommended": {"type": t, "usd_per_hour": usd, "quota_code": code},
        }
    why = (
        f"its quota has {check['available']} free and the copy needs {check['needed']}: raise it first"
        if check
        else "gpubox could not read its quota: check it before you name it"
    )
    out["message"] += f". Recommended, not enabled: {known}; {why}"
    return out | {"recommended_not_enabled": {"type": t, "usd_per_hour": usd, "quota_code": code}}


EP_RUN_ON = frozenset({"p4d"})  # the families a T2 has served expert parallel on (the p4d benchmark: EP 8 and EP 2)


def quality_risk(sel: selecting.Selection, engine_args: dict) -> tuple[str, ...]:
    """What the plan records as accepted unevaluated (quality_risk, hashed; R9's re-render accepts again when it isn't
    empty): the [engine_args] that change outputs, and what select accepted against the repo (Task 10 review I1)."""
    risks = knobs.quality_risks(sel.engine, engine_args)
    return (*risks, *(r for r in sel.accepted_risks if r not in risks))


def tei_slow_warning(eng: EngineRender, accelerator: str) -> dict | None:
    """Final re-review SEL-RR-1: a TEI copy whose one maximum-length input outlasts QUEUE_S (engine_env.tei_input_s),
    where the CPU was forced (goal cost, a CPU instance type, a head only the CPU loads) or a GPU is that slow too:
    the per-input estimate, and the options. None for any other copy."""
    if eng.engine.family != "tei" or eng.input_s <= engine_env.QUEUE_S:
        return None
    gpu = 'set [scale] goal = "latency" or "throughput" (TEI on a GPU), or ' if accelerator == "cpu" else ""
    cap = engine_env.REPLY_CAP_S  # decided on the seconds it prints (and engine_doc's tei_input_s): consent-init-2
    where = (
        f"past SageMaker's {cap} s reply cap, so inputs that long time out"
        if round(eng.input_s) > cap
        else f"close to SageMaker's {cap} s reply cap, so inputs that long may time out"
    )
    return {
        "code": "tei-input-too-slow",
        "message": f"one input of {eng.input_tokens} tokens takes about "
        f"{round(eng.input_s)} s on this {accelerator.upper()} copy by gpubox's estimate, {where}; inputs of up "
        f"to about {eng.fit_tokens} tokens answer inside it. "
        f"For longer ones {gpu}set [engine_args] max_batch_tokens = {eng.fit_tokens} to cut inputs there "
        "(TEI's AUTO_TRUNCATE)",
    }


def billed_whole_warning(instance: str, eng: EngineRender, region: str) -> dict | None:
    """On a multi-GPU type: SageMaker bills the instance whole, and gpubox fills it with copies (render.per_instance),
    or an sglang copy with SGLang replicas, so only the GPUs no whole copy (or replica) can use sit idle and are billed
    too. None when every GPU is in use, or on a type with one GPU or none."""
    reserved = eng.reserved_gpus()
    if not reserved or reserved[1] <= 1:
        return None
    n, count = reserved
    k = count // n
    if eng.sglang:  # the copy reserves every GPU; its replicas use gpus x replicas of them
        n, k = eng.sglang.gpus, eng.sglang.replicas
    idle = count - k * n
    if not idle:
        return None
    usd = instances.price(instance, region)["usd"]
    unit, one = ("SGLang replicas", "SGLang uses") if eng.sglang else ("copies", "this copy reserves")
    what = (
        f"gpubox runs {k} {unit} on it, {n} GPUs each, and the other {idle} sit idle and are billed too"
        if k > 1
        else f"{one} {n} of its {count} GPUs, and the other {idle} sit idle and are billed too"
    )
    return {
        "code": "instance-billed-whole",
        "message": f"{instance} is billed whole, at ${usd}/h while {'it' if k > 1 else 'a copy'} runs: {what}",
    }


OPEN_WARNING = {  # the one runtime role's reach, whole: S3 (ReadArtifacts), ECR (Task 12's PullOwnImages), Logs
    "code": "network-open",
    "message": "network open: the container can reach the internet, and it holds gpubox-runtime's credentials, which "
    "read every gpubox app's weights, bundles and deps in the bucket, pull every gpubox/* image, and write to any "
    "SageMaker log group in the account, so it could forge lines in another deployment's logs (one runtime role). "
    "Leave network unset for no egress",
}


OPEN_FIX_V2 = "run gpubox init --upgrade: v 3 deployments are network isolated by default"  # a v 1 or v 2 file has no


# `network` key to leave unset (config: "need v = 3")


def open_warning(v: int) -> dict:
    """OPEN_WARNING with the fix the file's version can act on."""
    if v >= config.VERSION:
        return dict(OPEN_WARNING)
    return {
        **OPEN_WARNING,
        "message": OPEN_WARNING["message"].replace("Leave network unset for no egress", OPEN_FIX_V2),
    }


S3_STANDARD_GB_MONTH = 0.023  # shortcut: S3 Standard's first 50 TB in us-east-1 and us-west-2 (one rate, M2c Task 2); a region with another one moves it into instances.json


def staged_bytes(reqs: list[dict], action: str | None = None) -> int:
    """The Hub bytes of every weights request (the model's and each [weights.<name>]'s), but a release's; only
    `action`'s when given."""
    return sum(
        sum(r["request"].get("Sizes", {}).values())
        for r in reqs
        if r["kind"] == "weights" and r.get("action") != "delete" and action in {None, r.get("action")}
    )


def layout_copy_warning(reqs: list[dict]) -> dict | None:
    """Task 15: the one S3 prefix holds a server-side copy of the weights (weights/ stays the shared source), so they
    are stored twice while the prefix exists. Said at plan, with the GB and S3's rate; None with no model-dir or no
    weights."""
    if not any(r["kind"] == "model-dir" for r in reqs):
        return None
    total = staged_bytes(reqs)
    if not total:
        return None
    gb = total / 10**9
    return {
        "code": "layout-copy",
        "message": f"the weights are stored again under the model's own prefix ({gb:.1f} GB at S3's "
        f"${S3_STANDARD_GB_MONTH} per GB-month in us-east-1 and us-west-2), once for the code version you deploy; a redeploy "
        "removes the old code version's copy when no other deployment holds it, and down removes the current one "
        "(unless another deployment holds it)",
    }


def release_warning(reqs: list[dict]) -> dict | None:
    """The card's line for the plan's release requests (earlier model prefixes of this deployment): what the deploy
    removes after it serves, and that a prefix another deployment uses is kept. None without one."""
    n = sum(1 for r in reqs if r["kind"] == "model-dir" and r.get("step") == render.RELEASE_PREFIX)
    if not n:
        return None
    gb = staged_bytes(reqs) / 10**9
    size = f" (about {gb:.1f} GB each, if the model is unchanged)" if gb else ""
    return {
        "code": "release-prefix",
        "message": f"once it serves, this deploy removes the previous version's stored copy of the weights{size}: "
        f"{n} earlier model prefix(es) of this deployment, unless another deployment uses it",
    }


def routing_warning(reqs: list[dict]) -> dict | None:
    """The card's line when `[scale] routing = "prefix-aware"` cannot take effect: it picks which copy gets a request,
    so it needs at least two to pick from, and SageMaker does not refuse the endpoint below that -- every request
    simply goes to the one copy. A warning rather than a refusal for that reason, and it is the common case, since
    gpubox's default maximum is one copy. None when the strategy is another, or when max copies is already above 1."""
    strategy = next(
        (
            (r["request"].get("ProductionVariants") or [{}])[0].get("RoutingConfig", {}).get("RoutingStrategy")
            for r in reqs
            if isinstance(r, dict)
            and r.get("kind") == "endpoint-config"
            and r.get("action") != "delete"
            and isinstance(r.get("request"), dict)
        ),
        None,
    )
    if strategy != render.ROUTING[render.PREFIX_AWARE] or render.ScalingBounds.from_requests(reqs).max > 1:
        return None
    return {
        "code": "routing-needs-two-copies",
        "message": '`[scale] routing = "prefix-aware"` sends requests that start alike to the copy that already '
        "holds that prefix, so it needs at least two copies to choose between: with a maximum of one copy every "
        'request goes to that copy and the setting does nothing. Raise `[scale] max` (with `preset = "auto"` or '
        '"fixed") to use it',
    }


def idle_differs(dep: str, idle: str | None) -> dict | None:
    """gpubox.toml's idle setting against the one the ledger recorded as applied (a deploy's or an idle verb's, since
    M1b: its `min_copies` setting marks them), so a redeploy that changes the floor says so on the card."""
    settings = Ledger(state.ledger_path(dep)).replay().settings
    applied = settings.get("idle")
    if idle is None or applied is None or "min_copies" not in settings or applied == idle:
        return None
    return {
        "code": "idle-differs",
        "message": f"this deployment runs with idle = {applied} (as last applied); gpubox.toml says idle = {idle}, and "
        "this deploy applies it",
    }


def plan_warnings(
    dep: str,
    sel: selecting.Selection,
    eng: EngineRender,
    instance: str,
    reqs: list[dict],
    contract: Contract,
    engine_args: dict,
    *,
    region: str,
    goal: str,
    v: int = config.VERSION,
    image: own_image.Pinned | None = None,
    idle: str | None = None,
    update: dict | None = None,
) -> list[dict]:
    """The selection's warnings, vLLM's sizing notes and its KV shortfall against `goal`'s target (N7), the CPU-core,
    contract-change and update-downtime (or, Task 17A, `update`'s update-rolling) warnings, and the quality risks the
    plan accepts; for an own image its shared-role, keep-the-digest and contract-check ones."""
    out = [dict(w) for w in sel.warnings]
    if eng.size is not None:
        out += [{"code": "vllm-max-model-len", "message": n} for n in eng.size.notes]
    if eng.layout and not eng.layout.meets and eng.layout.per_gpu is not None:  # KV unknown: the length note says it
        held = math.floor(eng.layout.per_gpu * 10) / 10  # rounded down: 7.98 never reads as 8.0
        more = f", or set gpus = {eng.layout.full}, which keeps the full context" if eng.layout.full else ""
        out.append(
            {
                "code": "vllm-kv-under-target",
                "message": f"its KV cache holds {held:.1f} full "
                f"sequences a GPU, under goal {goal}'s {sizing.KV_SEQS[goal]}: a type with more GPU memory holds "
                f"more{more}",
            }
        )
    family = images.instance_family(instance)
    if eng.sglang and not eng.sglang.fits:
        how = (
            "streams the DiT from host memory layer by layer each step, which is much slower"
            if eng.sglang.streams
            else "keeps it in host memory and moves each component onto the GPUs as it runs, which is slower"
        )
        out.append(
            {
                "code": "sglang-offload",
                "message": f"the model (about {eng.sglang.total / 1e9:.1f} GB as stored) "
                f"doesn't fit the instance's GPUs; SGLang {how}; name a type with more GPU memory (instance_type) "
                "to keep it on the GPUs",
            }
        )
    if eng.layout and eng.layout.ep and family not in EP_RUN_ON:
        out.append(
            {
                "code": "vllm-ep-not-run",
                "message": f"expert parallel has not yet run on SageMaker on {family}: "
                "if the container fails to start, set `[engine_args] enable_expert_parallel = false` or `gpus` to "
                "a size that tensor parallel splits",
            }
        )
    gpu = instances.load()[instance].gpu is not None
    for w in (
        billed_whole_warning(instance, eng, region),
        contract_warning(dep, contract),
        update_warning(reqs, sel.engine, "gpu" if gpu else "cpu", update, instance),
    ):
        if w:
            out.append(w)
    if sel.engine == "ray":
        out.append(dict(COPY_START_ERRORS))
    copy = layout_copy_warning(reqs)
    if copy:
        out.append(copy)
    release = release_warning(reqs)
    if release:
        out.append(release)
    routing = routing_warning(reqs)
    if routing:
        out.append(routing)
    if not eng.isolated:
        out.append(open_warning(v))
    differs = idle_differs(dep, idle)
    if differs:
        out.append(differs)
    if image is not None:
        out += own_image.plan_warnings(image)
    slow = tei_slow_warning(eng, "gpu" if gpu else "cpu")
    if slow:
        out.append(slow)
    risks = quality_risk(sel, engine_args)
    if risks:
        out.append({"code": "quality-risk", "message": f"accepted unevaluated: {', '.join(shown(r) for r in risks)}"})
    return out


def route_warnings(custom_attributes: str | None) -> list[dict]:
    """The `route-separator` warning for attributes joined with ';', which AWS's vLLM image reads as part of the path."""
    if not routes.uses_semicolons(custom_attributes):
        return []
    return [
        {
            "code": "route-separator",
            "message": "the smoke request's custom attributes join attributes with ';'; gpubox writes ',' now, and AWS's "
            "vLLM image reads everything up to a ',' as the route: change ';' to ','",
        }
    ]


def logs_ok(stack: Stack) -> bool:
    """Whether the stack lets the operator make its own log groups and put their retention (pure, LOGS_MIN_VERSION)."""
    return (version_tuple(stack.version) or (0, 0, 0)) >= LOGS_MIN_VERSION


def logs_warning(stack: Stack) -> dict:
    """[logs] on a stack before LOGS_MIN_VERSION (pure): SageMaker makes the groups, which then never expire."""
    need = f"{'.'.join(map(str, LOGS_MIN_VERSION))}-draft"
    return {
        "code": "logs-retention-needs-stack",
        "message": f"bootstrap {shown(stack.version)} can't make this "
        "deployment's log groups, so SageMaker makes them and they never expire ([logs] retention_days isn't put): "
        f"an admin updates the stack to {need} (gpubox bootstrap print --region {stack.region})",
    }
