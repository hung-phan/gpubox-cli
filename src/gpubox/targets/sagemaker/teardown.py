"""`gpubox down` for SageMaker (spec section 4, Teardown), driven by the ledger and run after consent only.

Order: first the wake path (the wake alarm and the wake policy), so nothing scales the IC up again (STOP_BILLING).
Then the IC and the endpoint, and only once they're gone the warm window's two scheduled actions, target tracking and
the scalable target: until then an idle copy still scales to zero and the window still ends a copy that traffic keeps
warm (M-11), so a `down` that stops early leaves no copy billing around the clock unless the deployment's own floor
keeps one (min copies 1 or more: idle off, warm, fixed, auto with min >= 1). A window action that fires
once the IC is gone scales nothing. Then the configs, the Models, the log groups (looked at again until they
stay gone: late log delivery can make one again), and last the S3 objects no
other gpubox-* Model still references. If the IC is Creating, DeleteInferenceComponent is refused (M0 (f)), so gpubox
deletes the endpoint directly, which takes the IC with it, and re-checks the IC until it's gone. An Updating IC (its
copies changing, or an update in place finishing) isn't taken along: SageMaker refuses DeleteEndpoint while it is
associated (T2 2026-10-17), so gpubox waits for it to settle and deletes it first (ic_step). Then a verify sweep, then
the receipt.

A training run (M1c, R16) is the same teardown with three more kinds: its jobs are stopped in the first phase (each
one's terminal status and billed seconds go in the ledger, for the receipt), then deleted after the Models, each with
its trial component and its streams in the shared training group. Its outputs (runs/<id>/) stay unless `down --purge`.
"""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.events import now_ts
from gpubox.ledger import RELEASED, Ledger, LedgerState
from gpubox.phases import BILLING_NOTE, FIX, Phases, hourly
from gpubox.ship import leases
from gpubox.targets.aws_session import scrub
from gpubox.targets.blobs import blob_request, delete_blob, down_blobs, other_models
from gpubox.targets.deployed import LedgerView
from gpubox.targets.sagemaker import names_lint, receipt, render
from gpubox.targets.sagemaker.apply import IC_DEADLINE_S, roll_wait_s
from gpubox.targets.sagemaker.idle import stopped
from gpubox.targets.sagemaker.resources import describe, is_gone
from gpubox.targets.sagemaker.writer import POLL_S, LedgeredWriter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from gpubox.targets.sagemaker.aws import OperatorAws

ORDER = (
    "alarm",
    "wake-policy",
    "inference-component",
    "endpoint",
    "scheduled-action",
    "guard-policy",
    "tt-policy",
    "scalable-target",
    "endpoint-config",
    "model",
    "training-job",  # a training run's (stopped in down-stop-billing), then what SageMaker made for each job
    "trial-component",
    "log-streams",
    "log-group",
    "bundle",
    "model-dir",  # before weights: its gpubox-weights/ are copies of weights/, which stays the shared source
    "dataset",  # a run's training data: nothing else reads it, so it goes with the model prefix
    "weights",
    "runs",  # a run's outputs, with --purge only (R16)
)
DERIVED = ("trial-component", "log-streams", "runs")  # down_requests makes them from the jobs; never a ledger record
RUNS_KEPT = "the run outputs: kept unless gpubox down --purge (S3 storage bills until then)"
STOP_BILLING = ("alarm", "wake-policy")  # down's first phase, the wake path: nothing can scale the IC up again
BILLABLE = ("endpoint", "inference-component", "alarm")
SAGEMAKER_LISTS = (
    ("model", "list_models", "Models", "ModelName"),
    ("endpoint-config", "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName"),
    ("endpoint", "list_endpoints", "Endpoints", "EndpointName"),
    ("inference-component", "list_inference_components", "InferenceComponents", "InferenceComponentName"),
)
# SageMaker's ML lineage entities. SageMaker makes an Action and a Context for each endpoint and IC and copies their
# gpubox:* tags (Task 9's T2 run). They're free, they outlive the endpoint, and gpubox neither made them nor may
# delete them, so the receipt sums them up in one warning instead of calling them foreign (the test reaper removes
# test apps' ones).
LINEAGE = ("action", "context")


# M0 (f): a Creating IC (a crash loop keeps it there) refuses DeleteInferenceComponent, and DeleteEndpoint is accepted
# and takes it along. An Updating one isn't taken along: SageMaker refuses DeleteEndpoint while any IC is associated
# ("Cannot delete endpoint with inference component associated", T2 2026-10-17: a down right after an auto scale-in to
# 0 copies, and one right after an update in place), so down waits for it to settle, then deletes it first.
# writer.STUCK_IC, the re-check's rule once an endpoint is gone, is both.
ENDPOINT_FIRST = ("Creating",)
SETTLE_FIRST = ("Updating",)


def ic_step(ic_status: str | None) -> str:
    """How down-delete takes an IC in this status (pure): "endpoint-first" (Creating: its endpoint's delete takes it),
    "settle" (Updating: wait until it isn't, then delete it before its endpoint), else "delete"."""
    if ic_status in ENDPOINT_FIRST:
        return "endpoint-first"
    return "settle" if ic_status in SETTLE_FIRST else "delete"


def settle_bound_s(described: dict) -> int:
    """How long down waits for an Updating IC (pure): apply's own wait for an update in place (roll_wait_s: the surge
    instance's launch, then the new copy's whole start), read from the IC's Describe.
    shortcut: an update with a rolling policy (2 or more copies) may run longer; read LastDeploymentConfig if one
    times out here."""
    return roll_wait_s({"request": {"Specification": described.get("Specification") or {}}})


def settle_ic(aws, name: str) -> None:
    """Wait while the IC is Updating, up to settle_bound_s; gone or any other status returns at once. Its delete then
    goes before its endpoint's, as any settled IC's does, and delete() still retries a busy refusal (a scale-in that
    starts meanwhile)."""
    t0 = time.monotonic()
    while (d := describe(aws, "inference-component", name)) is not None and ic_step(
        d["InferenceComponentStatus"]
    ) == "settle":
        if time.monotonic() - t0 > (bound := settle_bound_s(d)):
            raise GpuboxError(
                "teardown",
                "delete-timeout",
                f"the inference component was still Updating after {bound} s",
                FIX["teardown"],
            )
        time.sleep(POLL_S)


def slot(req: dict) -> str:
    """A request's place in ORDER: the wake policy goes with the alarm, target tracking waits for the IC."""
    if req["kind"] == "scaling-policy":
        name = req["name"] if isinstance(req["name"], str) else ""
        return "wake-policy" if name.endswith("-wake") else "guard-policy" if name.endswith("-guard") else "tt-policy"
    return req["kind"]


def left_billing(st: LedgerState, price) -> str:
    """What still bills when `down` stops early, for the failure's cause ("" once nothing billable is left). Names
    stay out: causes go to events, which the browser reads (spec 6)."""
    live = [(r.resource_kind, r.name) for r in st.live()]
    kinds = {k for k, _ in live}
    # down-stop-billing records each job once it has ended (job_bills): a live one with no record may still run. No
    # rate: `price` is the last plan's, which may be another type's than the job's
    if running := sum(1 for k, n in live if k == "training-job" and f"job:{n}" not in st.settings):
        return f". {running} training job(s) may still be running and billing: run gpubox down again to stop it"
    if not kinds & {"endpoint", "inference-component"}:
        return ""
    rate = hourly(price)
    end = st.hold_end()

    per = LedgerView(st).per_instance
    copy, held = ("copy", "min copies 1") if per == 1 else ("copies", f"min copies {per}")
    if "scalable-target" in kinds and st.holds() and end is not None:  # fix 6 review I2: its end is still to come
        return (
            f". {BILLING_NOTE} at {rate}, and a deploy's or start's hold keeps its {copy} ({held}) until "
            f"{now_ts(end)}, when its scheduled end sets min copies back and scale to zero can release the idle copy; "
            "run gpubox down again to finish"
        )
    if "scalable-target" in kinds and st.holds():  # a killed start's hold: target tracking can't go below 1 copy
        return (
            f". {BILLING_NOTE} at {rate}, and a start's hold may keep its {copy} ({held}), so scale to zero may not "
            "release it: it may bill around the clock until gpubox down finishes"
        )
    own = LedgerView(st).own_floors()  # F2's slots
    floor = 0 if stopped(st) else max([int(st.settings.get("min_copies", 0)), *own])  # a stop's cap keeps no copy up
    if "scalable-target" in kinds and floor >= 1:  # nothing lowers the floor before down's deletes
        return (
            f". {BILLING_NOTE} at {rate}, and its floor keeps a copy up (min copies {floor}), so it bills around the "
            "clock until gpubox down finishes"
        )
    if "scalable-target" in kinds and any(k == "scaling-policy" and n.endswith("-tt") for k, n in live):
        return (
            f". {BILLING_NOTE} at {rate} while its copy holds an instance, but scale to zero is still armed, so an "
            "idle copy and its instance are released (about 27 min, M0 (b)); run gpubox down again to finish"
        )
    return f". {BILLING_NOTE} at {rate}, and scale to zero isn't armed, so it bills until gpubox down finishes"


def with_billing(err: GpuboxError, ledger: Ledger, price) -> GpuboxError:
    """A `down` that stops early says in its cause what still bills, and whether scale to zero is still armed (its
    fix already says to run gpubox down again, so this goes in the cause, where still_billing's text would not fit)."""
    note = left_billing(ledger.replay(), price)
    if note and BILLING_NOTE not in err.cause:
        err.cause += note
    return err


def delete_entry(kind: str, name: str) -> dict:
    """render.delete_request, or an entry with no call for a record gpubox never writes: a resource kind this build
    never makes (a planted ledger's, or a newer build's), a kind or name that isn't a string (the ledger checks no
    types), or a blob kind (blobs are `blob` lines). The name lint refuses it (names_lint), so the plan stops with
    foreign-resource, never a KeyError or an AttributeError."""
    no_call = {"kind": kind, "name": name, "action": "delete", "api": "", "request": {}}
    if not isinstance(kind, str) or not isinstance(name, str) or kind in DERIVED:
        return no_call
    try:
        return render.delete_request(kind, name)
    except KeyError:
        return no_call


def down_requests(st: LedgerState, dep: str, *, purge: bool = False) -> list[dict]:
    """Everything the ledger says may still exist, in teardown order. Pure: `down --plan` needs no AWS call. Every
    live Model is in it, so the Models a redeploy kept (Task 3) go too. A kind or blob role this build doesn't know
    sorts last instead of crashing `down`; plan_down's name lint then refuses it. Each training job, deleted ones too
    (a resumed down finishes them), adds its trial component and its streams, which SageMaker made; `purge` adds a
    training run's outputs."""
    reqs = [delete_entry(r.resource_kind, r.name) for r in st.live()]
    if any(kind in {"endpoint", "inference-component"} for kind, _ in st.resources):
        # SageMaker made them: the endpoint's and each IC's, every [models] slot's included (part D)
        made = [(k, n) for k, n in st.resources if isinstance(n, str)]
        groups = (g for s in render.live_slots(dep, made) for g in render.ResourceNames.of(dep, s).log_groups)
        recorded = {r["name"] for r in reqs if r["kind"] == "log-group"}  # [logs]: the ones gpubox made are records
        reqs += [render.delete_request("log-group", g) for g in dict.fromkeys(groups) if g not in recorded]
    for job in [name for kind, name in st.resources if kind == "training-job" and isinstance(name, str)]:
        reqs += [
            render.delete_request("trial-component", job + render.TRIAL_SUFFIX),
            render.delete_request("log-streams", job),
        ]
    if purge and st.header is not None and st.header.get("target") == TargetName.SAGEMAKER_TRAINING:
        reqs.append(render.delete_request("runs", runs_name(st.header, dep)))
    seen: set[tuple[str, str]] = set()
    for b in st.blobs:
        if (b["bucket"], b["prefix"]) not in seen:
            seen.add((b["bucket"], b["prefix"]))
            reqs.append(blob_request(b.get("role", "weights"), b["bucket"], b["prefix"], dep))
    return sorted(reqs, key=lambda r: ORDER.index(slot(r)) if slot(r) in ORDER else len(ORDER))


def made_jobs(st: LedgerState) -> list[str]:
    """The ledger's training jobs, deleted ones too, oldest run first, less each one AWS never made: a refused
    CreateTrainingJob is `deleted` with no ARN (LedgeredWriter.create) and no job:<name> record of down, and bills nothing."""
    return [
        n
        for (kind, n), r in st.resources.items()
        if kind == "training-job" and (r.status != "deleted" or r.ref or f"job:{n}" in st.settings)
    ]


def job_bills(st: LedgerState) -> list[tuple[str, int | None, dict | str, int, int | None]]:
    """Each of the ledger's made training jobs (made_jobs), with what down recorded of it (its job:<name> setting,
    train.job_record), for receipt.training (pure): (job, billed seconds, its rate, its volume's GB, the seconds its
    volume existed). A job with no record (down found it gone), or a field gpubox never writes, is None or "unknown"
    there: unpriced, never dropped. A record from before the volume was recorded counts 30 GB, the least job_entry asks
    for, over its billed seconds."""
    out: list[tuple[str, int | None, dict | str, int, int | None]] = []
    for job in made_jobs(st):
        rec = st.settings.get(f"job:{job}")
        rec = rec if isinstance(rec, dict) else {}
        s, p, gb, t = rec.get("billable_s"), rec.get("price"), rec.get("volume_gb"), rec.get("training_s")
        rate = p if isinstance(p, dict) and isinstance(p.get("usd"), (int, float)) else "unknown"
        s = s if isinstance(s, int) else None
        out.append((job, s, rate, gb if isinstance(gb, int) else 30, t if isinstance(t, int) else s))
    return out


def runs_name(where: dict, dep: str) -> str:
    """A training run's outputs (`where`: the ledger header or the plan, with its account and region)."""
    return f"s3://gpubox-{where['account']}-{where['region']}/runs/{dep}/"


def superseded(
    blobs: list[dict], keep: set[str], dep: str, done: frozenset[str] | set[str] = frozenset(), role: str = "model-dir"
) -> list[dict]:
    """The delete requests (pure) for the ledger's model prefixes a redeploy no longer uses: every `model-dir` blob
    whose prefix isn't in `keep` (the deploy's current one) nor in `done` (LedgerState.released), each once. plan renders them into the deploy (`step`
    render.RELEASE_PREFIX, never N5's hold release), so they are hashed and on the card; the apply runs them after ready (run_release)."""
    seen: set[str] = set()
    out = []
    for b in blobs:
        if b.get("role") == role and b["prefix"] not in keep | done and b["prefix"] not in seen:
            seen.add(b["prefix"])
            out.append({**blob_request(role, b["bucket"], b["prefix"], dep), "step": render.RELEASE_PREFIX})
    return out


def plan_releases(st: LedgerState, keep_prefix: str, dep: str, account: str, region: str) -> list[dict]:
    """What plan renders into a deploy (the ledger read, the names lint, so a planted record fails the plan): the
    earlier model prefixes whose release hasn't completed."""
    gone = superseded(st.blobs, {keep_prefix}, dep, st.released())
    names_lint.check([{k: v for k, v in r.items() if k != "step"} for r in gone], dep, account=account, region=region)
    return gone


def record_release(ledger: Ledger, got: dict, reqs: list[dict]) -> None:
    """Record each request whose release completed (removed, or nothing there) in the ledger, so a later plan doesn't
    render it again. A prefix a holder kept, or that was left, is not recorded: the next plan renders it again."""
    kept = {k["name"] for k in got["kept"]} | {x["name"] for x in got["left"]}
    for r in reqs:
        if r["name"] not in kept:
            ledger.append("setting", key=RELEASED + r["request"]["Prefix"], value="done")


def release_requests(plan: dict) -> list[dict]:
    """The plan's own release requests, and nothing else (pure): what the apply may delete after ready."""
    return [
        r
        for r in plan["requests"]
        if r.get("step") == render.RELEASE_PREFIX and r["kind"] in {"model-dir", "weights"} and r["action"] == "delete"
    ]


def without_own(models: dict[str, set[str]], dep: str) -> dict[str, set[str]]:
    """Other deployments' Models only (pure): this deployment's own (`gpubox-<dep>-<8 hex>`, the old one a redeploy
    keeps among them) don't hold a prefix its new Model has replaced. Exact, so a deployment whose ID merely starts
    with this one's keeps its holds."""
    own = re.compile(rf"gpubox-{re.escape(dep)}-[0-9a-f]{{8}}")
    return {m: refs for m, refs in models.items() if not own.fullmatch(m)}


def run_release(plan: dict, sessions: list[Callable], *, holders: Callable | None = None) -> dict:
    """Run the plan's release requests after ready, and only those: the names lint first, then down's own holder rule
    (down_blobs: this deployment's lease, then kept while another deployment's lease or Model holds it), with the
    first session that works (the apply's, then the reconnect one, as arming does). Stale leases of other deployments
    are left for `down` and the reaper (they weren't rendered). Returns {"removed", "kept", "left"}: a prefix that
    couldn't be released is `left` with why, never silent."""
    reqs = release_requests(plan)
    out: dict = {"removed": [], "kept": [], "left": []}
    if not reqs:
        return out
    dep = plan["deployment"]
    find = holders or (lambda aws: without_own(other_models(aws), dep))
    try:
        names_lint.check(
            [{k: v for k, v in r.items() if k != "step"} for r in reqs],
            dep,
            account=plan["account"],
            region=plan["region"],
        )
    except GpuboxError as e:
        out["left"] = [{"name": r["name"], "why": scrub(e.cause)} for r in reqs]
        return out
    why = "no session to release it with"
    for session in sessions:
        try:
            aws = session()
            plain = [{k: v for k, v in r.items() if k != "step"} for r in reqs]
            out["removed"], out["kept"] = down_blobs(
                aws,
                dep,
                plain,
                find(aws),
                delete_stale=False,
                held_reason="a gpubox deployment leased it while this deploy released it",
            )
            return out
        except (GpuboxError, ClientError, BotoCoreError) as e:
            why = scrub(e.cause if isinstance(e, GpuboxError) else str(e))
    out["left"] = [{"name": r["name"], "why": why} for r in reqs]
    return out


def is_lineage(arn: str) -> bool:
    return ":sagemaker:" in arn and arn.split(":", 5)[5].partition("/")[0] in LINEAGE


def lineage_warning(count: int) -> dict:
    """One receipt warning for every lineage entity the sweep found: a count, no names or ARNs."""
    return {
        "code": "sagemaker-lineage",
        "count": count,
        "message": f"{count} SageMaker lineage entities (actions and contexts SageMaker made for the endpoint and "
        "its inference component) carry this deployment's tags: free AWS metadata, not billed; gpubox leaves them",
    }


def check_down_plan(plan: dict) -> None:
    """Teardown runs only a `down` plan whose every request is a delete (a deploy plan here would be a gpubox bug)."""
    if plan.get("command") != "down" or any(r.get("action") != "delete" for r in plan.get("requests", [])):
        raise GpuboxError(
            "preflight",
            "wrong-plan",
            f"teardown got a {plan.get('command')!r} plan, not a down plan of deletes",
            "this is a gpubox bug; report it, then run gpubox down to plan the teardown again",
        )


# T2 (2026-10-13): twice, the IC's log group was there again after `down` deleted it, with the IC and its endpoint
# gone (late log delivery makes it again). So once they're gone and deleted, the log groups are looked at again every
# poll; one that is back is deleted again; it ends once none has come back for LOG_QUIET_S, or at LOG_RECHECK_S. The
# sweep after it lists any still there as a leftover, so the receipt says so.
LOG_POLL_S, LOG_QUIET_S, LOG_RECHECK_S = 15, 60, 300


def quiet(now: float, started: float, last_back: float, *, quiet_s: float, deadline_s: float) -> bool:
    """Whether the log-group re-check is done (pure): nothing came back for quiet_s, or deadline_s has passed."""
    return now - last_back >= quiet_s or now - started >= deadline_s


def recheck_log_groups(
    aws,
    ledger: Ledger,
    groups: list[dict],
    *,
    poll_s: float = LOG_POLL_S,
    quiet_s: float = LOG_QUIET_S,
    deadline_s: float = LOG_RECHECK_S,
) -> int:
    """Look at the deleted log groups again until they stay gone (quiet); delete any that is back. Returns how many
    deletes it took again."""
    started = last_back = time.monotonic()
    again = 0
    while groups and not quiet(time.monotonic(), started, last_back, quiet_s=quiet_s, deadline_s=deadline_s):
        time.sleep(poll_s)
        for r in groups:
            if describe(aws, r["kind"], r["name"]) is not None and LedgeredWriter(aws, ledger).delete(r):
                again += 1
                last_back = time.monotonic()
    return again


def _arn_kind(arn: str) -> tuple[str | None, str]:
    if ":sagemaker:" in arn:
        kind, _, name = arn.split(":", 5)[5].partition("/")
        kind = "trial-component" if kind == "experiment-trial-component" else kind
        own = {"inference-component", "endpoint", "endpoint-config", "model", "training-job", "trial-component"}
        return (kind if kind in own else None), name
    if ":cloudwatch:" in arn and ":alarm:" in arn:
        return "alarm", arn.split(":alarm:", 1)[1]
    # audit 2026-11-17: the log groups gpubox makes are the one shape it creates outside SageMaker and CloudWatch
    # alarms, and CreateLogGroup returns no ARN, so the ledger records them without one. Unread, `kind` was None and
    # the sweep called a deployment's own just-deleted groups foreign whenever the tag index still listed them, which
    # is exactly the lag the sweep is written around. `describe` already knows this kind, so an unknown group still
    # goes through the Describe check instead of the blind branch.
    if ":logs:" in arn and ":log-group:" in arn:
        return "log-group", arn.split(":log-group:", 1)[1].removesuffix(":*")
    return None, arn


def unaccounted(
    mappings: Iterable[dict], known: set[tuple[str, str]], arns: set[str]
) -> list[tuple[str | None, str, str]]:
    """Tagged resources the ledger doesn't account for (pure), as (kind, name, ARN), from GetResources' mappings. The
    tag index lags a delete, so a ledger resource, or an ARN the ledger recorded (a scalable target's ARN names no
    resource), is never foreign; the sweep asks Describe about the rest."""
    out = []
    for m in mappings:
        kind, name = _arn_kind(m["ResourceARN"])
        if (kind, name) not in known and m["ResourceARN"] not in arns:
            out.append((kind, name, m["ResourceARN"]))
    return out


def same_deployment(dep: str, name: str) -> bool:
    """gpubox-<id> itself or gpubox-<id>-<suffix>: never another deployment whose ID starts the same way."""
    return name == f"gpubox-{dep}" or name.startswith(f"gpubox-{dep}-")


def sweep(aws, dep: str, reqs: list[dict], *, known_arns: Iterable[str] = ()) -> tuple[list[dict], list[dict]]:
    """Re-check every ledger resource with Describe, then look for anything else carrying this deployment's tag or
    names. Ledger resources still there are leftovers; other matches are only reported (gpubox never removes them).
    `known_arns` are the ARNs the ledger recorded."""
    known = {(r["kind"], r["name"]) for r in reqs}
    left = [
        {"kind": r["kind"], "name": r["name"]}
        for r in reqs
        if r["kind"] not in leases.BLOB_KINDS and describe(aws, r["kind"], r["name"]) is not None
    ]
    foreign: list[dict] = []
    lineage = 0
    pages = (
        aws.client("resourcegroupstaggingapi")
        .get_paginator("get_resources")
        .paginate(TagFilters=[{"Key": "gpubox:deployment", "Values": [dep]}])
    )
    for page in pages:
        for kind, name, arn in unaccounted(page["ResourceTagMappingList"], known, set(known_arns)):
            if is_lineage(arn):
                lineage += 1
            elif kind is None or describe(aws, kind, name) is not None:  # the tag index lags; Describe decides
                foreign.append({"code": "foreign-match", "message": arn})
    sm = aws.client("sagemaker")
    for kind, op, key, name_key in SAGEMAKER_LISTS:
        for page in sm.get_paginator(op).paginate(NameContains=f"gpubox-{dep}"):
            for item in page[key]:
                name = item[name_key]
                if same_deployment(dep, name) and (kind, name) not in known:
                    foreign.append({"code": "foreign-match", "message": f"{kind} {name}"})
    if lineage:
        foreign.append(lineage_warning(lineage))
    return left, foreign


def down(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The teardown. Any failure, Ctrl-C included, marks the deployment down-incomplete in the index, so `ls` and
    `status` never show a half-deleted deployment as running normally. The plan must be a down plan of exact deletes
    of this deployment's names (check_down_plan, names_lint): SageMakerTarget.teardown checks both before the role
    step, and they run here again so that no caller can skip them."""
    check_down_plan(plan)
    names_lint.check(plan["requests"], plan["deployment"], account=plan["account"], region=plan["region"])
    try:
        return _down(plan, emit, aws=aws)
    except BaseException:
        state.update_deployment(plan["deployment"], state="down-incomplete")
        raise


def existing_receipt(dep: str) -> dict | None:
    """The receipt of the `down` that removed the deployment (receipt.json), or None: down's and status's one reader."""
    try:
        rec = json.loads(state.receipt_path(dep).read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def delete_streams(aws, req: dict) -> bool:
    """Delete every stream of one training job (`req`: render's log-streams entry) in the shared training group;
    whether there was one. A missing group or stream is nothing to do.
    shortcut: a stream late log delivery makes again is a leftover the sweep reports; re-check them as
    recheck_log_groups does if T2 shows one."""
    logs, q = aws.client("logs"), req["request"]
    try:
        names = [
            s["logStreamName"]
            for page in logs.get_paginator("describe_log_streams").paginate(**q)
            for s in page["logStreams"]
        ]
    except ClientError as e:
        if is_gone(e):
            return False
        raise
    for name in names:
        try:
            logs.delete_log_stream(logGroupName=q["logGroupName"], logStreamName=name)
        except ClientError as e:
            if not is_gone(e):
                raise
    return bool(names)


def _down(plan: dict, emit, *, aws) -> dict:
    from gpubox.targets.sagemaker import train  # train imports this module

    dep, reqs = plan["deployment"], plan["requests"]
    ledger = Ledger(state.ledger_path(dep))
    ledger.append("plan", plan_hash=plan["plan_hash"], command="down", **LedgeredWriter(aws, ledger).session_record())
    state.atomic_write_json(state.plan_path(dep), plan)
    phases, removed, kept = Phases(emit), [], []
    # Any failure from here on says in its cause what still bills, and whether scale to zero is still armed.
    phases.on_failure = lambda err: with_billing(err, ledger, plan["price_per_hour"])

    def of(*slots: str) -> list[dict]:
        return [r for r in reqs if slot(r) in slots]

    def gone(r: dict, **kw) -> None:
        if LedgeredWriter(aws, ledger).delete(r, **kw):
            removed.append({"kind": r["kind"], "name": r["name"]})

    with phases.run("down-stop-billing") as out:
        # The wake path goes before the IC and the scalable target: nothing can scale the IC up again, and target
        # tracking can still scale it in (R374), unless a killed start's hold keeps it (left_billing says so if down
        # stops early).
        for r in of(*STOP_BILLING):
            gone(r)
        for r in of("training-job"):  # its record once it has ended (train.job_record): the receipt prices it
            d = train.stop_job(aws, r["name"], fix=FIX["teardown"])  # a job that doesn't stop: run gpubox down again
            if d is not None and d["TrainingJobStatus"] != "Deleting":  # a resumed down keeps what was recorded
                ledger.append("setting", key=f"job:{r['name']}", value=train.job_record(d, aws.region))
        out["deleted"] = len(removed)
    with phases.run("down-delete") as out:
        stopped, stuck = len(removed), False
        for r in of("inference-component"):
            d = describe(aws, r["kind"], r["name"])
            step = ic_step(d["InferenceComponentStatus"]) if d is not None else "delete"
            if step == "endpoint-first":
                stuck = True  # Creating (M0 (f)): the endpoint goes first and takes it
                continue
            if step == "settle":  # Updating: DeleteEndpoint refuses an associated IC (T2 2026-10-17)
                settle_ic(aws, r["name"])
            gone(r)
        for r in of("endpoint"):
            gone(r)
        if stuck:
            for r in of("inference-component"):
                gone(r, deadline_s=IC_DEADLINE_S, endpoint_gone=True)  # gone with the endpoint, or deleted once settled
        # The IC is gone now (delete() waited for "not found"): the window, which ended a copy that traffic kept warm
        # until here (M-11), then target tracking and the target. A killed start's hold goes with its target (the
        # ledger's fold records it released).
        for r in of("scheduled-action", "guard-policy", "tt-policy", "scalable-target"):
            gone(r)
        for r in of("endpoint-config", "model", "training-job", "trial-component", "log-group"):
            gone(r)
        for r in of("log-streams"):
            if delete_streams(aws, r):
                removed.append({"kind": r["kind"], "name": r["name"]})
        again = recheck_log_groups(aws, ledger, of("log-group"))  # the IC and its endpoint are gone by now
        gone_blobs, kept = down_blobs(aws, dep, of(*leases.BLOB_KINDS))
        removed += gone_blobs
        for r in of("runs"):  # --purge's (down_requests)
            if delete_blob(aws.client("s3"), r) == "deleted":
                removed.append({"kind": r["kind"], "name": r["name"]})
        outputs = runs_name(plan, dep)
        if (
            plan.get("target") == TargetName.SAGEMAKER_TRAINING
            and not of("runs")
            and describe(aws, "runs", outputs) is not None
        ):
            kept.append({"kind": "runs", "name": outputs, "reason": RUNS_KEPT})
        # this phase's own deletes, and how many log groups had to be deleted again
        out.update(deleted=len(removed) - stopped, kept=len(kept), stuck_ic=stuck, log_groups_again=again)
    with phases.run("down-sweep") as out:
        arns = {r["arn"] for r in ledger.records() if r.get("arn")}
        left, foreign = sweep(aws, dep, reqs, known_arns=arns)
        billable = [x for x in left if x["kind"] in BILLABLE]
        out.update(leftovers=len(left), billable=len(billable))
    rec = receipt.compute(
        dep,
        ledger.records(),
        plan["price_per_hour"],
        instance_type=plan.get("instance_type"),
        deleted=removed,
        kept=kept,
        leftovers=left,
        warnings=foreign,
    )
    if jobs := job_bills(ledger.replay()):
        rec |= receipt.training(jobs)
    rec, write = receipt.settle(rec, existing_receipt(dep))
    if write:
        state.atomic_write_json(state.receipt_path(dep), rec)
    with phases.run("receipt") as out:
        out["leftovers"] = len(left)
        if rec["usd_upper_bound"] is not None:
            out["usd"] = rec["usd_upper_bound"]
        if billable:
            kinds = ", ".join(sorted({x["kind"] for x in billable}))
            raise GpuboxError(
                "teardown",
                "billable-leftovers",
                f"still there after down: {kinds} (receipt.json names them)",
                FIX["teardown"],
            )
    state.update_deployment(dep, state="deleted")
    return {"command": "down", "deployment": dep, "receipt": rec}
