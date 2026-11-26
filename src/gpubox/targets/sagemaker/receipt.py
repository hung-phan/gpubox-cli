"""The cost receipt (spec section 4, Teardown). M1a prices endpoint time at the plan's static, dated $/h: an upper
bound, because scale-to-zero time isn't subtracted until the receipt reads metrics (M2)."""

from __future__ import annotations

import math
from datetime import timedelta
from typing import TYPE_CHECKING

from gpubox.events import now_ts, parse_ts
from gpubox.ledger import HOLD_KEY
from gpubox.targets.offers import Cost

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import datetime

BASIS = (  # user-facing (trial 2026-11-03): plain words, no milestones
    "upper bound, not a bill: each endpoint's time, from its create request to its deletion, priced as if its max "
    "instances ran all that time, plus one more instance only while an update that keeps it serving could run (from "
    "its start to an hour after it ended), at the rate of the latest deploy before it, rounded up; time at zero "
    "copies isn't subtracted, so the real cost is lower. A deployment whose records can't tell its max instances "
    "from the extra one is priced at the larger count all the time"
)
UPDATE_TAIL = timedelta(
    hours=1
)  # SageMaker frees the extra instance a while after an update; 10 min measured (spike K)
ALREADY_DOWN = {
    "code": "already-down",
    "message": "nothing was left to delete; this is the receipt of the down that removed it",
}


def _up(x: float) -> float:
    """Round up at 4 decimals, so a bound stays a bound (the inner round drops float noise like 1020.0000000001)."""
    return math.ceil(round(x * 10_000, 6)) / 10_000


def endpoint_windows(records: list[dict], price, now: datetime | None = None) -> list[dict]:
    """From each endpoint's first `intent` (or `created`) to its `deleted` in the ledger; one still standing runs
    until now. A window opens at `intent`: a kill or a failure after AWS accepted CreateEndpoint leaves no `created`,
    a resume adopts the endpoint later, and down writes `deleted` from `intent` either way. Each window's rate is the
    `price` the latest deploy before it opened recorded (d1 replaces the endpoint, another type, in the same ledger),
    else `price`: a ledger from before deploys recorded one."""
    # shortcut: a window opened before any recorded price takes `price` (the latest plan's), no bound for a ledger
    # begun before 2026-10-22 that changed type since; such ledgers end with their down
    windows, start, rate = [], None, price
    for r in records:
        rate = r.get("price", rate)  # a deploy's header or plan record (LedgeredWriter.record_plan)
        if r.get("resource_kind") != "endpoint":
            continue
        if r["kind"] in ("intent", "created") and start is None:  # noqa: PLR6201  record kind read from the on-disk ledger, so it may be unhashable
            start = {"from": r["ts"], "price_per_hour": rate}
        elif r["kind"] == "deleted" and start is not None:
            windows.append({**start, "to": r["ts"]})
            start = None
    if start is not None:
        windows.append({**start, "to": now_ts(now)})
    return windows


def instances_of(records: list[dict]) -> tuple[int, int]:
    """(instances priced all the time, extra instances priced only while an update ran) for this ledger generation
    (pure). The ceiling is the largest `instance_ceiling` setting (arm_scaling writes the config's MaxInstanceCount,
    the surge instance included); 1 with none, a deployment from before Task 17. The base is the largest
    `instance_base` (the instances max copies take, written beside each ceiling): it proves how much of the ceiling is
    the extra one only when every ceiling has its base, so a ledger from before it prices the whole ceiling."""

    def numbers(key: str) -> list[int]:
        found = [r.get("value") for r in records if r.get("kind") == "setting" and r.get("key") == key]
        return [v for v in found if isinstance(v, int) and not isinstance(v, bool)]

    ceilings, bases = numbers("instance_ceiling"), numbers("instance_base")
    top = max([1, *ceilings])
    if not ceilings or len(bases) != len(ceilings):
        return top, 0
    base = max(1, *bases)
    return base, max(0, top - base)


def update_hours(records: list[dict], window: dict) -> float:
    """The hours of `window` in which an update in place could have run the extra instance (pure): from each
    `held-update` hold record (written before the update's call) to an hour after the next change of the hold, or to the
    window's end when none followed (an update that never finished). Overlapping spans count once."""
    start, end = parse_ts(window["from"]), parse_ts(window["to"])
    holds = [
        (parse_ts(r["ts"]), r["value"]) for r in records if r.get("kind") == "setting" and r.get("key") == HOLD_KEY
    ]
    spans = []
    for i, (at, value) in enumerate(holds):
        if value == "held-update" and start <= at <= end:
            after = next((t for t, v in holds[i + 1 :] if v != "held-update"), None)
            spans.append((at, end if after is None else min(end, after + UPDATE_TAIL)))
    total, upto = timedelta(), start
    for a, b in sorted(spans):
        total, upto = total + max(b - max(a, upto), timedelta()), max(b, upto)
    return total.total_seconds() / 3600


IMAGE_NOTE = "gpubox doesn't delete images: ECR storage is $0.10 per GB-month"


def images(records: Iterable[dict]) -> list[dict]:
    """The own images the deployment's Models ran (the apply's `image` records, a Model once), which down leaves in
    ECR."""
    seen = {r["model"]: r["image"] for r in records if r.get("kind") == "image"}
    return [{"model": m, "image": i, "note": IMAGE_NOTE} for m, i in seen.items()]


def compute(
    deployment: str,
    records: list[dict],
    price,
    *,
    instance_type: str | None,
    now: datetime | None = None,
    deleted: Iterable[dict] = (),
    kept: Iterable[dict] = (),
    leftovers: Iterable[dict] = (),
    warnings: Iterable[dict] = (),
) -> dict:
    windows = endpoint_windows(records, price, now)
    spans = [((parse_ts(w["to"]) - parse_ts(w["from"])).total_seconds() / 3600, w["price_per_hour"]) for w in windows]
    instances, extra = instances_of(records)
    more = [update_hours(records, w) if extra else 0.0 for w in windows]
    hours = sum(h for h, _ in spans)
    rates = [p for _, p in spans] or [price]  # no window: $0 at a known rate, unknown at none, as before
    usd = (
        _up(sum((instances * h + extra * m) * p["usd"] for (h, p), m in zip(spans, more, strict=True)))
        if all(isinstance(p, dict) for p in rates)
        else None
    )
    return {
        "v": 1,
        "deployment": deployment,
        "instance_type": instance_type,
        "price_per_hour": price,
        "endpoint_hours": _up(hours),
        "instances": instances,  # priced all the time: the max instances (the whole ceiling when the ledger can't split it)
        "update_instances": extra,  # priced only for `update_hours`: the extra instance of an update in place
        "update_hours": _up(sum(more)),
        "usd_upper_bound": usd,
        "basis": BASIS,
        "windows": windows,
        "deleted": list(deleted),
        "kept": list(kept),
        "images": images(records),
        "leftovers": list(leftovers),
        "warnings": list(warnings),
    }


def so_far(dep: str, doc: dict) -> Cost:
    """The upper bound down's receipt would give now (offers.Offers.cost_so_far; `doc`, the status, isn't read)."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.deployed import DeployedRecord

    facts = DeployedRecord(dep).facts()
    now = compute(
        dep,
        Ledger(state.ledger_path(dep)).records(),
        facts.get("price_per_hour", "unknown"),
        instance_type=facts.get("instance_type"),
    )
    return Cost(now["usd_upper_bound"], now["endpoint_hours"])


TRAIN_VOLUME_GB_MONTH = 0.14  # shortcut: a training job's ML storage (gp2) in us-east-1 and us-west-2 (one rate: the AWS Pricing API, 2026-10-19 and M2c Task 2); a region with another one moves it into instances.json
TRAIN_BASIS = (
    "each training job's BillableTimeInSeconds (spot savings included; its TrainingTimeInSeconds when SageMaker hadn't "
    "filled that in) at its own instance type's static rate, plus its ML storage volume over its TrainingTimeInSeconds "
    f"(spot doesn't discount it) at ${TRAIN_VOLUME_GB_MONTH} per GB-month (us-east-1 and us-west-2; 30 GB over the billed seconds for "
    "a job recorded without them), rounded up; a job down found already gone has no record and isn't priced "
    "(jobs_not_priced): then there is no upper bound (usd_upper_bound null), and usd_priced sums the priced jobs only; "
    "S3 storage isn't priced"
)


def job_usd(billable_s: int, rate: float, volume_gb: int, volume_s: int) -> float:
    """One training job's cost, rounded up (pure): `billable_s` at `rate` an hour, plus its ML storage volume over
    `volume_s` (spot doesn't discount it). The receipt and status both price a job by this (trial 19: they differed)."""
    return _up((billable_s * rate + volume_s * volume_gb * TRAIN_VOLUME_GB_MONTH / 730) / 3600)


def training(jobs: list[tuple[str, int | None, dict | str, int, int | None]]) -> dict:
    """A training run's part of the receipt (pure): each (job, billed seconds, its own rate, its volume's GB, the
    seconds the volume existed) priced, and their sum as the bound. A job with no seconds or no rate (down found it
    gone) is listed unpriced and counted, never dropped: a sum that leaves it out is no bound, so usd_upper_bound is
    None and usd_priced holds that sum."""
    out = [
        {
            "job": j,
            "billable_s": s,
            "price_per_hour": p,
            "usd": job_usd(s, p["usd"], gb, v or s) if s is not None and isinstance(p, dict) else None,
        }
        for j, s, p, gb, v in jobs
    ]
    priced = [j["usd"] for j in out if j["usd"] is not None]
    total, missing = (_up(sum(priced)) if priced else None), len(out) - len(priced)
    return {
        "training_jobs": out,
        "jobs_not_priced": missing,
        "usd_upper_bound": None if missing else total,
        **({"usd_priced": total} if missing else {}),
        "basis": TRAIN_BASIS,
    }


def settle(fresh: dict, existing: dict | None) -> tuple[dict, bool]:
    """Which receipt a `down` reports, and whether it writes receipt.json. A down that deleted nothing and left
    nothing keeps the receipt of the down that did (returned with one already-down note), with this down's own `kept`:
    S3's holders now, never the earlier down's (a holder's lease may have gone since); written when that changed. Any
    other down writes its own."""
    if fresh["deleted"] or fresh["leftovers"] or existing is None:
        return fresh, True
    warnings = [w for w in existing.get("warnings", []) if w != ALREADY_DOWN]
    rec = {**existing, "kept": fresh["kept"], "warnings": [*warnings, ALREADY_DOWN]}
    return rec, fresh["kept"] != existing.get("kept")
