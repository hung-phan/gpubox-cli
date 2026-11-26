"""Read-only plan checks for SageMaker (spec 4 step 1 and spec 8.1): endpoint quotas, the instance choice, and what
already exists under this deployment's names. Every AWS call here is a Get, List or Describe."""

from __future__ import annotations

from typing import TYPE_CHECKING

from botocore.exceptions import ClientError

from gpubox import instances
from gpubox.errors import GpuboxError
from gpubox.ship.leases import BLOB_KINDS
from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.render import SPEC_READ, Live, variant_types
from gpubox.targets.sagemaker.resources import describe, is_gone
from gpubox.targets.sagemaker.wake import copy_counts

if TYPE_CHECKING:
    from collections.abc import Iterable


def request_url(region: str, code: str) -> str:
    return f"https://{region}.console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas/{code}"


def quota_value(sq, code: str) -> float:
    """A type's quota: the applied value, else AWS's default, else 0. AccessDenied on the applied read raises."""
    try:
        return float(sq.get_service_quota(ServiceCode="sagemaker", QuotaCode=code)["Quota"]["Value"])
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") != "NoSuchResourceException":
            raise
    try:
        return float(sq.get_aws_default_service_quota(ServiceCode="sagemaker", QuotaCode=code)["Quota"]["Value"])
    except ClientError as e:
        if missing_quota(e):
            return 0.0
        raise


def count_instances(endpoint: dict, config: dict | None) -> dict[str, int]:
    """One endpoint's instances per type, from DescribeEndpoint and its DescribeEndpointConfig. A Creating endpoint
    may list no variants yet, so it counts what its config asks for. Without the config the type is unknown. A variant
    with instance pools counts each pool's current instances, and any still launching against its first pool."""
    variants = (config or {}).get("ProductionVariants", [])
    types = {v["VariantName"]: variant_types(v) for v in variants}
    out: dict[str, int] = {}
    live = endpoint.get("ProductionVariants") or []
    if live:
        for v in live:
            ts = types.get(v["VariantName"])
            if not ts:
                continue
            now = {p["InstanceType"]: p.get("CurrentInstanceCount", 0) for p in v.get("InstancePools") or []}
            now = now or {ts[0]: v.get("CurrentInstanceCount", 0)}
            for t, n in now.items():
                out[t] = out.get(t, 0) + n
            out[ts[0]] = out.get(ts[0], 0) + max(0, v.get("DesiredInstanceCount", 0) - sum(now.values()))
    else:
        for v in variants:
            if ts := variant_types(v):
                out[ts[0]] = out.get(ts[0], 0) + v.get("InitialInstanceCount", 1)
    return out


def usage(sm, own_endpoint: str) -> tuple[dict[str, int], int]:
    """Instances per type across this account's other endpoints (this deployment's own endpoint is left out:
    the plan's `needed` stands for every instance it may hold, so counting it twice would refuse a redeploy), and how
    many endpoints couldn't be counted.
    SageMaker lets an endpoint config be deleted while its endpoint runs, and an endpoint can go between the list
    and the Describe; neither may stop the plan."""
    rows: list[tuple[dict, dict | None]] = []
    for page in sm.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            if ep["EndpointName"] == own_endpoint or ep["EndpointStatus"] in {"Deleting", "Failed"}:
                continue
            try:
                d = sm.describe_endpoint(EndpointName=ep["EndpointName"])
            except ClientError as e:
                if is_gone(e):
                    continue  # deleted since the list
                raise
            try:
                config = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            except ClientError as e:
                if not is_gone(e):
                    raise
                config = None
            rows.append((d, config))
    return tally(rows)


def tally(rows: list[tuple[dict, dict | None]]) -> tuple[dict[str, int], int]:
    """Pure: (DescribeEndpoint, DescribeEndpointConfig or None) per endpoint -> instances per type, and how many
    endpoints had no config to read. The endpoints are never named."""
    counts: dict[str, int] = {}
    unreadable = 0
    for endpoint, config in rows:
        if config is None:
            unreadable += 1
        for t, n in count_instances(endpoint, config).items():
            counts[t] = counts.get(t, 0) + n
    return counts, unreadable


def quota_check(
    instance_type: str,
    region: str,
    value: float,
    used: int,
    needed: int = 1,
    *,
    code: str | None = None,
    name: str | None = None,
) -> dict:
    """`code` and `name`: another quota than the endpoint one (a training job's, Task 6a)."""
    code = code or instances.load()[instance_type].quota_code
    available = int(value) - used
    return {
        "quota_code": code,
        "name": name or f"{instance_type} for endpoint usage",
        "needed": needed,
        "available": available,
        "ok": available >= needed,
        "request_url": request_url(region, code),
        "raise_to": int(value) - available + needed,  # the limit that would pass: what is used elsewhere + needed
    }


ACCOUNT_QUOTA_NAMES = {
    "instances_across_endpoints": "instances across all endpoints",
    "instances_per_endpoint": "instances per endpoint",
}


def account_checks(region: str, values: dict[str, float], used_total: int, *, needed: int) -> list[dict]:
    """The two account-wide quotas (pure): instances across active endpoints, then instances per endpoint, each in
    quota_check's shape. `values`: each quota's value by instances.json's account_quotas key; `used_total`: the
    instances the account's other endpoints hold, which counts against the first only."""
    codes = allowlist.account_quotas()
    out = []
    for key, used in (("instances_across_endpoints", used_total), ("instances_per_endpoint", 0)):
        available = int(values[key]) - used
        out.append(
            {
                "quota_code": codes[key],
                "name": ACCOUNT_QUOTA_NAMES[key],
                "needed": needed,
                "available": available,
                "ok": available >= needed,
                "request_url": request_url(region, codes[key]),
                "raise_to": int(values[key]) - available + needed,
            }
        )
    return out


def pick_quota(applied: dict | None, default: dict | None) -> float | None:
    """A quota's value from the replies' shapes (pure): GetServiceQuota's applied value, else GetAWSDefaultServiceQuota's
    default, else None (neither is there)."""
    for reply in (applied, default):
        value = ((reply or {}).get("Quota") or {}).get("Value")
        if value is not None:
            return float(value)
    return None


def missing_quota(e: ClientError) -> bool:
    """Whether a Service Quotas error means "no value to read here" (pure): no applied value, or no right to the
    default. Anything else is a real failure."""
    return e.response.get("Error", {}).get("Code") in {"NoSuchResourceException", "AccessDeniedException"}


def account_quota_value(sq, code: str) -> float | None:
    """An account-wide quota's value, read-only: the applied value, else AWS's default; None when neither can be read
    (no applied value and no right to read the default). Unlike a type's quota, a missing one is never 0."""

    def read(get) -> dict | None:
        try:
            return get(ServiceCode="sagemaker", QuotaCode=code)
        except ClientError as e:
            if missing_quota(e):
                return None
            raise

    applied = read(sq.get_service_quota)
    return pick_quota(
        applied, None if pick_quota(applied, None) is not None else read(sq.get_aws_default_service_quota)
    )


def account_checks_or_skip(
    region: str, values: dict[str, float | None], used_total: int, *, needed: int
) -> tuple[list[dict], list[dict]]:
    """account_checks over the quotas that could be read, and a warning naming each that couldn't (pure): a quota
    gpubox can't read never refuses a deploy."""
    codes = allowlist.account_quotas()
    known = {k: v for k, v in values.items() if v is not None}
    checks = [
        c
        for c, k in zip(
            account_checks(region, {**dict.fromkeys(codes, 0), **known}, used_total, needed=needed), codes, strict=True
        )
        if k in known
    ]
    warnings = [
        {
            "code": "quota-unread",
            "message": f"the account quota {codes[k]} ({ACCOUNT_QUOTA_NAMES[k]}) could not be read, so it was not checked",
        }
        for k in codes
        if k not in known
    ]
    return checks, warnings


def quota_error(checks: list[dict]) -> GpuboxError:
    """Names each failing quota code with the limit it needs. Research change 27: every x86 type gpubox checks defaults
    to 0 in a new account (ml.t2.medium, at 2, isn't on the allowlist), so a fresh account always lands here first. The
    two account-wide quotas have their own sentence: each failing one must be raised. A check that needs more than 1
    (`needed` is the plan's max) makes `[scale] max` a way out too."""
    account = set(allowlist.account_quotas().values())
    mine = [c for c in checks if c["quota_code"] in account]
    types = [c for c in checks if c["quota_code"] not in account]
    spot = any("spot training" in c["name"] for c in types)  # its own quota: on demand may have room (skill check)
    knob = (
        "`nodes` in [train]"
        if types and all(c["name"].endswith("training job usage") for c in types)
        else ("`max` in [scale]")
    )
    lower = (f", or lower {knob}" if any(c["needed"] > 1 for c in checks) else "") + (
        ", or set spot = false in [train] (on-demand training has its own quota)" if spot else ""
    )
    causes, fixes = [], []
    if types:
        which = "; ".join(
            f"{c['name']} ({c['quota_code']}): {c['available']} free, this plan needs {c['needed']}" for c in types
        )
        training = all(c["name"].endswith("training job usage") for c in types)
        causes.append(f"too little {'training' if training else 'endpoint'} quota left: {which}")
        asks = "; ".join(f"{c['quota_code']} to at least {c.get('raise_to', c['needed'])}" for c in types)
        default = "" if training else "most endpoint instance types default to 0 in a new AWS account; "
        fixes.append(f"{default}ask AWS to raise one of these quota codes (approval can take days): {asks}{lower}")
    if mine:
        which = "; ".join(
            f"{c['name']} ({c['quota_code']}): {c.get('raise_to', c['needed']) - c['needed']} used, "
            f"this plan needs {c['needed']}"
            for c in mine
        )
        causes.append(f"this plan's instances don't fit the account's limits: {which}")
        asks = "; ".join(f"{c['quota_code']} to at least {c.get('raise_to', c['needed'])}" for c in mine)
        fixes.append(f"ask AWS to raise each of these quota codes: {asks}{lower}")
    links = " ".join(c["request_url"] for c in checks)
    return GpuboxError("preflight", "quota", "; ".join(causes), f"{' '.join(fixes)} ({links})")


def choose(candidates: list[str], checks: dict[str, dict], explicit: str | None, deployed: str | None = None) -> str:
    """The plan approves one type (instance_walk.InstanceWalk.pick's last step, over the quotas it read): an explicit one, which never
    falls back, or the first candidate with quota, the `deployed` one first (a switch changes the endpoint config,
    which the plan replaces: an outage and a cold start)."""
    if explicit:
        if not checks[explicit]["ok"]:
            raise quota_error([checks[explicit]])
        return explicit
    for t in [deployed, *candidates] if deployed in candidates else candidates:
        if checks[t]["ok"]:
            return t
    raise quota_error([checks[t] for t in candidates])


def ic_fields(d: dict) -> dict:
    """An IC Describe's Live fields (pure; Task 17A): its Model, status, copies and the Specification's SPEC_READ keys.
    A Creating or Deleting IC's Describe has no Specification, so its Model is None and its spec {}: reconcile's busy
    check, which reads the status first, refuses it."""
    spec = d.get("Specification") or {}
    return {
        "ic_model": spec.get("ModelName"),
        "ic_status": d.get("InferenceComponentStatus"),
        "ic_copies": copy_counts(d),
        "ic_spec": {k: spec[k] for k in SPEC_READ if k in spec},
    }


def ceiling_of(config: dict | None, recorded: int | None = None) -> int | None:
    """An endpoint config's MaxInstanceCount (pure; Task 17A): its first variant's managed instance scaling; `recorded`
    (Task 17's ledger setting) when the config is gone (deleted under its running endpoint) or names none."""
    if config is None:
        return recorded
    variant = next(iter(config.get("ProductionVariants") or []), {})
    return (variant.get("ManagedInstanceScaling") or {}).get("MaxInstanceCount", recorded)


def endpoint_ceiling(aws, endpoint: str, *, recorded: int | None = None) -> int | None:
    """The live endpoint's MaxInstanceCount, from the config it runs (Task 17A): the ceiling a redeploy's render keeps
    while max copies fit under it, so the config's name is unchanged. Read live, so it holds for a deployment from
    before Task 17 too, whose ledger has no setting. None: no endpoint (a first deploy)."""
    ep = describe(aws, "endpoint", endpoint)
    return None if ep is None else ceiling_of(describe(aws, "endpoint-config", ep["EndpointConfigName"]), recorded)


def alarm_periods_of(described: dict) -> int:
    """A live alarm's EvaluationPeriods (DescribeAlarms' MetricAlarm, pure); -1 for a plain one with no Metrics (made
    before Task 0's F2), which render._runtime_updates then upserts as the FILL alarm."""
    return int(described["EvaluationPeriods"]) if described.get("Metrics") else -1


def live_state(aws, reqs: list[dict], extra: Iterable[tuple[str, str]] = ()) -> Live:
    """What already exists under the names `reqs` render, and under `extra` (kind, name) pairs the render doesn't
    name (render.unrendered), which reconcile then deletes: a legacy wake path (G11), or an earlier warm window under a
    render with none (I-2). A rendered window's actions are never read: each consented deploy puts a fresh window
    whatever is there (render.window_requests)."""
    live = Live()
    named = [(r["kind"], r["name"]) for r in reqs if r["kind"] != "scheduled-action"]
    for kind, name in [*named, *extra]:
        d = describe(aws, kind, name)
        if d is None:
            continue
        if kind in BLOB_KINDS:
            live.blobs.add(name)
        elif kind == "model":
            live.models.add(name)
        elif kind == "endpoint-config":
            live.endpoint_configs.add(name)
        elif kind == "endpoint":
            live.endpoint_config, live.endpoint_status = d["EndpointConfigName"], d["EndpointStatus"]
        elif kind == "inference-component":
            for k, v in ic_fields(d).items():
                setattr(live, k, v)
        elif kind == "log-group":
            live.log_retention[name] = d.get("retentionInDays")
        else:
            live.scaling.add((kind, name))
            if kind == "scalable-target":
                live.target_max, live.target_min = d.get("MaxCapacity"), d.get("MinCapacity")
            elif kind == "scaling-policy":
                tracking = d.get("TargetTrackingScalingPolicyConfiguration") or {}
                if tracking.get("TargetValue") is not None:
                    live.policy_targets[name] = float(tracking["TargetValue"])
                if tracking.get("DisableScaleIn"):
                    live.no_scale_in.add(name)
            elif kind == "alarm":
                live.alarm_periods[name] = alarm_periods_of(d)
    return live
