"""What an approval can cost, as the card says it (P6 design 5.5, first), and the plan doc readers the card's lines
share. Pure: a plan doc is untrusted, so every read checks its type."""

from __future__ import annotations

import math
from decimal import Decimal

from gpubox import targets
from gpubox.escape import capped, spaced

# A wake to the first 200, rounded UP to a 5-minute mark (human, 2026-11-23: measure, then set a figure that
# makes sense): the raw runs were 364 s on ml.c6i.xlarge (M0 (b)) and 882 s on ml.g6.xlarge (M0 (j)). Up, because
# this feeds the cost the card quotes before an approval, and over-quoting is the safe side.
WAKE_S = {"cpu": 600, "gpu": 900}
HOURS_PER_MONTH = 730
STOP_WINDOW_S = 120  # a training job's SIGTERM window after MaxRuntime (StopTrainingJob's 120 s), billed too
VALUE_SHOWN = 64  # lines.HEADER_SHOWN: a free-text value with a space, past this, shows its start and its length


def _s(value) -> str:
    """A field the card shows (gpubox approve and the consent page), as it shows it: escaped whole, no run of spaces
    (escape.spaced)."""
    return spaced(str(value))


def _t(value) -> str | None:
    """A free-text value the project, the Hub or the app chose (a file name, the environment, the app dir, the
    model): escaped, and capped as escape.capped says. None stays None."""
    return None if value is None else capped(str(value), VALUE_SHOWN)


def warm_text(s) -> str:
    """config.format_warm's text, or a stored window it can't show in whole minutes in seconds (as wake_line
    does): never a crash of the view."""
    from gpubox.config import format_warm

    try:
        return format_warm(s)
    except (TypeError, ValueError):
        return f"{_s(s)} s"


def number(value) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def request_of(reqs: list, kind: str) -> dict | None:
    r = next((r for r in reqs if isinstance(r, dict) and r.get("kind") == kind), None)
    return None if r is None else (r.get("request") if isinstance(r.get("request"), dict) else {})


def tail_of(p: dict) -> tuple[float, float] | None:
    """The plan's measured idle tail (seconds to 0 copies, to 0 instances), or None when either isn't known (an EKS
    plan's instances are null: its node pool's consolidation decides, M4b)."""
    tail = p.get("idle_tail")
    if not isinstance(tail, dict):
        return None
    copies, instances = number(tail.get("to_zero_copies_s")), number(tail.get("to_zero_instances_s"))
    return None if copies is None or instances is None else (copies, instances)


def per_of(doc: dict) -> int:
    """The copies an instance runs, as a plan doc says (untrusted, so the one reader of it): a finite whole number of 2
    or more, at most the doc's instance type's GPUs when the catalog knows the type, else 1."""
    from gpubox import instances

    n = doc.get("per_instance")
    if doc.get("models"):  # part D: each model's copy shares the instance, one copy each
        return 1
    whole = isinstance(n, int) or (isinstance(n, float) and math.isfinite(n) and n.is_integer())  # int: no float cast
    if isinstance(n, bool) or not whole or n < 2:
        return 1
    known = instances.load().get(str(doc.get("instance_type")))
    return min(int(n), max(1, int(known.gpu["count"]) if known.gpu else 0)) if known else int(n)


def span_of(doc: dict, key: str) -> str | None:
    """A plan's hashed span (hold_s, idle_after_s, warm_s) as gpubox.toml writes it ("3h", "45m"); None when unset or
    not whole minutes (the doc is untrusted)."""
    from gpubox.config import format_warm

    n = doc.get(key)
    return format_warm(n) if isinstance(n, int) and not isinstance(n, bool) and n > 0 and n % 60 == 0 else None


def training_of(reqs: list) -> dict | None:
    """A train plan's job and data (M1c), as the card shows them: escaped here, like the rest of the view. The data
    by count and size only, never a row or a file's name. Only a job it creates: a stop's update names one, and runs
    nothing."""
    made = [r for r in reqs if isinstance(r, dict) and r.get("action") == "create"]
    job, data = request_of(made, "training-job"), request_of(reqs, "dataset") or {}
    if job is None and (rj := request_of(made, "rayjob")) is not None:  # an EKS run's (spec 2026-11-06 B)
        job = _rayjob_view(rj)
    if job is None:
        return None
    stop, spec = job.get("StoppingCondition") or {}, job.get("AlgorithmSpecification") or {}
    sizes = data.get("Sizes") if isinstance(data.get("Sizes"), dict) else {}
    return {
        "max_runtime_s": number(stop.get("MaxRuntimeInSeconds")),
        "spot": job.get("EnableManagedSpotTraining") is True,
        "image": _t(spec.get("TrainingImage")),
        "network": "isolated" if job.get("EnableNetworkIsolation") is True else "open",
        "env": [f"{_t(k)}={_t(v)}" for k, v in sorted((job.get("Environment") or {}).items())],
        "files": len(data.get("Files") or []),
        "bytes": sum(v for v in sizes.values() if number(v) is not None),
        "test": _t(data.get("Test")),
        "output": _t((job.get("OutputDataConfig") or {}).get("S3OutputPath")),
    }


def _rayjob_view(rj: dict) -> dict:
    """A RayJob in a training job's request words (training_of reads them): its deadline, its worker's image and env
    (an untrusted doc), the pods' own network, and its output under GPUBOX_BUCKET."""
    try:
        c = rj["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
        env = {e["name"]: e["value"] for e in c.get("env") or []}
    except (KeyError, IndexError, TypeError, AttributeError):  # not the shape gpubox renders: nothing to show
        c, env = {}, {}
    out = f"s3://{env['GPUBOX_BUCKET']}/{env.get('GPUBOX_RUN_OUTPUT', '')}" if env.get("GPUBOX_BUCKET") else None
    return {
        "StoppingCondition": {"MaxRuntimeInSeconds": (rj.get("spec") or {}).get("activeDeadlineSeconds")},
        "AlgorithmSpecification": {"TrainingImage": c.get("image")},
        "Environment": env,
        "OutputDataConfig": {"S3OutputPath": out},
    }


def plan_cost(p: dict, reqs: list) -> dict:
    """What this approval can cost (design 5.5, first): the rate; for a deploy or a start the window and, while S4's
    gate puts one (the target's TargetCost.window_s), about what it costs: the measured time to the first 200
    (`first_200_s`, WAKE_S: a measurement, not a bound, so the card says "about" and that a slower start costs more;
    re-review N-3), then the window, then the release tail; a traffic wake's price per wake and per month; an
    always-warm copy's (idle = "off") per month while deployed (R142). The copies, the instances and the window are
    the target's (CardRows.cost)."""
    price = p.get("price_per_hour")
    usd = number(price.get("usd")) if isinstance(price, dict) else None
    wake = p.get("wake")
    sagemaker, warms = p.get("target") == "sagemaker", p.get("command") in targets.WARMS
    bedrock_target, tp = p.get("target") == "bedrock", p.get("token_price")
    idles = p.get("command") == "idle"  # gpubox idle on|off: not a WARMS command (it warms no copy of its own)
    own = targets.card_rows(str(p.get("target"))).cost(p, reqs)
    always_on = sagemaker and (
        (warms and (p.get("idle") == "off" or (p.get("warm_s") is None and wake != "traffic")))
        or (idles and p.get("idle") == "off")
    )
    (lo, hi), (nlo, nhi), window_s = own.copies, own.instances, own.window_s
    floor = max(1, nlo)
    tail, hold_s = tail_of(p), p.get("hold_s")
    to_zero, release_s = (tail[1], tail[1] - tail[0]) if tail else (0, 0)
    priced = usd is not None and sagemaker and (warms or idles)
    first_200 = WAKE_S["gpu" if own.gpu else "cpu"]  # the window counts from the apply's end: this much comes first
    t = training_of(reqs)
    no_cap = "per-token spend, no cap"
    bedrock = None
    if bedrock_target:  # B6: the dated rates, or no one exact rate
        bedrock = f"{no_cap}: {token_rate(tp)}" if isinstance(tp, dict) else f"{no_cap} (rate unknown)"
    itype = p.get("instance_type")
    return {
        "instance_type": _s(itype) if itype else None,
        "usd_per_hour": usd,
        "cheaper_not_enabled": cheaper_not_enabled(p, usd),
        # SageMaker instance pools: each pool's rate by priority (the rate above is the most expensive's)
        "pools": _s(price["parts"]) if sagemaker and isinstance(price, dict) and price.get("parts") else None,
        "price": token_rate(tp)
        if bedrock_target
        else f"${_s(price.get('usd'))}/h ({_s(price.get('source'))}, {_s(price.get('as_of'))})"
        if isinstance(price, dict)
        else f"$/h {_s(price)}",
        "tokens": bedrock_target,
        "warm": warm_text(p.get("warm_s")),
        "windowed": own.windowed,
        "first_200_s": first_200,
        "copies": [lo, hi],
        "instances": [nlo, nhi],
        "per_instance": per_of(p),
        "about_usd": round(usd * nhi * (first_200 + window_s + release_s) / 3600, 2)
        if usd is not None and window_s is not None
        else None,
        "per_wake_usd": round(usd * nhi * (first_200 + to_zero) / 3600, 2)
        if priced and wake == "traffic" and not always_on  # an always-warm copy never reaches 0: nothing wakes
        else None,
        "per_month_usd": round(usd * (floor if always_on else nhi) * HOURS_PER_MONTH, 2)
        if priced and (wake == "traffic" or always_on)
        else None,
        "per_month_max_usd": round(usd * nhi * HOURS_PER_MONTH, 2) if priced and always_on and nhi > floor else None,
        "always_on": always_on,
        # keep-warm Task 5: a hold keeps one instance to max(hold, tail) after done, then its release (review L3)
        "hold_usd": round(usd * (max(hold_s, tail[0]) + tail[1] - tail[0]) / 3600, 2)
        if priced and isinstance(hold_s, int) and not isinstance(hold_s, bool) and tail
        else None,
        "hold": span_of(p, "hold_s"),
        # idle_after: what one burst bills on one instance, the last call to 0 instances
        "tail_usd": round(usd * tail[1] / 3600, 2) if priced and p.get("idle_after_s") and tail else None,
        "quota_warnings": [
            {"name": _s(q.get("name")), "quota_code": _s(q.get("quota_code")), "available": q.get("available")}
            for q in p.get("quota_checks", [])
            if isinstance(q, dict) and not q.get("ok", True)
        ],
        "warnings": [{"code": _s(w.get("code")), "message": _s(w.get("message"))} for w in p.get("warnings", [])],
        "bedrock": bedrock,
        "hyperpod": None if own.lines is None else [_s(x) for x in own.lines],
        "bench_usd": (p.get("benchmark") or {}).get("usd_up_to") if p.get("command") == "benchmark" else None,
        # a train plan's bound: the hashed rate for the job's max runtime (its StoppingCondition) and its stop window,
        # whatever spot saves (train_max_usd). shortcut: the output upload after the stop isn't counted, bound it if
        # big outputs make that matter
        "max_usd": train_max_usd(usd, t["max_runtime_s"]) if usd is not None and t and t["max_runtime_s"] else None,
    }


def cheaper_not_enabled(p: dict, usd: float | None) -> str | None:
    """The type plan's `instance-not-enabled` warning recommends when it costs less than the plan's, as the cost line
    says it: a cost-conscious reader must not need the last warning to learn a cheaper type holds the model."""
    if usd is None:
        return None
    for w in p.get("warnings", []):
        if not (isinstance(w, dict) and w.get("code") == "instance-not-enabled"):
            continue
        r = w.get("recommended_not_enabled")
        if isinstance(r, dict) and (rate := number(r.get("usd_per_hour"))) is not None and rate < usd:
            return f"{_s(r.get('type'))} at ${rate}/h"
    return None


def train_max_usd(usd: float, max_runtime_s: int) -> float:
    """The most a training run bills at `usd` an hour: its max runtime and the stop window, rounded up to the cent
    (a ceiling is never understated; the inner round drops float noise, so 0.41 stays 0.41)."""
    return math.ceil(round(usd * (max_runtime_s + STOP_WINDOW_S) / 3600 * 100, 6)) / 100


def _per_1k(x) -> str:
    """P11: a rate as a plain decimal (0.00007, never 7e-05), escaped."""
    return format(Decimal(str(x)), "f") if number(x) is not None else _s(x)


def token_rate(tp) -> str:
    """A Bedrock plan's token price as the card says it (B6), escaped: the Pricing API's dated per-1K rates."""
    if not isinstance(tp, dict):
        return "per-token rate unknown"
    return (
        f"${_per_1k(tp.get('input_per_1k'))}/1K input, ${_per_1k(tp.get('output_per_1k'))}/1K output tokens "
        f"({_s(tp.get('source'))}, {_s(tp.get('as_of'))})"
    )
