"""SageMaker's card rows (card.rows.CardRows): its copies, instances and warm window on the cost line, its [models]
shares, and its notes: the idle tail, the wake and the hold. Every other plan but a cluster's reads these too, and each
line checks the plan's own target and steps, as the card always did (targets.CARD_ROWS)."""

from __future__ import annotations

from gpubox.card.cost import _s, number, per_of, plan_cost, request_of, span_of, tail_of
from gpubox.card.lines import quiet_of
from gpubox.card.rows import TargetCost
from gpubox.config import WAKE_CHOICES, TargetName
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.engine_env import REPLY_CAP_S

DONE_WORDS = {
    "deploy": "the deploy",
    "start": "the start",
    "idle": "`gpubox idle on`",
    "benchmark": "the benchmark",
}  # what the idle tail counts from


def idle_line(doc: dict) -> str | None:
    """When billing stops, in words, from a plan's measured idle tail (M0 (b) on CPU, (j) on GPU); None when the tail
    isn't known. A stop releases the copy at once and managed instance scaling releases its instance later. Human,
    2026-10-17: the tail counts from when the apply is done (the deployment serving), whatever came before it: a
    serving apply holds its copy until then (render.tail_hold). A deploy or a start at a floor of 0 always holds (at a
    floor of 1 the card shows no tail); `gpubox idle on` holds only from always-warm, else the tail is "within"."""
    tail = doc.get("idle_tail")
    if not isinstance(tail, dict) or tail.get("to_zero_instances_s") is None:  # EKS's: the node pool's (M4b)
        return None
    copies, instances = tail["to_zero_copies_s"] / 60, tail["to_zero_instances_s"] / 60
    basis = f" ({_s(tail['basis'])})" if tail.get("basis") else ""  # a type the tail wasn't measured on
    if doc.get("command") == "stop":
        return (
            f"billing stops: the copy goes now, and its instance about {instances - copies:.0f} min later "
            f"(managed instance scaling){basis}"
        )
    steps = {r.get("step") for r in doc.get("resources", [])}
    held = doc.get("command") != "idle" or "release-at" in steps or bool(doc.get("idle_from"))  # a plan, or a result
    if not held:  # `gpubox idle on` over a floor of 0 already: no hold, and a copy idle since before goes sooner
        return (
            f"idle tail: with no calls, billing stops within about {instances:.0f} min (the copy goes within about "
            f"{copies:.0f} min, then its instance){basis}{burst_words(doc)}"
        )
    done = DONE_WORDS.get(str(doc.get("command")), "it")
    return (
        f"idle tail: with no calls, billing stops {instances:.0f} min after {done} is done (the copy goes at "
        f"{copies:.0f} min, then its instance){basis}{burst_words(doc)}"
    )


def burst_words(doc: dict) -> str:
    """idle_after's money and its limit, for the idle tail line: what each burst of calls bills (one instance through
    idle_after and its release, card.cost.plan_cost's tail_usd), and that a wake = "start" window still ends the deployment
    (review M1). Empty without idle_after."""
    after = span_of(doc, "idle_after_s")
    if not after:
        return ""
    c = plan_cost(doc, doc.get("requests", []))
    out = ""
    if c["tail_usd"] is not None:
        each = " an instance" if c["instances"][1] > 1 else ""  # tail_usd is one instance's: a burst may scale out
        out = (
            f"; each burst of calls bills about ${c['tail_usd']}{each} (${_s(c['usd_per_hour'])}/h for the {after} "
            "after the last call, then the instance release)"
        )
    window = span_of(doc, "warm_s")
    if window and doc.get("wake") != "traffic" and render.WINDOW_ENABLED:
        out += f"; the warm window ({window}) still ends it: then only gpubox start brings it back"
    return out


WAKE_WORDS = {
    # S5 passed (render.WAKE_START_HOLDS_AT_ZERO): with no wake alarm a call at 0 copies leaves the copies at 0.
    "start": "wake: start: a call at 0 copies gets 400 and wakes nothing; only an approved gpubox start brings a copy "
    "back",
    # S5 failed (Task 0's table, C14): target tracking alone can wake it inside the window, which still ends it.
    "start-s5-failed": "wake: start: inside its window, a call can bring a copy back; the window still ends it",
    "traffic": "wake: traffic: anyone who can invoke it, your agent included, can wake it at 0 copies, and each wake "
    "bills",
}


def wake_line(doc: dict) -> str | None:
    """What a call at 0 copies does, and when the warm window ends the copy (P6 design 3.6), for a SageMaker deploy
    or start; None for the rest. The `wake = "start"` words follow S5's committed evidence
    (render.WAKE_START_HOLDS_AT_ZERO, C14), and the window S4's (render.WINDOW_ENABLED: with the gate off no window is
    put, so the card promises none, M-6). The window counts from the end of the smoke request, a deploy's and a
    start's alike (N-3: start's first window, put before the copy is asked for, covers the wait and the smoke). A
    stored window gpubox can't show in whole minutes is shown in seconds, never a crash of the card."""
    wake = doc.get("wake")
    if (
        doc.get("target") != TargetName.SAGEMAKER
        or doc.get("command") not in {"deploy", "start"}
        or wake not in WAKE_CHOICES
    ):
        return None
    from gpubox.config import format_warm

    words = WAKE_WORDS["start-s5-failed" if wake == "start" and not render.WAKE_START_HOLDS_AT_ZERO else wake]
    warm = doc.get("warm_s")
    if warm is None or not render.WINDOW_ENABLED:
        return f"{words}; no warm window: nothing scales it in on a schedule"
    try:
        length = format_warm(warm)
    except (TypeError, ValueError):
        length = f"{_s(warm)} s"
    return (
        f"{words}; warm window {length}, from the end of its smoke request: then it scales in to 0 copies and stays "
        "there until an approved gpubox start"
    )


HOLD_LINES = {  # the card's hold note (hold_line, in SageMakerRows.extra_lines): gpubox plan, approve and the consent page show it
    "hold": (
        "hold: start holds {one} through its smoke request (min copies {n}), then sets min copies back to 0, so "
        "scale to zero is armed again"
    ),
    "release": (
        "release: a start's hold on {the} (min copies {n}) is still in place; this deploy sets min copies back to 0 "
        "after its smoke request"
    ),
    # Task 17A (review R2-4): an update in place's hold, never start's
    "update": (
        "hold: this update keeps the current copies (min copies at least {n}, and never below the current floor) through "
        "the update in place and its smoke request, then sets min copies to what this plan approves, or back to what "
        "it was if SageMaker keeps the current version"
    ),
}


WARM_HOLD_LINE = (
    "hold: start holds {one} through its smoke request (min copies {n}); this deployment is always warm "
    "(idle = off), so min copies stays {n} after it and {the} bill{s} around the clock"
)
# Human, 2026-10-17: a serving apply's hold through the idle tail (render.tail_hold), by command; {until} is when it
# ends (hold_line: "until 14.7 min after the deploy is done (the idle tail)", or a start --hold's own), and {m} the
# min copies it holds from done (hold_words)
TAIL_HOLD_LINES = {
    "deploy": (
        "hold: min copies stays {n} from this deploy's smoke request{then} {until}, when a scheduled action sets it "
        "back to 0, so {never} to zero before then; a deploy that fails sets it back at once"
    ),
    "update": (
        "hold: this update keeps the current copies (min copies at least {n}, and never below the current floor) "
        "through the update in place and its smoke request, and min copies {m} {until}, when a scheduled action sets "
        "it to what this plan approves; it goes back at once to what it was if SageMaker keeps the current version"
    ),
    "start": (
        "hold: start holds {one} (min copies {n}) through its smoke request and {until}, when a scheduled action sets "
        "min copies back to 0, so scale to zero is armed again"
    ),
    # start --hold (keep-warm Task 5): hold_line puts the hold, its price and what comes after it in this line
    "start-held": (
        "hold: min copies stays {n} {until}: start holds {one} through its smoke request and until then, when a "
        "scheduled action sets min copies back to 0"
    ),
    "idle": (
        "hold: min copies stays {n} {until}, when a scheduled action sets it to 0, so {the} never scale{s} to zero "
        "before then"
    ),
    # Fix 6 review M1: a deploy that changes something at 0 copies (a wake path, say) is not refused, and its hold
    # (min copies 1 before the smoke) brings a copy up
    "wakes": (
        "hold: this deploy found 0 copies, so its hold (min copies {n}, from before its smoke request) wakes {one}, "
        "which bill{s} from then, and keeps it{then} {until}, when a scheduled action sets min copies back to 0; a "
        "deploy that fails sets it back at once"
    ),
}


def hold_words(doc: dict) -> dict:
    """The words a hold line formats with: n, the HOLD step's own MinCapacity (the doc is untrusted: an int of 1 or
    more), else the doc's per_instance, so a held instance reads "one instance's 8 copies" and a capped hold "one copy";
    m, what the hold through the idle tail keeps (one instance's copies, at most the plan's max), and `then`, its words
    where m isn't n (an update's old floor, or a hold capped at a k = 1 deployment's Max), and `never`, m's verb."""
    per = per_of(doc)
    req = next(
        (r.get("request") for r in doc.get("requests", []) if isinstance(r, dict) and r.get("step") == "hold"), None
    )
    n = req.get("MinCapacity") if isinstance(req, dict) else None
    n = n if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else per
    one = "one copy" if n == 1 else f"one instance's {n} copies" if n == per else f"{n} copies"
    # what apply.tail_floor sends once the apply is done
    m = min(per, render.ScalingBounds.from_requests(doc.get("requests", [])).max)
    then = "" if m == n else f", then min copies {m} once it is done,"
    return {
        "n": n,
        "one": one,
        "the": "the copy" if n == 1 else "the copies",
        "s": "s" if n == 1 else "",
        "m": m,
        "then": then,
        "never": "the copy never scales" if m == 1 else "the copies never scale",  # what the tail holds: m
    }


def hold_line(doc: dict) -> str | None:
    """What a plan's hold or release does, in words (the resources only say `update scalable-target`); None
    without one. start's plan has both; a deploy has a release when a killed start left its hold (N5), and both
    around an update in place, whose `rollback` step only it has (Task 17A: its own words, never start's)."""
    steps_all, words = {r.get("step") for r in doc.get("resources", [])}, hold_words(doc)
    if "release-at" in steps_all:  # a hold through the idle tail (2026-10-17)
        tail = doc.get("idle_tail")
        mins = f"{tail['to_zero_copies_s'] / 60:.0f} min" if isinstance(tail, dict) else "the measured minutes"
        wakes = any(r.get("step") == "hold" and r.get("wakes") is True for r in doc.get("resources", []))
        which = "update" if "rollback" in steps_all else "wakes" if wakes else str(doc.get("command"))
        done = DONE_WORDS.get(str(doc.get("command")), "the deploy")
        hold = span_of(doc, "hold_s")
        line = TAIL_HOLD_LINES.get(which + "-held" if hold and which == "start" else which, TAIL_HOLD_LINES["deploy"])
        if not hold:
            return line.format(until=f"until {mins} after {done} is done (the idle tail)", **words)
        longer = isinstance(tail, dict) and tail["to_zero_copies_s"] > doc["hold_s"]  # apply.idle_from_at's max
        span, why = (mins, f"the idle tail, longer than your {hold} hold") if longer else (hold, "your hold")
        usd = plan_cost(doc, doc.get("requests", []))["hold_usd"]
        price = f", about ${usd}" if usd is not None else ""
        line = line.format(until=f"until {span} after {done} is done ({why}){price}", **words)
        return f"{line}; then it scales to zero once it has had no calls for {quiet_of(doc, ROWS)}"
    if "rollback" in steps_all:
        return HOLD_LINES["update"].format(**words)
    # the hold and its release are updates of the scalable target; a model prefix's release is another step (Task 15)
    steps = {r.get("step") for r in doc.get("resources", []) if r.get("kind") == "scalable-target"}
    if "hold" in steps and doc.get("idle") == "off":  # the warm preset: its release keeps min copies 1, never 0
        return WARM_HOLD_LINE.format(**words)
    return next((HOLD_LINES[s].format(**words) for s in ("hold", "release") if s in steps), None)


def _model_rows(p: dict, reqs: list) -> list[tuple]:
    """Each [models] model's (name, engine, GPUs, min copies, max copies), the main model's first; [] for a
    single-model plan or an unknown type. The copies are what the plan sets on the model's own scalable target, else
    its plan doc entry's own bounds (F2), else the main model's."""
    models = [m for m in p.get("models") or [] if isinstance(m, dict)]
    from gpubox import instances

    if not models or p.get("instance_type") not in instances.load():
        return []
    lo, hi = render.ScalingBounds.from_requests(reqs)
    ic = next(
        (
            r.get("request") or {}
            for r in reqs
            if isinstance(r, dict)
            and r.get("kind") == "inference-component"
            and str(r.get("name", "")).endswith("-m0")
            and r.get("action") != "delete"
        ),
        {},
    )
    main = ((ic.get("Specification") or {}).get("ComputeResourceRequirements") or {}).get(
        "NumberOfAcceleratorDevicesRequired"
    )
    whole = lambda x, d: int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else d  # noqa: E731
    rows: list[tuple] = [("main", (p.get("contract") or {}).get("engine"), whole(main, 0), lo, hi)]
    for m in models:
        own = [
            r
            for r in reqs
            if isinstance(r, dict)
            and r.get("kind") == "scalable-target"
            and str(r.get("name", "")).endswith(f"-m{m.get('slot')}")
        ]
        a, b = (
            render.ScalingBounds.from_requests(own)
            if own
            else (whole(number(m.get("min_copies")), lo), whole(number(m.get("max_copies")), hi))
        )
        rows.append((m.get("name"), m.get("engine"), whole(m.get("gpus"), 0), a, b))
    return rows


def _partitions(p: dict, reqs: list) -> tuple[str, list[str], dict[int, str]] | None:
    """MIG (spec 2026-11-09): the instance type, the partitions on each GPU and each IC's partition by slot (0 for one
    model), read from the requests; None without a layout, or with a profile the type's GPU doesn't have."""
    from gpubox import instances

    live = [r for r in reqs if isinstance(r, dict) and r.get("action") != "delete"]
    vs = (request_of(live, "endpoint-config") or {}).get("ProductionVariants")
    v = vs[0] if isinstance(vs, list) and vs and isinstance(vs[0], dict) else {}
    pools = v.get("InstancePools")
    lay = v.get("AcceleratorPartitionLayouts")
    t = (
        pools[0].get("InstanceType")
        if isinstance(pools, list) and pools and isinstance(pools[0], dict)
        else v.get("InstanceType")
    )
    layout = (
        lay[0].get("AcceleratorPartitionTypes") if isinstance(lay, list) and lay and isinstance(lay[0], dict) else []
    )
    known = (instances.partitions_of(t) if isinstance(t, str) and t in instances.load() else None) or ((0, 0), {})
    ok = lambda x: isinstance(x, str) and x in known[1]  # noqa: E731
    if not isinstance(layout, list) or not layout or not all(ok(x) for x in layout):
        return None
    each: dict[int, str] = {}
    for r in live:
        if r.get("kind") == "inference-component":
            req = r.get("request")
            spec = (req.get("Specification") if isinstance(req, dict) else None) or {}
            part = (spec.get("ComputeResourceRequirements") or {}).get("AcceleratorPartitionType")
            if not ok(part):
                return None
            each[render.slot_of(str(p.get("deployment")), str(r.get("name"))) or 0] = str(part)
    return str(t), layout, each


def _models(p: dict, reqs: list) -> list[tuple[str, str]]:
    """Part D's [models] lines (escaped): each model's engine and GPUs out of the instance's, with each model's copies
    when one has its own `scale` (F2), then the one instance's rate, billed whole, split by GPUs with the unused share
    (by partitions' compute units with MIG, an estimate; card.lines.partition_lines has the layout). None for a
    single-model plan."""
    from gpubox import instances

    rows = _model_rows(p, reqs)
    parts = _partitions(p, reqs)
    if not rows:
        return []
    total = instances.gpu_count(p["instance_type"])
    own = any("max_copies" in m for m in p["models"] if isinstance(m, dict))
    slots = [0, *(x if isinstance(x := m.get("slot"), int) else 0 for m in p["models"] if isinstance(m, dict))]
    where = [
        f"a {parts[2].get(s)} partition" if parts else f"{r[2]} of {total} GPUs"
        for s, r in zip(slots, rows, strict=False)
    ]
    out = [
        ("  model:     ", f"{_s(n)}: {_s(e)}, {w}" + (f", {a} to {b} copies" if own else ""))
        for (n, e, _, a, b), w in zip(rows, where, strict=False)
    ]
    price = p.get("price_per_hour")
    usd = number(price.get("usd")) if isinstance(price, dict) else None
    if usd is None or not total:
        return [*out, ("  shares:    ", "the instance is billed whole, rate unknown")]
    if parts:  # MIG: the instance rate x a model's partitions' compute units / the instance's (AWS bills it whole)
        units = [instances.partition_units(parts[0], str(parts[2].get(s)))[::2] for s in slots]
        used = [b * c for (*_, b), (c, _) in zip(rows, units, strict=False)]
        whole = total * units[0][1]
        shares = [f"{_s(n)} ${usd * u / whole:.3f}/h" for (n, *_), u in zip(rows, used, strict=False)]
        split = f"{', '.join(shares)}, unused ${usd * max(0, whole - sum(used)) / whole:.3f}/h"
        return [*out, ("  shares:    ", f"estimate, instance billed whole ${_s(usd)}/h: {split}")]
    shares = [f"{_s(n)} ${usd * g / total:.3f}/h" for n, _, g, *_ in rows]
    unused = max(0, total - sum(g for _, _, g, *_ in rows))
    split = f"{', '.join(shares)}, unused ${usd * unused / total:.3f}/h"
    return [*out, ("  shares:    ", f"instance billed whole ${_s(usd)}/h: {split}")]


class SageMakerRows:
    """SageMaker's CardRows: the copies its scalable target sets and the instances they take, its warm window (S4's
    gate, render.WINDOW_ENABLED), its [models] shares, and its idle, wake and hold notes."""

    reply_cap_s = REPLY_CAP_S
    idle_minutes = render.IDLE_PERIODS_DEFAULT

    def cost(self, p: dict, reqs: list) -> TargetCost:
        from gpubox import instances
        from gpubox.targets import WARMS

        warm_s, itype = p.get("warm_s"), p.get("instance_type")
        warms, idles = p.get("command") in WARMS, p.get("command") == "idle"
        # window_s: the window this plan puts, in seconds; windowed: a deploy or a start that can have one (the card
        # says its window, "none" included), never an always-warm copy (idle = "off")
        gpu, window_s, windowed = False, None, False
        if p.get("target") == TargetName.SAGEMAKER:
            allowed = instances.load()
            gpu = isinstance(itype, str) and itype in allowed and allowed[itype].gpu is not None
            window_s = number(warm_s) if warms and render.WINDOW_ENABLED else None
            # an `idle on` asks for no copy: its card prints the window it puts, with no "about $" figure built on a
            # first 200
            windowed = (
                (warms and p.get("idle") != "off") or (idles and p.get("idle") == "on" and warm_s is not None)
            ) and render.WINDOW_ENABLED
        lo, hi = render.ScalingBounds.from_requests(reqs)
        per = per_of(p)
        nlo, nhi = render.instances_for(lo, per), render.instances_for(hi, per)  # the instance bills whole: those
        if any(isinstance(m, dict) and "max_copies" in m for m in p.get("models") or []) and (
            rows := _model_rows(p, reqs)
        ):
            count = instances.gpu_count(str(itype))  # F2: the models' own copies by GPUs (render.models_nodes)
            nlo = render.models_nodes([(a, g) for *_, g, a, _ in rows], count)
            nhi = render.models_nodes([(b, g) for *_, g, _, b in rows], count)
        return TargetCost(
            copies=(lo, hi),
            instances=(nlo, nhi),
            gpu=gpu,
            window_s=window_s,
            windowed=bool(windowed),
            models=tuple(_models(p, reqs)),
        )

    def extra_lines(self, p: dict) -> list[str]:
        """The idle tail (none for an always-warm copy: idle = off, never released on a tail), the wake and its
        window (S5's and S4's committed evidence, C14), and a hold or a release."""
        always = p.get("idle") == "off" and p.get("command") in {"deploy", "start", "idle", "benchmark"}
        lines = [idle_line(p) if tail_of(p) and not always else None, wake_line(p), hold_line(p)]
        return [x for x in lines if x]


ROWS = SageMakerRows()
