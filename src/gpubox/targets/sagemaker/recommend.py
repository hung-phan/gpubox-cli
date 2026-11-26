"""The recommender v0 (perf design 9; pd:121; design 3.3): 3-4 instance rows for a deployment, ranked in code with no AWS
call, every number labelled. Non-LLM: vLLM's sizing stays in contracts/sizing.py. `gpubox recommend --benchmark` files
a consent-gated plan that measures what is deployed with gpubox's own client-side load (bench.py; AWS Inference
Recommender is a no-go): its numbers go in the document's `benchmark` block, never in these rows.

A row is feasible when its type serves the deployment's engine (`engine_problem`: plan's own select rules, per type),
holds the model (instances.fit) and has quota (`quota_of`: the checks plan already read; "unknown" without them).
Infeasible rows still appear, last, each with its failing checks (in plan, whose walk drops the types that fail the
fit or engine checks, only a quota can fail)."""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from gpubox import instances
from gpubox.card.cost import (  # WAKE_S: M0 (b) on ml.c6i.xlarge (TEI), M0 (j) on ml.g6.xlarge (vLLM)
    HOURS_PER_MONTH,
    WAKE_S,
)
from gpubox.targets.sagemaker.lifecycle import idle_tail_for

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

EVIDENCE = ("measured", "AWS-published", "estimate", "unknown")
# The (instance type, engine) pairs whose first 200 was timed on real SageMaker, and where (docs/spikes/
# 2026-10-11-m0-results.md): M0 (b) is TEI's CPU image on ml.c6i.xlarge (a small embedding model, through the 60 s wake alarm), M0 (j)
# the vLLM image on ml.g6.xlarge. Any other pair (another type, another engine, an app's own code) is an estimate: the
# same accelerator's number carried over, and the row's `start_basis` says so. A T2 or spike that times another pair
# adds it here.
MEASURED_SOURCES = {
    ("ml.c6i.xlarge", "tei"): "timed with TEI on ml.c6i.xlarge",
    ("ml.g6.xlarge", "vllm"): "timed with vLLM on ml.g6.xlarge",
}
MEASURED = frozenset(MEASURED_SOURCES)
# user-facing (trial 2, 2026-11-03): no milestone names; the sources are in the comment above
BASIS = {"cpu": "timed with TEI on ml.c6i.xlarge", "gpu": "timed with vLLM on ml.g6.xlarge"}
DEMO_IDLE = "$0 once billing stops, about {} min after the last call (the idle tail); calls bill the rate"
WARM_IDLE = "AWS's list rate while it stays up; per month, that rate x 730 hours (it never scales to zero)"
WARM_REASON = "the pick, kept warm: no cold start, and it bills every hour"


@dataclass(frozen=True)
class Row:
    """One instance row. Each number has its own label (pd:121): the price is AWS's list price, the fit an estimate
    (unknown with no model to size), the time to the first 200 measured only for a (type, engine) in `measured`. A warm
    row has no first 200 to time (None, no label) and carries what keeping it up bills instead."""

    instance_type: str
    accelerator: str
    preset: str
    usd_per_hour: float
    fits: bool
    reason: str
    first_200_s: int | None
    price_evidence: str
    fit_evidence: str
    start_evidence: str | None
    feasible: bool = True
    quota: str = "unknown"  # ok | fail | unknown (no quota read: gpubox recommend has no credentials)
    idle_usd_per_hour: float = 0.0  # what an idle copy bills: a warm row's list rate, a demo row's 0 (idle_basis)
    idle_usd_per_month: float = 0.0
    idle_hour_evidence: str = (
        "estimate"  # a warm row's rate is AWS's list price; a demo row's 0 is a claim about scaling
    )
    idle_month_evidence: str = "estimate"  # the list rate x 730 hours
    idle_basis: str = ""  # rank sets it: DEMO_IDLE with the type's idle tail, or WARM_IDLE
    start_basis: str = ""  # where the first 200 comes from
    price_source: str = ""  # instances.price's source and date: the rate's region and as_of
    price_as_of: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def rank(
    *,
    goal: str,
    region: str,
    accelerator_hint: str,
    run_bytes_of: Callable[[str], int],
    fit_of: Callable[[str], dict],
    measured: frozenset[tuple[str, str]],
    engine: str = "",
    engine_problem: Callable[[str], str] | None = None,
    quota_of: Callable[[str], dict | None] | None = None,
    types: Sequence[str] | None = None,
) -> list[Row]:
    """The catalog's types plan may pick with nothing named (instances.picks: a GPU below compute capability 8.0 is
    plan's only when gpubox.toml or --instance-type names it, decision B, and only vLLM's Graviton image runs on an
    arm64 host, which the recommender doesn't rank), so neither is a row the recommender offers.
    Pure: no AWS call. `engine_problem(type)` is "" when the type serves the deployment's engine, else why not;
    `quota_of(type)` is the quota check plan read for it (preflight.quota_check) or None. `types`: the ones plan's walk
    left, best first (instance_walk.InstanceWalk.pick), in place of those. `fit_of(type)`: plan's fit check for it (instance_walk.copy_fit: over the
    GPUs a copy reserves, gpubox.toml's `gpus`). A region that offers none gets no rows."""
    out = []
    for t in instances.picks() if types is None else types:
        if not instances.offered(t, region):  # a type the region lacks is no row
            continue
        acc = "gpu" if instances.load()[t].gpu else "cpu"
        run = run_bytes_of(t)
        fit = fit_of(t)
        price = instances.price(t, region)
        short = not fit["ok"] and not fit["have_gb"]  # fewer GPUs than `gpus` asks (copy_fit): known without a model
        unknown_fit = run <= 0 and not short  # a blank app: its code's memory is unknown, not 0 GB
        wrong = engine_problem(t) if engine_problem else ""
        check = quota_of(t) if quota_of else None
        quota = "unknown" if check is None else ("ok" if check["ok"] else "fail")
        # every failing check, in a fixed order: fit, engine, quota; what holds only when none fails
        failed = []
        if not unknown_fit and not fit["ok"]:
            need = f"needs {fit['need_gb']} GB, " if run > 0 else ""
            failed.append(f"too small: {need}has {fit['have_gb']} GB of {fit['against']}")
        if wrong:
            failed.append(wrong)
        if quota == "fail":
            failed.append(f"no quota: {check['name']} has {check['available']} free, needs {check['needed']}")  # pyrefly: ignore[unsupported-operation]
        if failed:
            why = "; ".join(failed)
        elif unknown_fit:
            why = f"fit unknown: no model to size ({fit['have_gb']} GB of {fit['against']})"
        else:
            why = f"fits ({fit['need_gb']} of {fit['have_gb']} GB of {fit['against']})"
        pair = (t, engine) in measured
        tail = idle_tail_for(t)
        out.append(
            Row(
                t,
                acc,
                "demo",
                float(price["usd"]),
                bool(fit["ok"]) or unknown_fit,
                why,
                WAKE_S[acc],
                "AWS-published",
                "unknown" if unknown_fit else "estimate",
                "measured" if pair else "estimate",
                feasible=not wrong and (bool(fit["ok"]) or unknown_fit) and quota != "fail",
                quota=quota,
                start_basis=MEASURED_SOURCES[t, engine]
                if pair
                else f"{BASIS[acc]}, carried over to {t} with {engine or 'your code'}",
                price_source=price["source"],
                price_as_of=price["as_of"],
                idle_basis=DEMO_IDLE.format(round(tail["to_zero_instances_s"] / 60) if isinstance(tail, dict) else "?"),
            )
        )

    ranked = sorted(out, key=lambda r: (not r.feasible, *order(goal, accelerator_hint, r.accelerator, r.usd_per_hour)))
    if ranked and ranked[0].feasible:  # the pick plus a warm variant of it: the 2nd row prices keeping a copy
        p = ranked[0]
        warm = dataclasses.replace(
            p,
            preset="warm",
            reason=WARM_REASON,
            first_200_s=None,
            start_evidence=None,
            start_basis="no cold start",
            idle_usd_per_hour=p.usd_per_hour,
            idle_usd_per_month=round(p.usd_per_hour * HOURS_PER_MONTH, 2),
            idle_hour_evidence="AWS-published",
            idle_month_evidence="estimate",
            idle_basis=WARM_IDLE,
        )
        ranked.insert(1, warm)
    return with_other_accelerator(ranked)[:ROWS_SHOWN]


ROWS_SHOWN = 4


def with_other_accelerator(ranked: list[Row]) -> list[Row]:
    """`ranked` with one feasible row of the other accelerator inside the first ROWS_SHOWN, if the list has one
    (pure, order otherwise kept).

    The rows the person sees used to be the first four, and the sort puts the hinted accelerator first, so four cheap
    CPU rows hid every GPU row. A cold-start trial (2026-11-19) asked for an image model "it needs a GPU", `init`
    chose CPU for it, and the ranking tool then showed four CPU types and no note -- the one question it exists to
    answer. The last shown slot goes to the other class instead, so the choice is visible and priced; where that
    class cannot serve the deployment at all (vLLM has no CPU image) its rows are infeasible, so nothing changes.
    """
    shown = ranked[:ROWS_SHOWN]
    if not shown:
        return ranked
    classes = {r.accelerator for r in shown}
    if len(classes) > 1:
        return ranked
    other = next((r for r in ranked[ROWS_SHOWN:] if r.feasible and r.accelerator not in classes), None)
    return [*shown[: ROWS_SHOWN - 1], other, *ranked[ROWS_SHOWN:]] if other else ranked


def order(goal: str, accelerator_hint: str, accelerator: str, usd: float) -> tuple:
    """rank's key past feasibility: the goal's accelerator first (for cost, none: the rate is all), then $/h."""
    first = {"cost": usd, "latency": accelerator != "gpu", "throughput": accelerator != "gpu"}
    return (first.get(goal, accelerator != accelerator_hint), usd)


def pick_note(rows: list[Row]) -> str:
    """Why no row can be the pick: each type's failing checks, or that no type is left to rank."""
    why = "; ".join(f"{r.instance_type}: {r.reason}" for r in rows if r.preset == "demo")
    return f"{instances.NO_PICK} on the default allowlist ({why or 'no default type is left after the region, engine and fit checks'})"
