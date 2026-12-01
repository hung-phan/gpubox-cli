"""What gpubox ls, status and logs show, shared by the CLI and gpubox ui: the ls document, the status lines, a log
line and the deployment's log reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import consent, gate, state, targets
from gpubox.card.lines import warning_line
from gpubox.config import TargetName
from gpubox.events import now_ts

if TYPE_CHECKING:
    from datetime import datetime

    from gpubox.targets.base import LogSource

LS_FIELDS = ("target", "app", "model", "template", "state", "app_dir", "account", "region", "context", "namespace")


def ls_doc(now: datetime | None = None, *, every: bool = False) -> dict:
    """`gpubox ls`. A deployment the person took down stays in the index, for its receipt and its history, but it is
    not in the list, because the list would otherwise only grow: `deleted_hidden` counts those and `every` (--all)
    keeps them. One still waiting for an approval is always listed, whatever its state."""
    idx = state.load_index()
    waiting: dict[str, list[dict]] = {}  # the plans still waiting for the person's approval, per deployment
    for rec in consent.list_pending(now):
        held = consent.PendingRecord.from_dict(rec)
        if held.effective_status(now) == consent.RecordStatus.PENDING:
            waiting.setdefault(rec["deployment"], []).append(
                {"command": rec["command"], "expires_at": now_ts(held.expiry())}
            )
    rows = [
        {
            "id": dep,
            **{k: e[k] for k in LS_FIELDS if e.get(k) not in (None, "")},  # noqa: PLR6201  value may be unhashable
            **({"awaiting_approval": waiting[dep]} if dep in waiting else {}),
        }
        for dep, e in sorted(idx["deployments"].items())
    ]
    kept = rows if every else [r for r in rows if r.get("state") != "deleted" or "awaiting_approval" in r]
    return {
        "v": 1,
        "deployments": kept,
        **({"deleted_hidden": len(rows) - len(kept)} if len(kept) != len(rows) else {}),
    }


def _serving_line(doc: dict) -> str | None:
    """`gpubox status --serving`'s line, from the status doc's serving keys (status.serving_part); None without them.
    A refused read that may have woken a copy carries its serving_fix."""
    if "serving_skipped" in doc:
        return f"serving: not read: {doc['serving_skipped']}"
    if "serving_error" in doc and doc.get("serving_fix"):
        return f"serving: the read failed ({doc['serving_error']}): {doc['serving_fix']}"
    if "serving_error" in doc:
        return f"serving: the read failed ({doc['serving_error']}); status itself is unaffected"
    s = doc.get("serving")
    if s is None:
        return None
    parts = [
        f"{what} {s[key]['mean']:g} s (mean of {s[key]['count']})"
        for key, what in (("ttft_s", "time to first token"), ("itl_s", "inter-token latency"))
        if key in s
    ]
    if "waiting" in s:
        parts.append(f"{s['waiting']['now']:g} waiting")
    if "kv_cache_used" in s:
        parts.append(f"KV cache {s['kv_cache_used']['now']:.1%} used")
    since = f"; means since {s['since']}" if {"ttft_s", "itl_s"} & set(s) else ""
    return f"serving: {', '.join(parts) or 'no samples yet'}{since}; from {s['source']}"


def no_lines_note(state: str) -> str:
    """What `gpubox logs` says when the read gave no lines at all. Without this note the command prints nothing, and
    a person cannot tell "no lines" from "it did nothing". `state` is the index's own word for the deployment, ""
    when it has none. The note goes to stderr, so piping the lines to a file still gets only lines."""
    why = "nothing was logged in that window"
    if state == "deleted":
        why = "its log groups went with gpubox down"
    elif state:
        why = f"{why} (it is {state})"
    return f"no log lines: {why}; --since <time> reads further back"


def status_lines(doc: dict, *, cost: bool = True) -> list[str]:
    """Plain `gpubox status`'s lines, unescaped: the state line, a training run's job and eval gate lines, a HyperPod
    deployment's group and node line, a failed deployment's fix (which can quote the app's own failure), then each
    warning (the warm window's, status.window_warnings) and --serving's line. gpubox ui's status route shows them too."""
    line = f"{doc['deployment']}: {doc['state']}"
    # A deployment taken down: what it cost and whether anything was left, in the words `down` used. Without these
    # parts status prints the state alone, though the whole receipt is in --json.
    if rec := doc.get("receipt"):
        parts = [f"{len(rec.get('deleted', []))} removed", f"{len(rec.get('leftovers', []))} left"]
        if cost:  # the CLI has nowhere else for the money; gpubox ui shows it in its own field beside these lines
            usd = rec.get("usd_upper_bound")
            said = f"${usd:.4f} (upper bound)" if isinstance(usd, (int, float)) else "unknown"
            parts.insert(0, f"Cost: {said}")
        line += ". " + ", ".join(parts)
    if "workers" in doc:
        w = doc["workers"]
        line += f", workers {w['ready']} of {w['desired']} ready in {doc['namespace']}"
    if "copies" in doc:
        price = doc.get("price_per_hour")
        rate = f" at ${price['usd']}/h" if isinstance(price, dict) else ""
        line += (
            f", {doc['copies']['current']} of {doc['copies']['desired']} copies, "
            f"{doc['instances']['current']} instances ({doc['instance_type']}{rate})"
        )
    run = []  # a training run's last job and its eval gate: counts and seconds, never a unit
    if j := doc.get("job"):
        billed = "".join(
            f", {j[k]} s {w}" for k, w in (("training_s", "trained"), ("billable_s", "billed")) if j.get(k) is not None
        )
        usd = f" (${j['usd']})" if j.get("usd") is not None else ""
        named = f"job {j['name']}" if j.get("name") else "job"  # the job read: the ledger's last live one
        second = f" ({j['secondary_status']})" if j.get("secondary_status") else ""  # EKS's RayJob has none
        run.append(f"{named}: {j['status']}{second}{billed}{usd}")
    if "gate" in doc:
        run.append(f"eval gate: {gate.line(doc['gate'])}")
    if doc.get("target") == TargetName.CLUSTER:  # a gpubox-made cluster's groups, rate, tunnel and context
        from gpubox.targets.cluster.spec import GPU_POOLS, POOL_TYPES
        from gpubox.targets.eks.kube import shown_context

        hp = doc.get("hyperpod") or {"status": None, "groups": []}
        run += [f"group {g['name']}: {g['running']} of {g['count']} x {g['type']} running" for g in hp["groups"]]
        run += [f"observability add-on: {hp['observability']}"] if hp.get("observability") else []
        run += [f"CloudWatch add-on: {doc['cloudwatch']}"] if doc.get("cloudwatch") else []
        if auto := doc.get("auto"):
            pools = ", ".join(f"{p} ({POOL_TYPES})" if p in GPU_POOLS else p for p in auto["pools"])
            have = ", ".join(f"{k} x {t}" for t, k in auto["instances"].items()) or "none"
            run.append(f"gpubox pools: {pools}; running: {have}")
        hp_state = f", HyperPod {hp['status']}" if "hyperpod" in doc else ""
        run.append(
            f"${doc['usd_per_hour']}/h; stack {doc['stack']}, EKS {doc['eks']}{hp_state}; tunnel {doc['tunnel']}"
            + (
                ""
                if doc["tunnel"] == "up" or doc["state"] == "deleted"
                else f" (gpubox cluster tunnel -d {doc['deployment']})"
            )
        )
        if doc.get("context"):
            run.append(f"kube context: --context {shown_context(doc['context'])}")
    elif hp := doc.get("hyperpod"):  # the worker's HyperPod group and its nodes
        nodes = ", ".join(f"{s} {n}" for s, n in sorted(hp.get("nodes", {}).items())) or "none"
        run.append(
            f"hyperpod: not read ({hp['unread']})"
            if "unread" in hp
            else f"hyperpod {hp['cluster']}: group {hp['group']} ({hp['type']}), nodes {nodes}"
        )
    fix = [f"fix: {doc['fix']}"] if doc.get("fix") else []
    serving = _serving_line(doc)
    warned = [warning_line(w) for w in doc.get("warnings", [])]
    models = []  # a [models] deployment's row per model (status.with_models), the main model's first
    for m in doc.get("models", []):
        name = m["name"] or ("main" if m["slot"] == 0 else f"slot {m['slot']}")
        engine = f"{m['engine']}, " if m.get("engine") else ""
        models.append(f"  {name}: {engine}{m['state']}, {m['copies']['current']} of {m['copies']['desired']} copies")
    return [line, *models, *run, *fix, *warned, *([serving] if serving else [])]


def log_reader(dep: str) -> LogSource:
    """The deployment's container log reader, its target's `logs` (base.LogSource): the pods' on EKS, else
    CloudWatch's. Bedrock's refuses here, before any read; a cluster has none and reads as SageMaker's. All three
    are pinned in tests/unit/test_result_views.py."""
    target = targets.get((state.get_deployment(dep) or {}).get("target", TargetName.SAGEMAKER))
    if (reader := getattr(target, "logs", None)) is not None:
        return reader
    from gpubox.targets.sagemaker.logs import read  # botocore: only once logs are read

    return read


def log_line(entry: dict) -> str:
    """One entry as `gpubox logs` prints it, unescaped; gpubox ui's logs route shows it too."""
    return f"{entry['ts']}  {entry['source']:<8} {entry['message']}"
