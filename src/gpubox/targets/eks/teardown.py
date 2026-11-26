"""The EKS down (M4 plan Task 7), from the ledger alone: the RayService, then S3 mode's ServiceAccount (only once the
RayService's pods are gone, which run as it), then the code ConfigMap, each deleted and verified NotFound before its
`deleted` record, under the plan's pinned context; then S3 mode's blobs, released as SageMaker's down releases them
(its leases first, a blob only when no other holder is left), under the operator session. A RayService KubeRay can't
remove (a finalizer its operator owes) is reported, never forced: gpubox removes no finalizer. The sweep lists what
still carries the deployment's label and deletes none of it: it isn't the ledger's. Plain-EKS nodes are the
cluster's, so the receipt prices nothing."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from gpubox import state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.events import now_ts, parse_ts
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.ship import leases
from gpubox.targets.blobs import blob_request, delete_blob, down_blobs
from gpubox.targets.eks import efa_pool, hyperpod, pod_role, rayservice, render, workload
from gpubox.targets.eks.kube import ARN_RE, account_of, pin, region_of
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.ship import ShipMode
from gpubox.targets.sagemaker import bootstrap, names_lint
from gpubox.targets.sagemaker.teardown import existing_receipt

if TYPE_CHECKING:
    from gpubox.ledger import LedgerState, Resource
    from gpubox.targets.eks.kube import Kube
    from gpubox.targets.sagemaker.aws import OperatorAws

# The RayService (a training run's RayJobs) first: its pods are what bills, and they run as S3 mode's ServiceAccount
# then a gpubox-made cluster's Pod Identity association, policy and role (pod_role), once no pod runs as it
ORDER = (
    "rayjob",
    "rayservice",
    "statefulset",
    *efa_pool.KINDS,
    "service",
    "serviceaccount",
    "configmap",
    *pod_role.KINDS,
)
# a StatefulSet: SGLang's pods (EKS step 1); a node group: the EFA nodes those pods run on, which bill by the
# hour whether a pod is on them or not
BILLABLE = ("rayjob", "rayservice", "raycluster", "statefulset", efa_pool.NODEGROUP)
API = "kubectl:delete"
DEADLINE_S = 600  # interfaces 5.9: object deletes in down
# kube.run's timeout for an apply. A SIGKILLed gpubox leaves its `kubectl apply` running (review M3); its
# --request-timeout (50 s, kube.apply_args) bounds each request, not the command, so this covers the common case.
# shortcut: an update's apply (idle; Task 4's redeploys) writes no intent (the ledger takes none for a live object), so
# down waits for none, and one orphaned past down's deletes would make the RayService again (a later down's sweep lists
# it); upgrade if updates get a ledger record down can wait on
LANDS_S = 60
ALREADY_DOWN = {
    "code": "already-down",
    "message": "nothing was left to delete; this is the receipt of the down that removed it",
}


def down_requests(st: LedgerState, dep: str) -> list[dict]:
    """A delete for each resource the ledger shows as `intent` or `created` and not `deleted`, the RayService first
    (pure: `down --plan` makes no kubectl call), then a release of each blob S3 mode staged (SageMaker's blob_request).
    A kind this build never makes sorts before the blobs, and lint refuses it."""
    reqs = [
        {
            "kind": r.resource_kind,
            "name": r.name,
            "action": "delete",
            "api": pod_role.DELETE.get(r.resource_kind) or efa_pool.DELETE.get(r.resource_kind, API),
            "request": {"kind": r.resource_kind, "name": r.name},
        }
        for r in st.live()
    ]
    reqs = sorted(reqs, key=lambda r: ORDER.index(r["kind"]) if r["kind"] in ORDER else len(ORDER))
    seen = {(b["bucket"], b["prefix"]): b for b in st.blobs}
    return reqs + [blob_request(b.get("role", "weights"), bk, pfx, dep) for (bk, pfx), b in seen.items()]


def blob_requests(reqs: list[dict]) -> list[dict]:
    return [r for r in reqs if r["kind"] in leases.BLOB_KINDS and str(r.get("api")).startswith("s3:")]


def runs_requests(reqs: list[dict]) -> list[dict]:
    """down --purge's delete of a training run's outputs, and an SGLang Ray Serve deployment's leftover job results
    (sagemaker.render.delete_request's `runs` and `jobs`). Both are a prefix delete this down applies with
    delete_blob, and the card shows each as a row of its own."""
    return [r for r in reqs if r["kind"] in {"runs", "jobs"}]


def jobs_name(where: dict, dep: str) -> str:
    """Where an SGLang Ray Serve deployment's job results land (render.jobs_prefix, in the gpubox bucket of the
    cluster's own account). A job that ends normally deletes its own; one that failed, timed out or was interrupted
    leaves it, and before this nothing removed it (audit 2026-11-17)."""
    return f"s3://gpubox-{where['account']}-{where['region']}/{render.jobs_prefix(dep)}"


def where_of(h: dict) -> dict:
    """The account and region an S3 mode down releases its blobs in (pure): its cluster ARN's, the account S3 mode
    required the person's session to be in (ship.PodIdentity.mode)."""
    arn = str(h.get("cluster_arn", ""))
    return {"account": account_of(arn), "region": region_of(arn)}


def lint(reqs: list[dict], dep: str, *, account: str | None = None, region: str | None = None) -> None:
    """Each request deletes exactly this deployment's own RayService, ServiceAccount or code ConfigMap (names_lint's
    rule, exact: a sibling whose ID starts with this one's has other names), or releases a blob of its own in the
    plan's account and region (names_lint.check), so a planted ledger can't name another object."""
    own = {
        "rayservice": render.rayservice_name(dep),
        "statefulset": render.rayservice_name(dep),
        "service": render.rayservice_name(dep),
        "serviceaccount": render.rayservice_name(dep),
        "configmap": render.code_name(dep),
        **pod_role.names(dep),
        **efa_pool.names(dep),
    }
    if blobs := blob_requests(reqs) + runs_requests(reqs):
        if account is None or region is None:
            raise GpuboxError(
                "preflight",
                "lint",
                f"the ledger names {len(blobs)} blobs of {dep}'s, and the plan names "
                "no AWS account and region to release them in",
                f"plan it again: gpubox down -d {dep}",
            )
        names_lint.check(blobs, dep, account=account, region=region)
    for r in (x for x in reqs if x not in blobs):
        kind, name = r["kind"], r["name"]
        job = kind == "rayjob" and (m := render.JOB_NAME.fullmatch(str(name))) is not None and m["dep"] == dep
        ok = (
            isinstance(kind, str)
            and (job or own.get(kind) == name)
            and r["api"] == (pod_role.DELETE.get(kind) or efa_pool.DELETE.get(kind, API))
            and r["request"] == {"kind": kind, "name": name}
        )
        if not ok:
            raise GpuboxError(
                "preflight",
                "lint",
                f"the ledger names {shown(str(kind))} {shown(str(name))}, which isn't one of {dep}'s objects",
                "gpubox deletes only the RayService, RayJobs or StatefulSet and its Service, the ServiceAccount, "
                "ConfigMap and Pod Identity role it made; remove anything else yourself, if it is yours",
            )


def stuck(alive: list[dict], dep: str, seconds: float) -> GpuboxError:
    """What still exists past the deadline (pure): the RayService with its finalizers, else what lingers."""
    for obj in alive:
        if obj.get("kind") == "RayService":
            held = ", ".join(obj["metadata"].get("finalizers") or []) or "none listed"
            return GpuboxError(
                "teardown",
                "finalizer-stuck",
                f"the RayService is still there {seconds:.0f} s after "
                f"its delete, held by finalizers: {held}; its pods keep billing",
                "the KubeRay "
                "operator removes it; ask your cluster admin to check the operator; gpubox never "
                "removes finalizers",
            )
    names = ", ".join(f"{o.get('kind', 'object')}/{o['metadata']['name']}" for o in alive)
    return GpuboxError(
        "teardown",
        "leftovers",
        f"{names} still exist {seconds:.0f} s after the RayService's delete",
        f"KubeRay removes them; ask your cluster admin to check the operator and the nodes, then run "
        f"gpubox down -d {dep} again",
    )


def sweep_selectors(
    dep: str, *, accounts: bool = True, jobs: bool = False, sglang: bool = False
) -> tuple[tuple[str, str], ...]:
    """What down's sweep lists (pure). ServiceAccounts only with `accounts` (S3 mode's, or one the ledger holds): a
    ConfigMap mode down needs no right beyond preflight.RIGHTS, which have no ServiceAccount read. A benchmark's client
    pod (bench.client_pod) is named only if a killed run left it (its deadline stopped it; the next run replaces it).
    `jobs`: a training run's, whose RayJobs and their RayClusters carry its label (KubeRay copies the RayJob's).
    `sglang`: an SGLang deployment's (EKS step 1): its StatefulSet, pods and headless Service, no KubeRay object."""
    if sglang:
        return (
            ("statefulset", f"gpubox/deployment={dep}"),
            ("pod", f"gpubox/deployment={dep}"),
            ("service", f"gpubox/deployment={dep}"),
            *((("serviceaccount", f"gpubox/deployment={dep}"),) if accounts else ()),
            ("configmap", f"gpubox/deployment={dep}"),
        )
    if jobs:
        return (
            ("rayjob", f"gpubox/deployment={dep}"),
            ("raycluster", f"gpubox/deployment={dep}"),
            ("serviceaccount", f"gpubox/deployment={dep}"),
            ("configmap", f"gpubox/deployment={dep}"),
        )
    return (
        ("rayservice", f"gpubox/deployment={dep}"),
        ("raycluster", f"ray.io/originated-from-cr-name={render.rayservice_name(dep)}"),
        *((("serviceaccount", f"gpubox/deployment={dep}"),) if accounts else ()),
        ("configmap", f"gpubox/deployment={dep}"),
        ("pod", f"gpubox/benchmark={dep}"),
    )


def has_accounts(plan: dict) -> bool:
    """Whether a down plan's deployment may have a ServiceAccount (pure): S3 mode, or the ledger recorded one."""
    return plan.get("ship_mode") == ShipMode.S3 or any(r["kind"] == "serviceaccount" for r in plan["requests"])


GPUS_KEY = "worker_gpus"  # the ledger setting a down records, so a second down after a down-incomplete still counts


def receipt_args(last: dict | None, plan: dict, st: LedgerState) -> dict:
    """receipt's `gpus` and `hyperpod` (pure): the worker GPUs of the last applied plan's RayService (`last`,
    plan.json before this down replaces it), else the count an earlier down recorded (GPUS_KEY); HyperPod when the
    plan or the ledger's newest deploy, start or idle names a HyperPod cluster."""
    rs = next(
        (
            r["request"]
            for r in (last or {}).get("requests") or []
            if r["kind"] == "rayservice" and r.get("action") != "delete"
        ),
        None,
    )
    gpus = RayServiceView(rs).worker_gpus if rs else int(st.settings.get(GPUS_KEY) or 0)
    return {"gpus": gpus, "hyperpod": bool(plan.get("hyperpod_arn") or hyperpod.header_of(st).get("hyperpod_arn"))}


def receipt(st: LedgerState, left: list[dict], *, gpus: int = 0, hyperpod: bool = False) -> dict:
    """The receipt document (pure): everything the generation's ledger shows deleted, what the sweep found, no price
    (the nodes are the cluster's), and the window from the header's time to now. On HyperPod with a GPU worker,
    `gpu_hours`: an upper bound, the window's hours x the worker's `gpus` (workers scale to zero; M4c ruling 44)."""
    deleted = [{"kind": r.resource_kind, "name": r.name} for r in st.resources.values() if r.status == "deleted"]
    start, end = (st.header or {}).get("ts"), now_ts()
    rec: dict = {"v": 1, "deleted": deleted, "leftovers": left, "usd": "unknown", "window": {"from": start, "to": end}}
    if hyperpod and gpus and start:
        rec["gpu_hours"] = round((parse_ts(end) - parse_ts(start)).total_seconds() / 3600 * gpus, 2)
    return rec


def detail(rec: dict) -> dict:
    """The receipt phase's event detail (pure): counts only; `usd` is a string here and PHASE_DETAIL types it a number."""
    return {
        "deleted": len(rec["deleted"]),
        "leftovers": len(rec["leftovers"]),
        "billable": sum(x["kind"] in BILLABLE for x in rec["leftovers"]),
    }


def ours_left(clusters: list[dict], pods: list[dict], stranger: str | None) -> list[dict]:
    """The RayClusters and pods a RayService delete still waits on (pure): with `stranger` (the UID of a same-named
    RayService that isn't the ledger's), none that it owns, nor their pods, though they carry the same names (review
    M4: down would wait out its deadline on them, and gpubox deleted nothing of theirs)."""
    theirs = {
        _name(c)
        for c in clusters
        if stranger and any(o.get("uid") == stranger for o in c["metadata"].get("ownerReferences") or [])
    }
    return [c for c in clusters if _name(c) not in theirs] + [
        p for p in pods if (p["metadata"].get("labels") or {}).get("ray.io/cluster") not in theirs
    ]


def _name(obj: dict) -> str:
    return obj["metadata"]["name"]


def _alive(kube: Kube, kind: str, name: str, dep: str, *, stranger: str | None = None) -> list[dict]:
    """What still exists of the object: a RayService with its RayClusters and pods, which are what bills. With
    `stranger`, the same-named object is someone else's, so only what the ledger's own left behind counts."""
    obj = None if stranger else kube.get(kind, name)
    found = [obj] if obj else []
    if kind == "statefulset":  # SGLang's: its pods, which are what bills
        found += [] if stranger else kube.items("pods", f"gpubox/deployment={dep}")
    if kind in {"rayservice", "rayjob"}:
        pods = kube.items("pods", f"gpubox/deployment={dep}")
        if kind == "rayjob":  # its own RayCluster's and submitter's pods, all named <job>-...: never another run's
            pods = [p for p in pods if _name(p).startswith(f"{name}-")]
        found += ours_left(kube.items("raycluster", f"ray.io/originated-from-cr-name={name}"), pods, stranger)
    return found


def lands_in(records: list[dict], kind: str, name: str, now: datetime) -> float:
    """Seconds until a `kubectl apply` of the object that a killed gpubox began can no longer land (pure): when the
    ledger's last record for it is an `intent` (no `created` followed), what is left of LANDS_S since that intent;
    else 0. Before then, a NotFound isn't yet proof that it's gone."""
    mine = [r for r in records if r.get("resource_kind") == kind and r.get("name") == name]
    if not mine or mine[-1]["kind"] != "intent":
        return 0.0
    return max(0.0, LANDS_S - (now - parse_ts(mine[-1]["ts"])).total_seconds())


def ours(obj: dict, dep: str, res: Resource | None) -> bool:
    """Whether a live object is the ledger's (pure): it carries this deployment's label, and the UID the ledger
    recorded when it did (an `intent` records none)."""
    meta = obj["metadata"]
    uid = res.ref.get("uid") if res else None
    return (meta.get("labels") or {}).get("gpubox/deployment") == dep and uid in {None, meta.get("uid")}


def delete(kube: Kube, ledger: Ledger, plan: dict, r: dict, deadline_s: float) -> dict | None:
    """Delete, wait until it is NotFound (a RayService: its pods too), then `deleted`; each step on the pinned cluster.
    A same-named object that isn't the ledger's is left alone and returned (the ledger's own is gone)."""
    dep, kind, name = plan["deployment"], r["kind"], r["name"]
    time.sleep(lands_in(ledger.records(), kind, name, datetime.now(timezone.utc)))  # a killed apply's last chance
    pin(plan["context"], plan)
    obj = kube.get(kind, name)
    mine = not obj or ours(obj, dep, ledger.replay().resources.get((kind, name)))
    if mine:
        kube.delete(kind, name)
    stranger = None if mine else obj["metadata"].get("uid")
    start = time.monotonic()
    alive, ok = rayservice.poll(
        lambda: _alive(kube, kind, name, dep, stranger=stranger), lambda a: not a, start + deadline_s
    )
    if not ok:
        raise stuck(alive, dep, time.monotonic() - start)
    pin(plan["context"], plan)
    ledger.append("deleted", resource_kind=kind, name=name)
    return None if mine else {"kind": kind, "name": name}


def unique(found: list[dict]) -> list[dict]:
    """The sweep's and the strangers' entries once each, in order (pure)."""
    return list({(x["kind"], x["name"]): x for x in found}.values())


def settle(fresh: dict, old: dict | None, nothing_to_do: bool) -> dict | None:
    """The receipt of the down that finished it, with the `already-down` warning, when this down had nothing to delete
    and found nothing left and that receipt left nothing either (else a stranger since removed would never clear);
    None: write the fresh one."""
    if nothing_to_do and not fresh["leftovers"] and old and not old["leftovers"]:
        return {**old, "warnings": [ALREADY_DOWN]}
    return None


def admin_role_note(plan: dict) -> dict | None:
    """S3 mode on a cluster gpubox didn't make (no Pod Identity requests in the down): the role, its policy and its
    association are an admin's (bootstrap print --eks), so down leaves them and gives the admin's lines (pure; trial
    23). None otherwise."""
    m = ARN_RE.match(str(plan.get("cluster_arn", "")))
    if m is None or not blob_requests(plan["requests"]) or pod_role.planned(plan):
        return None
    lines = bootstrap.eks_remove(m["region"], m["name"], plan["namespace"], plan["deployment"])
    return {
        "code": "pod-identity-stays",
        "message": f"the Pod Identity role {render.eks_role(plan['deployment'])}, its policy and its association "
        "stay: an admin made them, so gpubox doesn't delete them. The admin removes them with: " + "; ".join(lines),
    }


def down(plan: dict, emit, *, kube: Kube, deadline_s: float = DEADLINE_S, aws: OperatorAws | None = None) -> dict:
    """The approved down. Any failure, Ctrl-C included, leaves the deployment down-incomplete; a second `down` plans
    what the ledger still shows and finishes. `aws`: the operator session S3 mode's blobs are released under."""
    dep = plan["deployment"]
    lint(plan["requests"], dep, account=plan.get("account"), region=plan.get("region"))
    ledger, phases = Ledger(state.ledger_path(dep)), Phases(emit)
    args = receipt_args(state.last_plan(dep), plan, ledger.replay())  # before this down's plan replaces plan.json
    try:
        workload.record(ledger, plan)
        if args["gpus"] and ledger.replay().settings.get(GPUS_KEY) != args["gpus"]:
            ledger.append("setting", key=GPUS_KEY, value=args["gpus"])
        state.atomic_write_json(state.plan_path(dep), plan)
        strangers: list[dict] = []
        blobs, released = blob_requests(plan["requests"]), []
        for phase, kinds in (
            ("down-stop-billing", ("rayjob", "rayservice", "statefulset", *efa_pool.KINDS)),
            ("down-delete", ("service", "serviceaccount", "configmap", *pod_role.KINDS)),
        ):
            with phases.run(phase) as out:
                mine = [r for r in plan["requests"] if r["kind"] in kinds]
                roles = pod_role.PodRoles(plan, ledger) if pod_role.planned({"requests": mine}) else None
                pools = efa_pool.EfaPools(plan, ledger) if efa_pool.planned({"requests": mine}) else None
                if roles is not None:  # a killed apply's probe pod: none may run as the role once it is gone
                    pod_role.drop_probes(kube, dep)
                strangers += [
                    x
                    for r in mine
                    if (
                        x := roles.delete(r)
                        if roles is not None and r["kind"] in pod_role.KINDS
                        else pools.delete(r)
                        if pools is not None and r["kind"] in efa_pool.KINDS
                        else delete(kube, ledger, plan, r, deadline_s)
                    )
                ]
                if phase == "down-delete" and blobs:
                    released, kept = down_blobs(aws, dep, blobs)
                    out["kept"] = len(kept)
                if phase == "down-delete" and aws is not None:  # --purge: the run outputs, no other's prefix
                    released += [
                        {"kind": r["kind"], "name": r["name"]}
                        for r in runs_requests(plan["requests"])
                        if delete_blob(aws.client("s3"), r) == "deleted"
                    ]
                out["deleted"] = len(mine) + len(released)
        with phases.run("down-sweep") as out:
            pin(plan["context"], plan)
            sglang = any(k == "statefulset" for k, _ in ledger.replay().resources)
            swept = sweep_selectors(
                dep, accounts=has_accounts(plan), jobs=plan.get("target") == TargetName.EKS_TRAINING, sglang=sglang
            )
            left = [{"kind": k, "name": i["metadata"]["name"]} for k, sel in swept for i in kube.items(k, sel)]
            left = unique(left + strangers)
            out["leftovers"] = len(left)
        rec = receipt(ledger.replay(), left, **args)
        rec["deleted"] = [x for x in rec["deleted"] if x not in strangers] + released  # the ledger's own was gone
        if note := admin_role_note(plan):
            rec["warnings"] = [*rec.get("warnings", []), note]
        if again := settle(rec, existing_receipt(dep), not plan["requests"]):
            rec = again
        else:
            state.atomic_write_json(state.receipt_path(dep), rec)
        with phases.run("receipt") as out:
            out.update(detail(rec))
            if out["billable"]:
                raise GpuboxError(
                    "teardown",
                    "leftovers",
                    "a RayService or RayCluster that isn't the ledger's still "
                    f"carries the deployment's label: {', '.join(x['name'] for x in left)}",
                    "gpubox deletes only what it made; remove it yourself if it is yours to remove",
                )
    except BaseException:
        state.update_deployment(dep, state="down-incomplete")
        raise
    state.update_deployment(dep, state="deleted")
    return {"command": "down", "deployment": dep, "target": TargetName.EKS, "receipt": rec}
