"""The plans of what is deployed on EKS (rulings 26 and 27): idle, stop, start and down, from the ledger and
plan.json, with at most one read of the live object."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import yaml

from gpubox import ids, state
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.ledger import HEADER_TARGET_FIELDS
from gpubox.targets.base import Command, PlanContext, TargetPlan
from gpubox.targets.cluster import spec as cluster_spec
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.eks import hyperpod, namespace, pod_role, rayservice, render, sglang, teardown
from gpubox.targets.eks.card import ALREADY_STOPPED, START, STOP, card, for_copy, idle_tail, start_wakes
from gpubox.targets.eks.kube import Kube, pin
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice import identity
from gpubox.targets.eks.ship import mode_fields
from gpubox.targets.eks.workloads import workload_of
from gpubox.targets.sagemaker import render as sm_render

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gpubox.ledger import LedgerState, Resource


def foreign_edit(st: LedgerState, live: dict | None) -> GpuboxError | None:
    """Ruling 38, condition 2 (pure): the live RayService's generation moved past the one gpubox recorded for that
    object, so someone changed it outside gpubox. None at the recorded generation, and with no record for its uid."""
    rec, meta = st.settings.get(rayservice.GENERATION), (live or {}).get("metadata") or {}
    if (
        not isinstance(rec, dict)
        or rec.get("uid") != meta.get("uid")
        or rec.get("generation") == meta.get("generation")
    ):
        return None
    return GpuboxError(
        "preflight",
        "foreign-edit",
        f"someone changed {meta.get('name')} outside gpubox (its generation "
        f"is {meta.get('generation')}, gpubox's was {rec.get('generation')})",
        "re-run gpubox deploy to take it back",
    )


def unrecorded(st: LedgerState, live: dict) -> list[dict]:
    """The generation-unrecorded note when gpubox recorded no generation for the live RayService (a deployment from
    before M4b): the foreign-edit check runs from this plan's apply on."""
    rec = st.settings.get(rayservice.GENERATION)
    if isinstance(rec, dict) and rec.get("uid") == live["metadata"]["uid"]:
        return []
    return [
        {
            "code": "generation-unrecorded",
            "message": f"gpubox has no record of {live['metadata']['name']}'s "
            "generation, so it can't tell whether someone changed it outside gpubox; it checks from this apply on",
        }
    ]


def idle_request(rs: dict, idle: str) -> dict:
    """The deployed RayService request with each gpubox-scaled Serve deployment idling as `idle` says (pure): only
    serveConfigV2 and the spec hash change, so KubeRay applies it in place (ruling 27, Fact K3)."""
    out = copy.deepcopy(rs)
    doc = yaml.safe_load(out["spec"]["serveConfigV2"])
    scaled = render.autoscaling_configs(doc)  # by reference: the deployments' and an LLM's llm_configs' (ruling 35)
    if not scaled:  # an M4a deployment: one always-on worker, and no autoscaler to scale it
        raise GpuboxError(
            "preflight",
            "scaling-not-armed",
            f"{out['metadata']['name']} was deployed before gpubox scaled EKS workers to zero",
            "run gpubox down, then deploy it again",
        )
    # off brings back [scale] min as the deploy rendered it (MIN_COPIES; an older deploy's min, 1 at least), and a
    # deployment's own min_replicas where it set one (F1: OWN_MIN)
    notes = out["metadata"].get("annotations", {})
    kept, mine = notes.get(render.MIN_COPIES, ""), own_mins(notes.get(render.OWN_MIN))
    named = {
        id(d["autoscaling_config"]): f"{a.get('name')}/{d.get('name')}"
        for a in doc.get("applications") or []
        for d in a.get("deployments") or []
        if isinstance(d, dict) and isinstance(d.get("autoscaling_config"), dict)
    }
    for c in scaled:  # the rest is the deploy's, which lint holds to render.scaling
        low = c.get("min_replicas")
        floor = int(kept) if kept.isdigit() else max(low, 1) if type(low) is int else 1
        floor = mine.get(named.get(id(c), ""), floor)
        c["min_replicas"] = 0 if idle == "on" else min(floor, c.get("max_replicas") or floor)
        c["initial_replicas"] = max(c["min_replicas"], 1)
    if idle == "off":  # as render.rayservice: at zero (idle on) the head's proxy takes the waking call
        out["spec"]["excludeHeadPodFromServeSvc"] = True
    else:
        out["spec"].pop("excludeHeadPodFromServeSvc", None)
    out["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    out["metadata"]["annotations"]["gpubox/spec-sha256"] = ids.content_hash(out["spec"])
    return out


def own_mins(raw: object) -> dict[str, int]:
    """render.OWN_MIN's floors (pure): {} for none, and for a value that isn't a JSON map of names to whole numbers
    1 or more (the record is gpubox's own, but an annotation is editable)."""
    try:
        doc = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        return {}
    ok = isinstance(doc, dict) and all(type(v) is int and v >= 1 for v in doc.values())
    return doc if ok else {}


def deployed_rayservice(dep: str) -> tuple[LedgerState, Resource]:
    """What idle, stop and start plan from (FROM_DEPLOYED), from the index and the ledger alone (deployed_ledger), then
    its RayService's record (not-deployed with none). That record `deleted` is a stopped deployment (ruling 26)."""
    st = deployed_ledger(dep)
    if (res := st.resources.get(("rayservice", render.rayservice_name(dep)))) is None:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has no RayService", "run gpubox deploy")
    return st, res


def deployed_ledger(dep: str) -> LedgerState:
    """The ledger of what is deployed, refused as SageMaker's plan_lifecycle refuses a deployment that down removed or
    left half deleted."""
    indexed = (state.get_deployment(dep) or {}).get("state")
    if indexed == "deleted":
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} was taken down (gpubox down)", "deploy it again first (gpubox deploy)"
        )
    if indexed == "down-incomplete":
        raise GpuboxError(
            "preflight",
            "down-incomplete",
            f"{dep}'s last gpubox down didn't finish, so part of it may be deleted already",
            "run gpubox down again to finish the teardown; it resumes from the ledger",
        )
    return DeployedRecord(dep).ledger()


def idle_plan(st: LedgerState, last: dict, live: dict | None, idle: str) -> TargetPlan:
    """The idle plan (pure): plan.json's records (`last`: the deploy's or the last idle's, bundle and weights too) with
    the RayService request idling as `idle` says (idle_request), linted, and the live identity the apply checks again
    (rayservice.check). A foreign edit is refused (ruling 38)."""
    h = st.header or {}
    dep, ns = str(h.get("deployment")), str(h.get("namespace"))
    reqs = records(last, dep)
    rs = EksPlan({"requests": reqs}).request(Kind.RAYSERVICE)
    if live is None:
        raise GpuboxError(
            "preflight",
            "not-deployed",
            f"{rs['name']} isn't in {ns}, though gpubox made it",
            f"gpubox down -d {dep}, then deploy it again",
        )
    if err := foreign_edit(st, live):
        raise err
    rs.update(action="update", request=idle_request(rs["request"], idle), live=identity(live))
    for r in reqs:
        if r["kind"] in {"serviceaccount", "configmap"}:
            r["action"] = "none"
    linted(reqs, dep, ns, h)
    return TargetPlan(
        target_fields=mode_fields(hyperpod.header_of(st), last),
        requests=reqs,
        instance_type=None,
        price_per_hour="unknown",
        idle_tail=idle_tail(rs["request"]),
        warnings=[*card(idle, last.get("wake"), rs["request"]), *unrecorded(st, live)],
        wake=last.get("wake"),
        smoke=last.get("smoke"),
        contract=last.get("contract"),
    )


def records(last: dict, dep: str) -> list[dict]:
    """plan.json's records (`last`: the deploy's or the last idle's: S3 mode's ServiceAccount, the code ConfigMap, the
    RayService, then the bundle and weights; an LLM's RayService and weights), copied for a plan to change (pure),
    without S3 mode's staging (a lifecycle plan applies only to the cluster); not-deployed when its plan applied no
    RayService."""
    reqs = [
        dict(r)
        for r in last.get("requests") or []
        if not str(r.get("api")).startswith("s3:")
        and r.get("kind") not in pod_role.KINDS
        and r.get("api") not in {pod_role.PROBE_API, namespace.API}  # a stop or start makes neither
    ]
    kinds = [r.get("kind") for r in reqs if r.get("api") == "kubectl:apply"]
    if (kinds[1:] if kinds[:1] == ["serviceaccount"] else kinds) not in (["configmap", "rayservice"], ["rayservice"]):
        raise GpuboxError("preflight", "not-deployed", f"{dep}'s last plan applied no RayService", "run gpubox deploy")
    return reqs


def deployed_request(last: dict) -> dict | None:
    """plan.json's (`last`) RayService request as applied, or None when its plan applied none (pure)."""
    return next(
        (
            r["request"]
            for r in last.get("requests") or []
            if r.get("kind") == "rayservice" and r.get("api") == "kubectl:apply"
        ),
        None,
    )


def linted(reqs: list[dict], dep: str, ns: str, h: Mapping) -> None:
    """records()' ServiceAccount, ConfigMap and RayService requests through today's linter and engines lock, S3
    mode's copies against the bucket of the ledger header's cluster (`h`): plan.json is a trust boundary. A refusal
    says to deploy again (an upgrade changes the image or the Ray version)."""
    rs = EksPlan({"requests": reqs}).request(Kind.RAYSERVICE)["request"]
    try:  # plan.json's own class, then the same on both templates (lint): the one the deploy's plan read and approved
        ray = rs["spec"]["rayClusterConfig"]
        pc = ray["headGroupSpec"]["template"]["spec"].get("priorityClassName")
        worker = ray["workerGroupSpecs"][0]["template"]["spec"].get("priorityClassName")
        made = (pc, worker) == tuple(n for n, _ in cluster_spec.PRIORITY_CLASSES.values())
        # gpubox's pools: the head on gpubox-cpu, which only a gpubox-made cluster's render selects
        pooled = (
            ray["headGroupSpec"]["template"]["spec"]["nodeSelector"].get(cluster_spec.NODEPOOL) == cluster_spec.CPU_POOL
        )
    except (KeyError, IndexError, TypeError, AttributeError):
        pc, made, pooled = None, False, False  # lint refuses the shape
    try:  # a gpubox-made cluster's two classes, one per role
        render.lint(
            [r["request"] for r in reqs if r.get("api") == "kubectl:apply"],
            dep,
            ns,
            None if made else pc,
            render.s3_where(str(h.get("cluster_arn"))),
            gpubox_cluster=made,
            pooled=pooled,
        )
    except GpuboxError as e:
        raise GpuboxError(
            e.cls,
            e.code,
            f"the deployed RayService isn't what this gpubox renders: {e.cause}",
            f"an upgrade changes the image or the Ray version: gpubox down -d {dep}, then deploy again",
        ) from None


def s3_objects_missing(dep: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "s3-objects-missing",
        f"{dep}'s ServiceAccount is gone, and its pods run as it to copy from S3",
        "gpubox deploy",
    )


def start_requests(st: LedgerState, last: dict, live: dict | None = None) -> list[dict]:
    """A stopped deployment's start (pure): plan.json's records with the RayService request, byte for byte, as a
    create, and the code ConfigMap reused, which the ledger must still show `created` (not-deployed otherwise),
    linted; S3 mode's ServiceAccount the same (s3-objects-missing), and none of its staging (records). `live`: the
    RayService a start that didn't finish made (its `intent`), adopted as deploy's resume adopts one, when it carries
    the request's spec hash (its action `none`); foreign-edit when it doesn't."""
    h = st.header or {}
    dep, ns = str(h.get("deployment")), str(h.get("namespace"))
    reqs = records(last, dep)
    rs = EksPlan({"requests": reqs}).request(Kind.RAYSERVICE)
    for sa in (r for r in reqs if r["kind"] == "serviceaccount"):
        made = st.resources.get(("serviceaccount", render.rayservice_name(dep)))
        if made is None or made.status != "created":
            raise s3_objects_missing(dep)
        sa["action"] = "none"
    for cm in (r for r in reqs if r["kind"] == "configmap"):  # an LLM has none (ruling 35)
        code = st.resources.get(("configmap", render.code_name(dep)))
        if code is None or code.status != "created":
            raise GpuboxError(
                "preflight",
                "not-deployed",
                f"{dep}'s code ConfigMap is gone, and start reuses it",
                f"run gpubox down -d {dep} to finish the teardown, then deploy it again",
            )
        cm["action"] = "none"
    rs.update(action="create" if live is None else "none", live=identity(live))
    want = rs["request"]["metadata"]["annotations"]["gpubox/spec-sha256"]
    if live is not None and (rs["live"] or {}).get("spec_sha256") != want:
        raise GpuboxError(
            "preflight",
            "foreign-edit",
            f"someone changed {rs['name']} after a start that didn't finish made it",
            "run gpubox stop, then gpubox start",
        )
    linted(reqs, dep, ns, h)
    return reqs


@dataclass(frozen=True)
class DeployedPlanner:
    """The plans of what one deployment has deployed (`ctx`: the command's): idle, stop, start and down. stop and
    start are the deployed workload's (Workload.plan_lifecycle): SGLang's StatefulSet, or the RayService's here."""

    ctx: PlanContext

    @property
    def dep(self) -> str:
        return self.ctx.app.deployment

    def idle(self) -> TargetPlan:
        """`gpubox idle on|off` from what is deployed (deployed_rayservice; a stopped one is refused), then one read of the
        live RayService on the ledger's pinned cluster, and idle_plan over it."""
        dep, idle = self.dep, self.ctx.app.idle
        if sglang.deployed(deployed_ledger(dep)):
            raise GpuboxError(
                "preflight",
                "bad-config",
                f"{dep} runs SGLang as one pod, which never scales to zero by itself",
                "gpubox stop and gpubox start stop and start it",
            )
        st, res = deployed_rayservice(dep)
        if res.status == "deleted":
            raise GpuboxError(
                "preflight", "stopped", f"{dep} is stopped", f"gpubox start first, then gpubox idle {idle}"
            )
        h = st.header or {}  # DeployedRecord.ledger refused a ledger with none
        pin(h["context"], h)
        live = Kube(h["context"], h["namespace"]).get("rayservice", res.name)
        return idle_plan(st, state.last_plan(dep) or {}, live, idle)

    def stop(self) -> TargetPlan:
        """`gpubox stop` with no kubectl call (ruling 26), as the deployed workload plans it."""
        st = deployed_ledger(self.dep)
        return workload_of(st).plan_lifecycle(self, st, Command.STOP)

    def start(self) -> TargetPlan:
        """`gpubox start` as the deployed workload plans it; `start --hold` is refused first: keep warm is
        SageMaker's (2026-10-24), and EKS idles through its Ray Serve settings."""
        if self.ctx.app.hold_s is not None:
            raise GpuboxError(
                "preflight",
                "bad-config",
                "`start --hold` applies only to target sagemaker",
                "run gpubox start without --hold; on EKS, gpubox idle off keeps a worker up",
            )
        st = deployed_ledger(self.dep)
        return workload_of(st).plan_lifecycle(self, st, Command.START)

    def rayservice_stop(self) -> TargetPlan:
        """`gpubox stop` with no kubectl call (ruling 26): what is deployed (deployed_rayservice), then down's delete of
        the RayService alone, linted as down's; none, and already-stopped, once a stop removed it. It carries plan.json's
        smoke and contract, as SageMaker's stop does."""
        dep = self.dep
        st, _res = deployed_rayservice(dep)
        reqs = [r for r in teardown.down_requests(st, dep) if r["kind"] == "rayservice"]
        teardown.lint(reqs, dep)
        last = state.last_plan(dep) or {}
        return TargetPlan(
            target_fields={k: (st.header or {})[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS]},
            requests=reqs,
            instance_type=None,
            price_per_hour="unknown",
            idle_tail="unknown",
            warnings=[STOP if reqs else ALREADY_STOPPED],
            smoke=last.get("smoke"),
            contract=last.get("contract"),
        )

    def rayservice_start(self) -> TargetPlan:
        """`gpubox start` with no kubectl call (ruling 26) but S3 mode's one get of its ServiceAccount: what is deployed
        (deployed_rayservice). Stopped: the RayService again (start_requests). A start that died between the
        RayService's `intent` and `created` resumes, so its one cluster read: what that start made, if anything. Not
        stopped: no request; its smoke wakes a worker at zero. The card says which, then the deployed idle's (card). It
        carries plan.json's wake, smoke and contract."""
        dep, idle = self.dep, self.ctx.app.idle
        st, res = deployed_rayservice(dep)
        last, h = state.last_plan(dep) or {}, st.header or {}
        live = None
        if res.status == "intent":
            pin(h["context"], h)
            live = Kube(h["context"], h["namespace"]).get("rayservice", res.name)
        stopped = res.status != "created"
        first = (
            [for_copy(START, deployed_request(last))]
            if stopped
            else [start_wakes(deployed_request(last))]
            if idle == "on"
            else []
        )
        reqs = start_requests(st, last, live) if stopped else []
        if any(r["kind"] == "serviceaccount" for r in reqs):  # S3 mode: the one get, that its pods' account is live
            pin(h["context"], h)
            if Kube(h["context"], h["namespace"]).get("serviceaccount", render.rayservice_name(dep)) is None:
                raise s3_objects_missing(dep)
        return TargetPlan(
            target_fields=mode_fields(hyperpod.header_of(st), last),
            requests=reqs,
            instance_type=None,
            price_per_hour="unknown",
            idle_tail=idle_tail(deployed_request(last)),
            warnings=[*first, *card(idle, last.get("wake"), deployed_request(last))],
            wake=last.get("wake"),
            smoke=last.get("smoke"),
            contract=last.get("contract"),
        )

    def down(self) -> TargetPlan:
        """From the ledger alone, so `down --plan` makes no kubectl call: the header's cluster pin, and a delete for each
        object the ledger still shows (teardown.down_requests), linted to this deployment's own names; with S3 mode's
        blobs, the cluster ARN's account and region, which the down's operator session is pinned to."""
        dep = self.dep
        st = DeployedRecord(dep).ledger()
        h = st.header or {}
        reqs = teardown.down_requests(st, dep)
        # S3 mode's blobs and an SGLang Ray Serve deployment's job results both need the operator session, pinned to
        # the cluster ARN's account and region
        jobs = sglang.serves_jobs(dep)
        where = teardown.where_of(h) if teardown.blob_requests(reqs) or jobs else {}
        if jobs and where:  # audit 2026-11-17: a failed or interrupted job's result had no deleter at all
            reqs = [*reqs, sm_render.delete_request("jobs", teardown.jobs_name(where, dep))]
        teardown.lint(reqs, dep, **where)
        return TargetPlan(
            target_fields={**{k: h[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS]}, **where},
            requests=reqs,
            instance_type=None,
            price_per_hour="unknown",
            idle_tail="unknown",
        )
