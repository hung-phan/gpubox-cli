"""Ruling 36's ship mode (S3 unless [eks] ship = "configmap"), the Pod Identity reads it rests on, and S3
mode's prefixes and blob requests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from gpubox.config import AppConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import HEADER_TARGET_FIELDS
from gpubox.plan import STAGED_EITHER_WAY
from gpubox.ship import bundle as bundles, model_dir
from gpubox.ship.leases import lease_key
from gpubox.ship.sources import request_fields
from gpubox.targets import aws_session
from gpubox.targets.eks import render
from gpubox.targets.eks.kube import account_of, region_of
from gpubox.targets.sagemaker import aws as sm_aws, render as sm_render

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gpubox.ledger import LedgerState
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.aws import Stack
    from gpubox.targets.sagemaker.train import RunSource, TrainPrepared


# Ruling 36 (2026-11-10): S3 mode, unless [eks] ship = "configmap"
BOOTSTRAP_EKS = (
    "an admin applies what gpubox bootstrap print --eks -d <id> prints (the Pod Identity role and association)"
)


CONFIGMAP_OUT = '[eks] ship = "configmap" fetches from the Hub at every start instead'


S3_UNAVAILABLE_FIX = (
    "S3 mode needs an EKS cluster in the account your AWS session ([aws] profile) is in, with the "
    f"gpubox stack there (gpubox bootstrap print): fix that; or {CONFIGMAP_OUT}"
)


POD_IDENTITY_UNREAD = {
    "code": "pod-identity-unread",
    "message": "your AWS session can't list the cluster's EKS Pod "
    "Identity associations, so gpubox can't tell whether the pods' ServiceAccount has one; without "
    "it, their copy from S3 fails at start",
}


class ShipMode(str, Enum):
    """Ruling 36's ship mode, written to plan.json as its bare value. Formats as that value on every Python."""

    S3 = "s3"
    CONFIGMAP = "configmap"

    __str__ = str.__str__
    __format__ = str.__format__


def ship_of(ship: str | None, cfg: AppConfig, p: DeployPrepared, meta) -> str | None:
    """[eks] ship, or "configmap" for an app S3 mode has nothing to copy for (pure; 2026-11-10): no weights, vendored
    deps, [weights.<name>] or from_run, e.g. `gpubox init --blank`. Before PodIdentity.read, so no Pod Identity read
    or refusal for it."""
    return ship if meta or p.deps or p.extras or cfg.from_run else ShipMode.CONFIGMAP


def _unreachable(e: Exception) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "aws-unreachable",
        f"EKS Pod Identity read: {aws_session.scrub(str(e))}",
        "retry; S3 mode reads it at every plan",
    )


@dataclass(frozen=True)
class PodIdentity:
    """What S3 mode rests on, read under the person's own session. `account`: that session's (None: it couldn't be
    read); `stack`: the gpubox stack in the cluster's region (None: none there, or not read); `association`: whether
    the Pod Identity association for gpubox-<id> exists with the role gpubox-eks-<id> (True), none exists (False), it
    names another role (that role's name), or the read was denied (None)."""

    account: str | None = None
    stack: Stack | None = None
    association: bool | str | None = None

    @classmethod
    def read(
        cls, ship: str | None, cluster_arn: str, *, profile: str | None, stack: str, namespace: str, dep: str
    ) -> PodIdentity:
        """mode()'s reads, read-only under the person's own session (gpubox's profile resolution): its account, the
        gpubox stack in the cluster's region, and the Pod Identity association and its role
        (eks:ListPodIdentityAssociations, then DescribePodIdentityAssociation; None when denied). None of them for
        ConfigMap mode or a cluster with no ARN. A read that fails, other than a denied association read, is the
        plan's refusal, its cause naming S3 mode."""
        from botocore.exceptions import BotoCoreError, ClientError  # lazy: gpubox ui imports this module

        region = region_of(cluster_arn)
        if ship == ShipMode.CONFIGMAP or account_of(cluster_arn) is None or region is None:
            return cls()
        try:
            source = aws_session.source_session(profile, region)
            account = sm_aws.caller(source, region)["Account"]
        except GpuboxError as e:
            e.cause = f"S3 mode reads your AWS session: {e.cause}"
            raise
        if account != account_of(cluster_arn):
            return cls(account)
        try:
            found = sm_aws.read_stack(source, stack, region)
        except GpuboxError as e:
            if e.code != "bootstrap-missing":
                raise
            return cls(account)
        try:
            got = source.client("eks", region_name=region, config=aws_session.CONFIG).list_pod_identity_associations(
                clusterName=cluster_arn.rsplit("/", 1)[-1],
                namespace=namespace,
                serviceAccount=render.rayservice_name(dep),
            )
        except ClientError as e:
            if "AccessDenied" not in e.response.get("Error", {}).get("Code", ""):
                raise _unreachable(e) from e
            return cls(account, found)
        except BotoCoreError as e:
            raise _unreachable(e) from e
        if not (found_any := got.get("associations")):
            return cls(account, found, False)
        try:  # the association's role (the summary has none): auto selection needs gpubox-eks-<id> (fix round 1, M2)
            role = (
                source.client("eks", region_name=region, config=aws_session.CONFIG)
                .describe_pod_identity_association(
                    clusterName=cluster_arn.rsplit("/", 1)[-1], associationId=found_any[0]["associationId"]
                )["association"]["roleArn"]
                .rsplit("/", 1)[-1]
            )
        except ClientError as e:
            if "AccessDenied" not in e.response.get("Error", {}).get("Code", ""):
                raise _unreachable(e) from e
            return cls(account, found)
        except BotoCoreError as e:
            raise _unreachable(e) from e
        return cls(account, found, True if role == render.eks_role(dep) else role)

    @property
    def wrong_role(self) -> str:
        """Why the association can't serve S3 mode: none, or one that names another role than gpubox-eks-<id>."""
        if isinstance(self.association, str):
            return (
                f"the pods' ServiceAccount's EKS Pod Identity association names the role {shown(self.association)}, "
                "not gpubox-eks-<id>"
            )
        return "the pods' ServiceAccount has no EKS Pod Identity association"

    def mode(self, ship: str | None, cluster_arn: str, *, creates: bool = False) -> tuple[ShipMode, dict | None]:
        """Ruling 36's mode (pure): (s3 or configmap, the card line). ConfigMap mode only for `ship = "configmap"`;
        else S3 mode, refused where it can't run or without the association, and warning pod-identity-unread when it
        can't tell. `creates`: on a cluster gpubox made, the deploy makes the association (pod_role), so none yet is
        no refusal (human 2026-11-15)."""
        if ship == ShipMode.CONFIGMAP:
            return ShipMode.CONFIGMAP, None
        own = account_of(cluster_arn)
        why = (
            "the cluster has no AWS account (its kubeconfig entry isn't an EKS cluster ARN)"
            if own is None
            else "gpubox couldn't read your AWS session"
            if self.account is None
            else "your AWS session is in another account than the cluster's"
            if self.account != own
            else f"no gpubox stack in {region_of(cluster_arn)}"
            if self.stack is None
            else None
        )
        if why:
            raise GpuboxError(
                "preflight", "s3-mode-unavailable", f"S3 mode ships this deployment, and {why}", S3_UNAVAILABLE_FIX
            )
        if (self.association is False and not creates) or isinstance(self.association, str):
            raise GpuboxError(
                "preflight",
                "pod-identity-missing",
                f"{self.wrong_role}, so their copy from S3 can't read this deployment's prefix",
                f"{BOOTSTRAP_EKS}, then plan again; or {CONFIGMAP_OUT}",
            )
        return ShipMode.S3, POD_IDENTITY_UNREAD if self.association is None and not creates else None


def s3_releases(st: LedgerState, blobs: list[dict], dep: str, account: str, region: str) -> list[dict]:
    """S3 mode's earlier copies a redeploy no longer uses (the names lint aside, pure; final review I3): the ledger's
    superseded bundles/eks/<id>/<digest>/ prefixes and the weights it no longer reads, released after ready through
    down's holder rule (blobs.release_prefixes), as SageMaker's plan_releases are; hashed and on the card."""
    from gpubox.targets.sagemaker import names_lint, teardown as sm_teardown

    keep, done = {r["request"]["Prefix"] for r in blobs}, st.released()
    gone = [r for role in ("model-dir", "weights") for r in sm_teardown.superseded(st.blobs, keep, dep, done, role)]
    names_lint.check([{k: v for k, v in r.items() if k != "step"} for r in gone], dep, account=account, region=region)
    return gone


def s3_of(
    cfg: AppConfig, p: DeployPrepared | TrainPrepared, meta, bucket: str, region: str, run: RunSource | None = None
) -> tuple[dict, list[dict]]:
    """S3 mode's prefixes (render's `s3`) and its blob requests (pure; ruling 36), in SageMaker's request shapes
    (sagemaker.render.blob_requests), each a create (staging and the build read the bucket's state at the apply):
    the weights staged from this machine, which the worker copies from where they are staged (human 2026-10-30: no
    second copy per deployment), then the deployment's own code-free prefix of the deps and the manifest alone,
    digest(<the empty bundle>, deps, weights, oids), so only the deps and the weights move it. `run`: deploy
    --from-run's training run, whose output the build copies into the prefix's gpubox-run/ (the digest names it)."""
    dep, picked = cfg.deployment, [n for n, _ in p.selected]
    oids = {n: o for n, o in meta.oids if n in set(picked)} if meta else {}
    code = not hasattr(p, "sel") or p.sel.engine == "ray"  # a training run's (TrainPrepared) is its code's too
    weights = sm_render.weights_prefix(cfg.model, meta.sha, code=code, files=cfg.model_files) if meta else None
    packed = p.deps.packed.sha256 if p.deps else None
    extras = {e.name: {"weights": e.prefix, "oids": dict(e.oids)} for e in getattr(p, "extras", ())} or None  # part C
    ran = {"prefix": run.prefix, "etags": dict(run.files)} if run else None
    prefix = render.s3_prefix(
        dep,
        model_dir.ModelDirSpec(bundles.build_files([]).sha256, packed, weights, oids, run=ran, extras=extras).digest(),
    )
    reqs: list[dict] = (
        [
            {
                "kind": "weights",
                "name": f"s3://{bucket}/{weights}",
                "action": "create",
                "api": "s3:StageWeights",
                "request": {
                    "Bucket": bucket,
                    "Prefix": weights,
                    "Repo": cfg.model,
                    "Revision": meta.sha,
                    "Files": picked,
                    "Oids": oids,
                    "Sizes": dict(p.selected),
                    "Lease": lease_key(weights, dep),
                    **request_fields(meta),
                },
            }
        ]
        if meta and weights
        else []
    )
    reqs += [
        {
            "kind": "weights",
            "name": f"s3://{bucket}/{e.prefix}",
            "action": "create",
            "api": "s3:StageWeights",
            "request": {
                "Bucket": bucket,
                "Prefix": e.prefix,
                "Repo": e.repo,
                "Revision": e.sha,
                "Files": [f for f, _ in e.files],
                "Oids": dict(e.oids),
                "Sizes": dict(e.files),
                "Lease": lease_key(e.prefix, dep),
                "Name": e.name,
            },
        }
        for e in getattr(p, "extras", ())
    ]
    reqs.append(
        {
            "kind": "model-dir",
            "name": f"s3://{bucket}/{prefix}",
            "action": "create",
            "api": "s3:BuildModelPrefix",
            "request": {
                "Bucket": bucket,
                "Prefix": prefix,
                "Deps": packed,
                "DepsLock": p.deps.lock.sha256 if p.deps else None,
                "Weights": None,
                "Files": [],
                "Oids": oids,
                "Lease": lease_key(prefix, dep),
                **({"Run": run.prefix, "RunFiles": [list(x) for x in run.files]} if run else {}),
            },
        }
    )
    return {
        "bucket": bucket,
        "prefix": prefix,
        "weights": weights,
        "region": region,
        "deps": p.deps is not None,
        **({"run": True} if run else {}),
    }, reqs


def staged_before(blobs: list[dict], last: list[dict]) -> list[dict]:
    """S3 mode's blob requests with each the last applied plan (plan.json, written only after its staging) staged
    already planned `none` (pure): its prefix is content-addressed, so the same name is the same content, and the
    apply's stage only reuses it by its manifest. So an update that moves neither (a Serve arg) lists no create."""
    kept = {(r.get("kind"), r.get("name")) for r in last if r.get("action") in STAGED_EITHER_WAY}
    return [{**r, "action": "none"} if (r["kind"], r["name"]) in kept else r for r in blobs]


def mode_fields(h: Mapping, last: Mapping) -> dict:
    """The target fields of a plan from what is deployed (pure): the ledger header's pin, and plan.json's ship mode,
    with S3 mode's account and region."""
    s3 = last.get("ship_mode") == ShipMode.S3
    return {
        **{k: h[k] for k in HEADER_TARGET_FIELDS[TargetName.EKS]},
        "ship_mode": ShipMode.S3 if s3 else ShipMode.CONFIGMAP,
        **({k: last[k] for k in ("account", "region")} if s3 else {}),
        **({"hyperpod_arn": h["hyperpod_arn"]} if h.get("hyperpod_arn") else {}),
    }
