"""S3 mode's own Pod Identity on a cluster gpubox made (human 2026-11-15, trial 15 A1, option 1): the deploy, and an
eks-training run, plans and applies exactly what `gpubox bootstrap print --eks` prints (the role gpubox-eks-<id>, its
gpubox-model-read policy and the association of ServiceAccount gpubox-<id>), under the person's own session and tagged
as gpubox's, with the gated probe pod its wait binds a token to; down deletes them, and a probe a killed apply left. On
any other cluster an admin still applies bootstrap print (ship.PodIdentity.mode's pod-identity-missing)."""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import config, ids
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.targets import aws_session
from gpubox.targets.eks import render
from gpubox.targets.eks.kube import region_of
from gpubox.targets.eks.ship import CONFIGMAP_OUT
from gpubox.targets.sagemaker import bootstrap

if TYPE_CHECKING:
    import boto3

    from gpubox.config import AppConfig
    from gpubox.ledger import Ledger
    from gpubox.targets.eks.kube import Kube
    from gpubox.targets.eks.ship import PodIdentity

ROLE, POLICY, ASSOCIATION = "iam-role", "iam-role-policy", "pod-identity-association"
KINDS = (ASSOCIATION, POLICY, ROLE)  # down's order: what uses the role goes first
POLICY_NAME = "gpubox-model-read"  # bootstrap.eks_print's
CREATE = {ROLE: "iam:CreateRole", POLICY: "iam:PutRolePolicy", ASSOCIATION: "eks:CreatePodIdentityAssociation"}
UPDATE = {ROLE: "iam:UpdateAssumeRolePolicy", POLICY: "iam:PutRolePolicy"}
DELETE = {ROLE: "iam:DeleteRole", POLICY: "iam:DeleteRolePolicy", ASSOCIATION: "eks:DeletePodIdentityAssociation"}
AUDIENCE = "pods.eks.amazonaws.com"  # the token EKS Pod Identity's agent trades (eks-auth AssumeRoleForPodIdentity)
PROBE, PROBE_API = "pod", "kubectl:apply-then-delete"  # the plan's probe request: apply makes it, waits, deletes it
PROBE_LABEL = "gpubox/identity-probe"  # not gpubox/deployment: down waits on those pods
READY_S = 180  # associations are eventually consistent, "several seconds" (EKS user guide), as IAM's writes are


def names(dep: str) -> dict[str, str]:
    """The ledger names of a deployment's three (pure): the role, role/policy, and the ServiceAccount it binds."""
    role = render.eks_role(dep)
    return {ROLE: role, POLICY: f"{role}/{POLICY_NAME}", ASSOCIATION: render.rayservice_name(dep)}


def ours(tags: dict, dep: str) -> bool:
    """Whether gpubox made the role or association for `dep` (pure): its gpubox:deployment tag is `dep`."""
    return tags.get("gpubox:deployment") == dep


def probe_name(dep: str) -> str:
    return f"{render.rayservice_name(dep)}-identity-probe"[:63]


def tag_map(tags: list[dict] | None) -> dict:
    return {t["Key"]: t["Value"] for t in tags or []}


def foreign(dep: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "pod-role-foreign",
        f"an IAM role named {render.eks_role(dep)} exists that gpubox didn't make (no gpubox:deployment tag of {dep}), "
        f"and no EKS Pod Identity association binds it to gpubox-{dep}",
        "an admin applies what gpubox bootstrap print --eks prints, or deletes that role if it is unused; then plan "
        f"again; or {CONFIGMAP_OUT}",
    )


@dataclass(frozen=True)
class Live:
    """What exists of the three, as plan reads it (None: not there). `role`: iam:GetRole's Role (its Tags and decoded
    trust); `policy`: the inline policy's decoded document; `association`: ship.PodIdentity's (True: it names
    gpubox-eks-<id>)."""

    role: dict | None = None
    policy: dict | None = None
    association: bool | str | None = None


@dataclass(frozen=True)
class PodRole:
    """One deployment's role, policy and association as bootstrap.eks_print renders them (`doc`)."""

    doc: dict
    dep: str
    app: str
    bucket: str

    @classmethod
    def of(cls, cfg: AppConfig, *, account: str, region: str, bucket: str, cluster: str, namespace: str) -> PodRole:
        weights, extras = bootstrap.eks_reads(cfg)
        train = cfg.target == config.TargetName.EKS_TRAINING  # a run's writes runs/<id>/, as bootstrap print --eks's
        doc = bootstrap.eks_print(
            account, region, bucket, cluster, namespace, cfg.deployment, weights, extras, train=train
        )
        return cls(doc, cfg.deployment, cfg.app, bucket)

    @property
    def arn(self) -> str:
        return f"arn:aws:iam::{self.doc['account']}:role/{self.doc['role']}"

    def read(self, source: boto3.Session, association: bool | str | None) -> Live:
        """The role and its policy, read-only under the person's session; `association` is PodIdentity.read's."""
        iam = source.client("iam", config=aws_session.CONFIG)
        with aws_session.reads("read the Pod Identity role"):
            try:
                role = iam.get_role(RoleName=self.doc["role"])["Role"]
            except iam.exceptions.NoSuchEntityException:
                return Live(association=association)
            try:
                policy = iam.get_role_policy(RoleName=self.doc["role"], PolicyName=POLICY_NAME)["PolicyDocument"]
            except iam.exceptions.NoSuchEntityException:
                policy = None
        return Live(role, policy, association)

    def requests(self, live: Live) -> list[dict]:
        """The plan's three requests (pure): create, update or none each, against `live`, then, when one writes, the
        probe pod ready binds its token to (PROBE_API: made and deleted within the apply). A same-named role gpubox
        didn't make is refused (pod-role-foreign), unless the association binds it already: an admin's, kept as it
        is (no request, today's path)."""
        n, doc, role = names(self.dep), self.doc, live.role
        if role is not None and not ours(tag_map(role.get("Tags")), self.dep):
            if live.association is True:
                return []
            raise foreign(self.dep)
        tags = ids.aws_tags(self.app, self.dep)
        trust = doc["trust_policy"]
        role_action = "create" if role is None else "none" if role["AssumeRolePolicyDocument"] == trust else "update"
        policy = doc["permissions_policy"]
        policy_action = "create" if live.policy is None else "none" if live.policy == policy else "update"
        reqs = [
            _request(
                ROLE,
                n[ROLE],
                role_action,
                {"RoleName": doc["role"], "AssumeRolePolicyDocument": trust, "Tags": tags},
            ),
            _request(
                POLICY,
                n[POLICY],
                policy_action,
                {"RoleName": doc["role"], "PolicyName": POLICY_NAME, "PolicyDocument": policy},
            ),
            _request(
                ASSOCIATION,
                n[ASSOCIATION],
                "none" if live.association is True else "create",
                {
                    "clusterName": doc["cluster"],
                    "namespace": doc["namespace"],
                    "serviceAccount": doc["service_account"],
                    "roleArn": self.arn,
                    "tags": tag_map(tags),
                },
            ),
        ]
        if any(r["action"] != "none" for r in reqs):
            probe = probe_pod(self.dep, doc["service_account"])
            reqs.append(
                {"kind": PROBE, "name": probe_name(self.dep), "action": "create", "api": PROBE_API, "request": probe}
            )
        return reqs

    def note(self, probe: bool) -> dict:
        """The card's line of what the role grants (pure), and with `probe` the plan's probe pod."""
        doc, own = self.doc, f"arn:aws:s3:::{self.bucket}/"
        statements = doc["permissions_policy"]["Statement"]
        reads = [r.removeprefix(own) for r in statements[0]["Resource"]]
        writes = statements[-1]["Resource"].removeprefix(own).rstrip("*")  # jobs/<id>/, or a run's runs/<id>/
        wait = (
            f"; to wait until the identity works, the apply makes the pod {probe_name(self.dep)}, which a scheduling "
            "gate keeps off every node (it never runs, pulls an image or bills), and deletes it"
            if probe
            else ""
        )
        return {
            "code": "pod-identity-role",
            "message": f"gpubox makes or keeps the Pod Identity role {doc['role']} for ServiceAccount "
            f"{doc['service_account']} in {doc['namespace']} on {doc['cluster']}, under your AWS session: it reads "
            f"only {', '.join(reads)} in s3://{self.bucket} and writes only {writes}{wait}; down deletes the "
            "association, the policy and the role",
        }


def plan_of(
    cfg: AppConfig, pod: PodIdentity, source: boto3.Session, region: str, cluster_arn: str
) -> tuple[list[dict], list[dict]]:
    """A plan's Pod Identity requests on a cluster gpubox made (human 2026-11-15), against what IAM holds (read under
    the person's session `source`), and the card's line; none (the admin's, kept) when an admin bound the role."""
    if pod.account is None or pod.stack is None or cfg.eks is None:
        raise ValueError("an S3 mode plan read its account and stack")  # PodIdentity.mode refused otherwise
    role = PodRole.of(
        cfg,
        account=pod.account,
        region=region,
        bucket=pod.stack.bucket,
        cluster=cluster_arn.rsplit("/", 1)[-1],
        namespace=cfg.eks.namespace,
    )
    reqs = role.requests(role.read(source, pod.association))
    return reqs, [role.note(any(r["kind"] == PROBE for r in reqs))] if reqs else []


def _request(kind: str, name: str, action: str, body: dict) -> dict:
    api = "none" if action == "none" else (CREATE if action == "create" else UPDATE)[kind]
    return {"kind": kind, "name": name, "action": action, "api": api, "request": body}


def _code(e) -> str:
    return str(e.response.get("Error", {}).get("Code", ""))


def probe_pod(dep: str, account: str) -> dict:
    """The pod a ServiceAccount token is bound to for ready's eks-auth call (pure): gated, so it is never scheduled,
    pulls nothing and bills nothing (Karpenter leaves a gated pod alone); ready deletes it, and down a killed one's."""
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": probe_name(dep),
            "labels": {PROBE_LABEL: dep},
        },
        "spec": {
            "serviceAccountName": account,
            "schedulingGates": [{"name": "gpubox/identity-probe"}],
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "probe",
                    "image": "registry.k8s.io/pause:3.10",
                    "securityContext": {
                        "runAsNonRoot": True,
                        "allowPrivilegeEscalation": False,
                        "capabilities": {"drop": ["ALL"]},
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                }
            ],
        },
    }


def planned(plan: dict) -> list[dict]:
    """The plan's own Pod Identity requests (pure), in plan order."""
    return [r for r in plan.get("requests") or [] if r.get("kind") in KINDS]


def probe_of(plan: dict) -> dict | None:
    """The plan's probe request (pure), or None."""
    return next((r for r in plan.get("requests") or [] if r.get("api") == PROBE_API), None)


def drop_probes(kube: Kube, dep: str) -> None:
    """Deletes the probe pods of `dep` a killed apply left (by PROBE_LABEL, exactly `dep`: no other deployment's)."""
    for p in kube.items("pod", f"{PROBE_LABEL}={dep}"):
        kube.delete("pod", p["metadata"]["name"])


def lint(plan: dict) -> None:
    """Each request is this deployment's own role, policy or association, in the plan's account, cluster and namespace,
    and a plan that writes one carries exactly this deployment's probe pod (pure): plan.json is a trust boundary, as
    teardown.lint's names are."""
    dep, n = plan["deployment"], names(plan["deployment"])
    want = {
        ROLE: {"RoleName": n[ROLE]},
        POLICY: {"RoleName": n[ROLE], "PolicyName": POLICY_NAME},
        ASSOCIATION: {
            "clusterName": str(plan.get("cluster_arn", "")).rsplit("/", 1)[-1],
            "namespace": plan.get("namespace"),
            "serviceAccount": n[ASSOCIATION],
            "roleArn": f"arn:aws:iam::{plan.get('account')}:role/{n[ROLE]}",
        },
    }
    for r in planned(plan):
        kind, body = r["kind"], r.get("request") or {}
        if r.get("name") != n[kind] or any(body.get(k) != v for k, v in want[kind].items()):
            raise GpuboxError(
                "preflight",
                "lint",
                f"the plan names {shown(str(kind))} {shown(str(r.get('name')))}, which isn't {dep}'s own",
                "plan the deploy again",
            )
    probe, writes = probe_of(plan), any(r.get("action") != "none" for r in planned(plan))
    want_probe = {"kind": PROBE, "name": probe_name(dep), "action": "create", "api": PROBE_API}
    if (probe is not None or writes) and (
        probe is None
        or not writes
        or {k: probe.get(k) for k in want_probe} != want_probe
        or probe.get("request") != probe_pod(dep, n[ASSOCIATION])
    ):
        raise GpuboxError(
            "preflight", "lint", f"the plan's identity probe pod isn't {dep}'s own probe_pod", "plan the deploy again"
        )


@dataclass
class PodRoles:
    """One approved deploy's or down's Pod Identity calls, under the person's own session ([aws] profile: an approved
    command takes no --profile), each write under the write-ahead ledger (`intent` before the call, `created` after,
    so a killed apply's down still finds it). It reuses what gpubox made and never changes or deletes what it didn't
    make (its tags)."""

    plan: dict
    ledger: Ledger
    session: boto3.Session | None = None

    def __post_init__(self) -> None:
        if self.session is None:
            region = region_of(self.plan["cluster_arn"]) or ""
            self.session = aws_session.source_session(config.UserConfig.load().aws.profile, region)

    @property
    def dep(self) -> str:
        return self.plan["deployment"]

    def client(self, name: str, **kw):
        if self.session is None:
            raise ValueError("PodRoles has a session")  # __post_init__'s
        return self.session.client(name, config=aws_session.CONFIG, **kw)

    def apply(self) -> int:
        """The role, its policy, then the association, each as the plan says (create, update or none), before any
        pod; how many it wrote."""
        from botocore.exceptions import ClientError  # lazy, as ship.PodIdentity.read

        lint(self.plan)
        done = 0
        for r in planned(self.plan):
            kind, name = r["kind"], r["name"]
            res = self.ledger.replay().resources.get((kind, name))
            if res is None or res.status == "deleted":
                self.ledger.append("intent", resource_kind=kind, name=name)
            try:
                arn = {ROLE: self._role, POLICY: self._policy, ASSOCIATION: self._association}[kind](r)
            except ClientError as e:
                raise aws_session.aws_error(e, f"write the Pod Identity {kind} {name}") from e
            if res is None or res.status != "created":
                self.ledger.append("created", resource_kind=kind, name=name, **({"arn": arn} if arn else {}))
            done += int(r["action"] != "none")
        return done

    def _role(self, r: dict) -> str:
        iam, q = self.client("iam"), r["request"]
        trust = json.dumps(q["AssumeRolePolicyDocument"])
        if r["action"] == "create":
            try:
                return iam.create_role(**{**q, "AssumeRolePolicyDocument": trust})["Role"]["Arn"]
            except iam.exceptions.EntityAlreadyExistsException:
                pass  # a resumed apply's, or one made since the plan: reused only if it is gpubox's
        role = iam.get_role(RoleName=q["RoleName"])["Role"]
        if not ours(tag_map(role.get("Tags")), self.dep):
            raise foreign(self.dep)
        if role["AssumeRolePolicyDocument"] != q["AssumeRolePolicyDocument"]:
            iam.update_assume_role_policy(RoleName=q["RoleName"], PolicyDocument=trust)
        return role["Arn"]

    def _policy(self, r: dict) -> None:
        if r["action"] != "none":
            q = r["request"]
            self.client("iam").put_role_policy(**{**q, "PolicyDocument": json.dumps(q["PolicyDocument"])})

    def _found(self, cluster: str, namespace: str, account: str) -> list[dict]:
        """The ServiceAccount's associations, each described (its role and tags)."""
        eks = self.client("eks")
        got = eks.list_pod_identity_associations(clusterName=cluster, namespace=namespace, serviceAccount=account)
        return [
            eks.describe_pod_identity_association(clusterName=cluster, associationId=a["associationId"])["association"]
            for a in got["associations"]
        ]

    def _association(self, r: dict) -> str:
        q, eks = r["request"], self.client("eks")
        if r["action"] == "create":
            try:
                return eks.create_pod_identity_association(**q)["association"]["associationArn"]
            except eks.exceptions.ResourceInUseException:
                pass  # a resumed apply's: reused only if it binds this role
        found = self._found(q["clusterName"], q["namespace"], q["serviceAccount"])
        if not (mine := [a for a in found if a.get("roleArn") == q["roleArn"]]):
            raise GpuboxError(
                "preflight",
                "pod-identity-missing",
                f"the ServiceAccount {q['serviceAccount']} has an EKS Pod Identity association with another role "
                f"than {render.eks_role(self.dep)}, made since the plan",
                f"remove that association if it is yours to remove, then deploy again; or {CONFIGMAP_OUT}",
            )
        return mine[0]["associationArn"]

    def ready(self, kube: Kube) -> float | None:
        """Wait until the pods' identity works, before they start (EKS Pod Identity and IAM are eventually
        consistent): a token of the ServiceAccount bound to a gated probe pod (eks-auth wants a pod's: real run 2,
        `missing required claim - kubernetes.io/pod`), traded by eks-auth AssumeRoleForPodIdentity as the node's agent
        does, and those credentials list each prefix the policy lets it list, as the copy does; the probe is deleted
        after. Only with the plan's probe (a plan that wrote one of the three); the seconds it took (None: none)."""
        reqs, planned_probe = planned(self.plan), probe_of(self.plan)
        if planned_probe is None:  # lint: a plan that wrote one of the three carries it
            return None
        q = next(r["request"] for r in reqs if r["kind"] == ASSOCIATION)
        probe = planned_probe["request"]
        name = probe["metadata"]["name"]
        kube.delete("pod", name)  # a killed apply's
        # create, not apply: the probe needs no patch right (preflight.RIGHTS_PROBE), as no one else writes it
        kube.run("create", "--filename=-", input=json.dumps(probe).encode())
        try:
            got = kube.get("pod", name)
            if got is None:
                raise GpuboxError(
                    "preflight", "apply-unseen", f"pod {name} isn't there right after its apply", "deploy again"
                )
            token = kube.run(
                "create",
                "token",
                q["serviceAccount"],
                f"--audience={AUDIENCE}",
                "--duration=600s",
                "--bound-object-kind=Pod",
                f"--bound-object-name={name}",
                f"--bound-object-uid={got['metadata']['uid']}",
            )
            return self._trade(q["clusterName"], token.decode().strip(), reqs)
        finally:
            kube.delete("pod", name)

    def _trade(self, cluster: str, token: str, reqs: list[dict]) -> float:
        from botocore.exceptions import ClientError

        listed = next(r["request"]["PolicyDocument"] for r in reqs if r["kind"] == POLICY)["Statement"][1]
        bucket, prefixes = listed["Resource"].split(":::", 1)[1], listed["Condition"]["StringLike"]["s3:prefix"]
        auth, t0, why = self.client("eks-auth"), time.monotonic(), ""
        while time.monotonic() - t0 < READY_S:
            try:
                c = auth.assume_role_for_pod_identity(clusterName=cluster, token=token)["credentials"]
                s3 = self.client(
                    "s3",
                    aws_access_key_id=c["accessKeyId"],
                    aws_secret_access_key=c["secretAccessKey"],
                    aws_session_token=c["sessionToken"],
                )
                for p in prefixes:
                    s3.list_objects_v2(Bucket=bucket, Prefix=p.rstrip("*"), MaxKeys=1)
                return round(time.monotonic() - t0, 1)
            except ClientError as e:  # not yet: the association or the policy hasn't reached every endpoint
                why = aws_session.scrub(str(e))
                if _code(e) in {"InvalidTokenException", "ExpiredTokenException"}:
                    break  # no wait makes this token valid
            time.sleep(3)
        raise GpuboxError(
            "ship",
            "pod-identity-not-ready",
            f"the ServiceAccount gpubox-{self.dep}'s Pod Identity still can't list its prefixes "
            f"{round(time.monotonic() - t0)} s after its writes: {why}",
            "this wait needs eks-auth:AssumeRoleForPodIdentity on your AWS session: check that, then deploy again "
            "(it resumes from the ledger)",
        )

    def delete(self, r: dict) -> dict | None:
        """down's delete of one of the three, then its `deleted` record. One gpubox didn't make (an untagged role, an
        association to another role or without gpubox's tags) is left as it is and returned."""
        from botocore.exceptions import ClientError

        kind, n = r["kind"], names(self.dep)
        stranger = {"kind": kind, "name": r["name"]}
        try:
            left = self._drop_association(n) if kind == ASSOCIATION else self._drop_role(kind, n)
        except ClientError as e:
            raise aws_session.aws_error(e, f"delete the Pod Identity {kind} {r['name']}") from e
        self.ledger.append("deleted", resource_kind=kind, name=r["name"])
        return stranger if left else None

    def _drop_association(self, n: dict) -> bool:
        """Deletes the ServiceAccount's associations gpubox made for this role; True when another is left."""
        cluster, left = str(self.plan["cluster_arn"]).rsplit("/", 1)[-1], False
        for a in self._found(cluster, self.plan["namespace"], n[ASSOCIATION]):
            if a.get("roleArn", "").endswith(f":role/{n[ROLE]}") and ours(a.get("tags") or {}, self.dep):
                self.client("eks").delete_pod_identity_association(
                    clusterName=cluster, associationId=a["associationId"]
                )
            else:
                left = True
        return left

    def _drop_role(self, kind: str, n: dict) -> bool:
        """Deletes the policy, or the role, if the role is gpubox's; True when the role is another's."""
        iam = self.client("iam")
        try:
            role = iam.get_role(RoleName=n[ROLE])["Role"]
        except iam.exceptions.NoSuchEntityException:
            return False
        if not ours(tag_map(role.get("Tags")), self.dep):
            return True
        if kind == ROLE:
            iam.delete_role(RoleName=n[ROLE])
            return False
        with contextlib.suppress(iam.exceptions.NoSuchEntityException):
            iam.delete_role_policy(RoleName=n[ROLE], PolicyName=POLICY_NAME)
        return False
