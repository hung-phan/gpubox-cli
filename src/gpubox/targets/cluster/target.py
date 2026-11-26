"""The `cluster` target: a gpubox-made private EKS Auto Mode cluster as a deployment (M4d rulings 50-56). Its plan
reads what exists under the person's own session; the pure work is spec's."""

from __future__ import annotations

import time
from collections import Counter
from typing import TYPE_CHECKING

from gpubox import consent, instances, state
from gpubox.config import AppConfig, TargetName
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from gpubox.ledger import Ledger
from gpubox.targets import aws_session
from gpubox.targets.aws_session import aws_error
from gpubox.targets.base import ApprovalCheck, PlanContext, TargetPlan, consent_failures
from gpubox.targets.cluster import spec, synth
from gpubox.targets.offers import Cost, CostBasis
from gpubox.targets.sagemaker import allowlist, aws as sm_aws

if TYPE_CHECKING:
    import boto3


def _tags(pairs: list[dict]) -> dict:
    return {t["Key"]: t["Value"] for t in pairs}


def found_of(session: boto3.Session, dep: str, region: str) -> dict:
    """The stack and the HyperPod cluster of this deployment's names, each with its Tags as a dict, or None; and
    `app-signals`, whether Application Signals' service-linked role exists (StartDiscovery made it)."""
    from botocore.exceptions import BotoCoreError, ClientError

    n = spec.names(dep)
    cfn = session.client("cloudformation", region_name=region, config=aws_session.CONFIG)
    sm = session.client("sagemaker", region_name=region, config=aws_session.CONFIG)
    found: dict = {}
    try:
        try:
            s = cfn.describe_stacks(StackName=n["stack"])["Stacks"][0]
            found["stack"] = {**s, "Tags": _tags(s.get("Tags", []))}
        except ClientError as e:
            if "does not exist" not in e.response.get("Error", {}).get("Message", ""):
                raise
        try:
            c = sm.describe_cluster(ClusterName=n["hyperpod"])
            found["hyperpod-cluster"] = {**c, "Tags": _tags(sm.list_tags(ResourceArn=c["ClusterArn"])["Tags"])}
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "ResourceNotFound":
                raise
        try:  # shortcut: the role is account-wide; discovery in another region alone reads as on here (one region now)
            session.client("iam", config=aws_session.CONFIG).get_role(RoleName=spec.APP_SIGNALS_ROLE)
            found["app-signals"] = True
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "NoSuchEntity":
                raise
            found["app-signals"] = False
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, f"describe {n['stack']}") from e
    return found


def eips_used(session: boto3.Session, region: str) -> int:
    """The region's Elastic IPs already allocated: each new NAT gateway needs one more."""
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        return len(
            session.client("ec2", region_name=region, config=aws_session.CONFIG).describe_addresses()["Addresses"]
        )
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, "list Elastic IPs") from e


def free_ips(session: boto3.Session, region: str) -> int | None:
    """The Elastic IPs the region's quota has left (each NAT gateway takes one), or None when the quota can't be read."""
    q = quotas_of(session, [spec.EIP_QUOTA], region).get(spec.EIP_QUOTA)
    return None if q is None else int(q[1]) - eips_used(session, region)


def quotas_of(session: boto3.Session, wanted: list[str], region: str) -> dict[str, tuple[str, float]]:
    """{name: (code, value)} of the quotas named `wanted`: EC2's vCPU quotas (the GPU pool's) and SageMaker's
    (HyperPod's): the applied values ListServiceQuotas lists, then AWS's default for one never changed (a HyperPod
    type's cluster usage at its default 0 isn't listed; 2026-11-02 it went unchecked and CreateCluster refused it
    17 minutes into the apply)."""
    from botocore.exceptions import BotoCoreError, ClientError

    sq = session.client("service-quotas", region_name=region, config=aws_session.CONFIG)
    ec2 = {*spec.EC2_QUOTAS.values(), spec.EIP_QUOTA}
    services = [s for s, names in (("ec2", ec2 & set(wanted)), ("sagemaker", set(wanted) - ec2)) if names]
    try:
        # the applied value, read second, wins over the default
        return {
            q["QuotaName"]: (q["QuotaCode"], float(q["Value"]))
            for s in services
            for call in ("list_aws_default_service_quotas", "list_service_quotas")
            for p in sq.get_paginator(call).paginate(ServiceCode=s)
            for q in p["Quotas"]
            if q["QuotaName"] in wanted
        }
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, "list service quotas") from e


def network_of(session: boto3.Session, doc: dict, region: str, reserved: list[str] | None = None) -> dict:
    """The plan's network, read-only: the zones gpubox's own VPC takes (spec.cluster_zones), or with --vpc the
    person's subnets checked and picked (spec.vpc_subnets: their DNS attributes, subnets and route tables), with their
    zones. Both from the region's available zones and which of them offer the cluster's types; the capacity
    reservations' zones (`reserved`) always among them."""
    from botocore.exceptions import BotoCoreError, ClientError

    ec2, vpc = session.client("ec2", region_name=region, config=aws_session.CONFIG), doc.get("vpc")
    types = spec.zone_types(doc)
    try:
        zones = {
            z["ZoneName"]: z["ZoneId"]
            for z in ec2.describe_availability_zones(
                Filters=[
                    {"Name": "zone-type", "Values": ["availability-zone"]},
                    {"Name": "state", "Values": ["available"]},
                ]
            )["AvailabilityZones"]
        }
        offered: dict[str, set[str]] = {}
        for p in ec2.get_paginator("describe_instance_type_offerings").paginate(
            LocationType="availability-zone", Filters=[{"Name": "instance-type", "Values": list(types)}]
        ):
            for o in p["InstanceTypeOfferings"]:
                offered.setdefault(o["Location"], set()).add(o["InstanceType"])
        if not vpc:
            ips = free_ips(session, region)
            picked = spec.cluster_zones(zones, offered, types, ips, reserved)
            why = spec.zones_why(picked, spec.usable_zones(zones, offered, types), ips, region)
            return {"zones": picked, **({"zones_why": why} if why else {})}
        by_vpc = [{"Name": "vpc-id", "Values": [vpc["id"]]}]
        attrs = {
            a: ec2.describe_vpc_attribute(VpcId=vpc["id"], Attribute=a)[a[0].upper() + a[1:]]["Value"]
            for a in ("enableDnsSupport", "enableDnsHostnames")
        }
        subnets = [x for p in ec2.get_paginator("describe_subnets").paginate(Filters=by_vpc) for x in p["Subnets"]]
        tables = [
            x for p in ec2.get_paginator("describe_route_tables").paginate(Filters=by_vpc) for x in p["RouteTables"]
        ]
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, f"read the VPC {vpc['id']}" if vpc else "read the region's zones") from e
    picked = spec.vpc_subnets(vpc, attrs, subnets, tables, zones, offered, types, reserved)
    return {"vpc": {**vpc, "subnets": list(picked)}, "zones": list(picked.values())}


def capacity_reservations(session: boto3.Session, ids: list[str], region: str) -> list[dict]:
    """The reservations of `ids` this account has in `region`, as describe_capacity_reservations gives them; one per
    call, so an ID it doesn't know (NotFound or Malformed) is left out for spec.reservation_facts to name."""
    from botocore.exceptions import BotoCoreError, ClientError

    ec2, out = session.client("ec2", region_name=region, config=aws_session.CONFIG), []
    for i in ids:
        try:
            out += ec2.describe_capacity_reservations(CapacityReservationIds=[i])["CapacityReservations"]
        except ClientError as e:
            if not e.response.get("Error", {}).get("Code", "").startswith("InvalidCapacityReservationId"):
                raise aws_error(e, f"describe the capacity reservation {i}") from e
        except BotoCoreError as e:
            raise aws_error(e, f"describe the capacity reservation {i}") from e
    return out


def status_doc(
    stack: dict | None,
    eks: dict | None,
    hp: dict | None,
    nodes: list[dict],
    port_up: bool,
    doc: dict,
    auto_instances: list[dict] | None = None,
    *,
    dep: str,
    context: str | None = None,
    observability: str | None = None,
    cloudwatch: str | None = None,
    phase: str | None = None,
    planned_usd: float | None = None,
) -> dict:
    """`gpubox status` of a gpubox-made cluster (pure): the stack's, EKS's and (with --hyperpod groups) HyperPod's
    states and each group's running nodes, Auto Mode's pools and its running instances by type (`auto_instances`,
    describe_instances by EKS's cluster-name tag), its $/h, the tunnel and the kube context to use, and the
    observability add-on's status (`observability`, DescribeAddon's) with the HyperPod groups, and the CloudWatch
    add-on's (`cloudwatch`). `phase`: what a cluster with no stack yet is really in (apply_phase), instead of
    `deleted`. `planned_usd`: the approved plan's $/h, what a `creating` cluster reports (trial 17: the saved spec had no
    zones yet, so the status priced a third NAT gateway the plan had not)."""
    groups = [
        {
            "name": g,
            "type": t,
            "count": c,
            "running": sum(
                1
                for n in nodes
                if n.get("InstanceGroupName") == g and (n.get("InstanceStatus") or {}).get("Status") == "Running"
            ),
        }
        for g, t, c in spec.groups_of(doc)
    ]
    s, e, h = (stack or {}).get("StackStatus"), (eks or {}).get("status"), (hp or {}).get("ClusterStatus")
    hyperpod = bool(doc["hyperpod"])
    if stack is None and hp is None:
        st = phase or "deleted"
    elif s == "DELETE_IN_PROGRESS" or h == "Deleting":  # still billing until it is gone
        st = "deleting"
    elif s in spec.STACK_FAILED or h in spec.CLUSTER_FAILED:
        st = "failed"
    elif (
        s in spec.STACK_DONE
        and e == "ACTIVE"
        and (not hyperpod or h == "InService")
        and all(g["running"] >= g["count"] for g in groups)
    ):
        st = "ready"
    else:
        st = "creating"
    running = Counter(i["InstanceType"] for i in auto_instances or [] if i["State"]["Name"] in {"pending", "running"})
    gpus = spec.gpu_ec2_types()  # gpubox-cpu runs no GPU type: these are the GPU pool's
    pool_usd = sum(
        n * r["usd"] * (1 + spec.AUTO_MODE_FEE)
        for t, n in running.items()
        if t in gpus and (r := instances.ec2_rate(t, doc["region"]))
    )
    auto = {
        # gpubox's own pools only: Auto Mode's built-in ones are EKS's, left as the cluster has them
        "pools": [spec.CPU_POOL, spec.CPU_MIXED, *(spec.GPU_POOLS if doc["gpu"] else [])],
        "instances": dict(sorted(running.items())),
    }
    hp_doc = {"status": h, "groups": groups, **({"observability": observability} if observability else {})}
    return {
        "v": 1,
        "deployment": dep,
        "target": TargetName.CLUSTER,
        "state": st,
        "stack": s,
        "eks": e,
        **({"auto": auto} if st != "deleted" else {}),  # trial 22: a deleted cluster's pools are gone
        **({"hyperpod": hp_doc} if hyperpod else {}),
        **({"cloudwatch": cloudwatch} if cloudwatch else {}),
        "usd_per_hour": 0
        if st == "deleted"
        else round(
            (planned_usd if st == "creating" and planned_usd is not None else spec.price_of(doc)["usd"]) + pool_usd, 4
        ),
        "tunnel": "up" if port_up else "down",
        **({"context": context} if context and st != "deleted" else {}),  # a deleted cluster has no context to use
    }


def with_receipt(doc: dict, dep: str) -> dict:
    """A deleted cluster's status with the delete's receipt (receipt.json) in it (trial 17: the receipt event has counts
    only, as every target's does; the receipt names what was deleted, kept and left)."""
    from gpubox.targets.sagemaker.teardown import existing_receipt

    return {**doc, "receipt": r} if doc["state"] == "deleted" and (r := existing_receipt(dep)) else doc


def namespaces_note(eks_arn: str | None) -> list[dict]:
    """The delete plan's note of the namespaces this machine's EKS deployments used on the cluster (its index, the
    deleted ones too): they go with the cluster, whatever is left in them. Nothing when none is known."""
    names = sorted(
        {
            e["namespace"]
            for e in state.load_index()["deployments"].values()
            if eks_arn and e.get("cluster_arn") == eks_arn and e.get("namespace")
        }
    )
    if not names:
        return []
    return [
        {
            "code": "cluster-namespaces",
            "message": f"the namespace {', '.join(names)} on this cluster goes with it, with everything left in it "
            "(gpubox down never deletes a namespace)"
            if len(names) == 1
            else f"the namespaces {', '.join(names)} on this cluster go with it, with everything left in them "
            "(gpubox down never deletes a namespace)",
        }
    ]


def apply_phase(dep: str) -> str | None:
    """What a cluster with no stack and no HyperPod cluster is really in (trial 16: right after the create's approval
    its status said `deleted`): `creating` or `deleting` while an apply holds the lock (it has not made the stack yet,
    or has removed it and is verifying), `not-deployed` when no apply ever ran (no ledger header); None: it was
    deleted."""
    if consent.ApplyLock.held(dep):
        plans = [e for e in read_events(state.events_path(dep)) if e["phase"] == "plan" and e["status"] == "started"]
        return "deleting" if plans and plans[-1]["detail"].get("command") == "down" else "creating"
    return "not-deployed" if Ledger(state.ledger_path(dep)).replay().header is None else None


class ClusterTarget:
    """A gpubox-made cluster: its create plan (`deploy`) and its delete plan (`down`)."""

    name = TargetName.CLUSTER

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command not in {"deploy", "down"}:
            raise GpuboxError(
                "preflight",
                "not-for-cluster",
                f"gpubox {ctx.command} doesn't act on a gpubox-made cluster",
                "gpubox cluster delete, or gpubox deploy --on eks to run an app on it",
            )
        dep, doc = ctx.app.deployment, ctx.app.cluster or spec.load(ctx.app.deployment)
        if ctx.command == "down":
            refuse_in_use(dep)  # at the plan too, so a person never approves a delete that would be refused
        region = sm_aws.check_region(doc["region"], "eks")
        s = aws_session.source_session(ctx.user.aws.profile, region)  # the person's own session (ruling 57)
        sm_aws.region_enabled(s, region)
        fields = {"account": sm_aws.caller(s, region)["Account"], "region": region}
        with aws_session.reads(f"read {region}'s rates from the AWS Price List"):
            allowlist.ensure_rates(s, region, fixed=True)  # its NAT, EKS, cache and SSM rates; HyperPod's
        spec.check_identity(Ledger(state.ledger_path(dep)).replay().header, fields["account"], region)
        if ctx.command == "down":
            st = Ledger(state.ledger_path(dep)).replay()
            return TargetPlan(
                target_fields=fields,
                requests=spec.down_requests(st.live(), spec.names(dep)["eks"] if st.settings.get("eks_arn") else None),
                instance_type=None,
                price_per_hour=spec.price_of(doc),
                idle_tail="unknown",
                warnings=namespaces_note(st.settings.get("eks_arn")),
            )
        bucket = sm_aws.read_stack(s, ctx.user.aws.stack, region).bucket  # bootstrap-missing when there is none
        live = Ledger(state.ledger_path(dep)).replay().live()
        found = found_of(s, dep, region)
        crs = doc.get("capacity_reservations") or []
        held = (
            spec.reservation_facts(
                crs, capacity_reservations(s, crs, region), region, doc.get("zones") if "stack" in found else None
            )
            if crs
            else []
        )
        if "stack" not in found:  # the network is picked before anything is made, then kept in cluster.json
            doc = {
                **{k: v for k, v in doc.items() if k != "zones_why"},
                **network_of(s, doc, region, [r["zone"] for r in held]),
            }
        body = synth.body(doc, fields["account"])  # the person's account and the plan's zones (deterministic)
        reqs = spec.requests_for(
            dep, doc, found, body=body, bucket=bucket, pool_live=spec.pool_live(live), reservations=held
        )
        eips = None if "stack" in found or doc.get("vpc") else eips_used(s, region)
        wanted = spec.quota_names(doc) + ([spec.EIP_QUOTA] if eips is not None else [])
        checks = spec.quota_checks(doc, quotas_of(s, wanted, region), region, eips)
        return TargetPlan(
            target_fields=fields,
            requests=reqs,
            instance_type=None,
            price_per_hour=spec.price_of(doc),
            idle_tail="unknown",
            quota_checks=checks,
        )

    def config_for(self, command: str, deployment: str) -> AppConfig:
        """Every command acts on the deployment's cluster.json (ruling 50)."""
        doc = spec.load(deployment, command)
        return AppConfig(
            deployment=deployment,
            app=doc["name"],
            model="",
            revision="",
            template="",
            target=TargetName.CLUSTER,
            region=doc["region"],
            cluster=doc,
        )

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        """Read-only: the stack, the EKS cluster, the HyperPod cluster and its nodes, and the tunnel's port."""
        from botocore.exceptions import BotoCoreError, ClientError

        from gpubox import config
        from gpubox.targets.cluster import tunnel

        doc, n = spec.load(deployment), spec.names(deployment)
        settings = Ledger(state.ledger_path(deployment)).replay().settings
        region = doc["region"]
        s = aws_session.source_session(profile or config.UserConfig.load().aws.profile, region)

        def read(call, missing: set[str]):
            try:
                return call()
            except ClientError as e:
                err = e.response.get("Error", {})
                if err.get("Code") in missing or "does not exist" in err.get("Message", ""):
                    return None
                raise aws_error(e, "read the cluster") from e
            except BotoCoreError as e:
                raise aws_error(e, "read the cluster") from e

        def client(name: str):
            return s.client(name, region_name=region, config=aws_session.QUICK_READ)

        sm = client("sagemaker")
        stack = read(lambda: client("cloudformation").describe_stacks(StackName=n["stack"])["Stacks"][0], set())
        eks = read(lambda: client("eks").describe_cluster(name=n["eks"])["cluster"], {"ResourceNotFoundException"})
        hp = (
            read(lambda: sm.describe_cluster(ClusterName=n["hyperpod"]), {"ResourceNotFound"})
            if doc["hyperpod"]
            else None
        )
        nodes = (
            []
            if hp is None
            else [
                x
                for p in sm.get_paginator("list_cluster_nodes").paginate(ClusterName=n["hyperpod"])
                for x in p["ClusterNodeSummaries"]
            ]
        )
        auto = read(
            lambda: [
                i
                for p in spec.instance_pages(
                    client("ec2"), Filters=[{"Name": f"tag:{spec.AUTO_TAG}", "Values": [n["eks"]]}]
                )
                for r in p["Reservations"]
                for i in r["Instances"]
            ],
            set(),
        )
        obs = (
            read(
                lambda: client("eks").describe_addon(clusterName=n["eks"], addonName=spec.OBSERVABILITY)["addon"],
                {"ResourceNotFoundException"},
            )
            if eks and doc["hyperpod"]
            else None
        )
        cw = (
            read(
                lambda: client("eks").describe_addon(clusterName=n["eks"], addonName=spec.CLOUDWATCH)["addon"],
                {"ResourceNotFoundException"},
            )
            if eks
            else None
        )
        port = settings.get("tunnel_port")
        price = (state.last_plan(deployment) or {}).get("price_per_hour")
        out = status_doc(
            stack,
            eks,
            hp,
            nodes,
            bool(port) and tunnel.up(int(port)),
            doc,
            auto or [],
            dep=deployment,
            context=settings.get("eks_arn"),
            observability=(obs or {}).get("status"),
            cloudwatch=(cw or {}).get("status"),
            phase=apply_phase(deployment) if stack is None and hp is None else None,
            planned_usd=price["usd"] if isinstance(price, dict) else None,
        )
        return with_receipt(out, deployment)

    def _approved(self, plan: dict, approval, emit) -> boto3.Session:
        """Before any write: the approval names this plan, its hash holds, a fresh render hashes the same, and the
        person's own session is in the plan's account and region. Any refusal is a `consent` failure."""
        from gpubox import config

        check = ApprovalCheck(plan, approval)
        with consent_failures(plan, emit):
            check.bound()
            check.fresh()
            s = aws_session.source_session(config.UserConfig.load().aws.profile, plan["region"])
            got = sm_aws.caller(s, plan["region"])["Account"]
            if got != plan["account"]:
                raise GpuboxError(
                    "preflight",
                    "identity-mismatch",
                    f"this session is account {got}; the plan is for account {plan['account']}",
                    "switch to the profile the plan used, or plan again",
                )
            return s

    def apply(self, plan: dict, approval, emit) -> dict:
        """The approved create (ruling 53), on the person's own pinned session; the ledger's header first."""
        from gpubox import config
        from gpubox.targets.cluster import steps

        s = self._approved(plan, approval, emit)
        dep = plan["deployment"]
        ledger = Ledger(state.ledger_path(dep))
        spec.check_identity(ledger.replay().header, plan["account"], plan["region"])
        if ledger.replay().header is None:
            ledger.append(
                "header",
                deployment=dep,
                target=TargetName.CLUSTER,
                plan_hash=plan["plan_hash"],
                account=plan["account"],
                region=plan["region"],
            )
        doc = next(r["request"] for r in plan["requests"] if r["kind"] == "cluster-spec")
        spec.save(dep, doc, approved=True)  # the approved spec is now the cluster's (review item 7)
        bucket = next(r["request"]["Parameters"]["Bucket"] for r in plan["requests"] if r["kind"] == "stack")
        state.update_deployment(dep, account=plan["account"], region=plan["region"], state="creating")
        t0 = time.monotonic()
        try:
            got = steps.Create(
                s,
                dep,
                doc,
                ledger,
                emit,
                bucket=bucket,
                profile=config.UserConfig.load().aws.profile,
                body=synth.body(doc, plan["account"]),
                discovery=any(r["kind"] == "app-signals" for r in plan["requests"]),
            ).run()  # the approved render's (synth caches it)
        except BaseException:
            state.update_deployment(dep, state="failed")
            raise
        state.update_deployment(dep, state="ready")
        emit.emit("ready", "succeeded", {"seconds": round(time.monotonic() - t0, 1)})
        return {"deployment": dep, "command": "deploy", "target": TargetName.CLUSTER, **got}

    def teardown(self, plan: dict, approval, emit) -> dict:
        """The approved delete (ruling 55): refused while an EKS deployment still runs on the cluster, then
        steps.Delete in order, then the cluster's ~/.gpubox/kubeconfig entry."""
        from gpubox.targets.cluster import steps

        s = self._approved(plan, approval, emit)
        dep = plan["deployment"]
        ledger = Ledger(state.ledger_path(dep))
        spec.check_identity(ledger.replay().header, plan["account"], plan["region"])
        refuse_in_use(dep)
        eks_arn = ledger.replay().settings.get("eks_arn")
        app = (state.get_deployment(dep) or {}).get("app") or self.config_for("down", dep).app
        try:
            receipt = steps.Delete(s, dep, app, ledger, emit).run()
        except BaseException:
            state.update_deployment(dep, state="down-incomplete")
            raise
        if eks_arn:
            spec.drop_entry(state.kubeconfig_path(), eks_arn)
        receipt.update(fixed_cost(ledger.replay().header, plan.get("price_per_hour"), time.time()))
        state.atomic_write_json(state.receipt_path(dep), receipt)  # `gpubox status` of the deleted cluster lists it
        state.update_deployment(dep, state="deleted")
        # the counts a model's down receipt has (trial 16): nothing left reads the same on every target
        counts = {k: len(receipt[k]) for k in ("deleted", "kept", "leftovers")}
        emit.emit("receipt", "succeeded", {**counts, "billable": receipt["billable"]})
        return {"deployment": dep, "command": "down", "target": TargetName.CLUSTER, "receipt": receipt}


def refuse_in_use(dep: str) -> None:
    """cluster-in-use (ruling 55): refused while an EKS deployment this machine made still runs on the cluster."""
    eks_arn = Ledger(state.ledger_path(dep)).replay().settings.get("eks_arn")
    if eks_arn and (busy := spec.in_use(state.load_index(), eks_arn, eks_headers())):
        raise GpuboxError(
            "preflight",
            "cluster-in-use",
            f"EKS deployments still run on this cluster: {', '.join(busy)}",
            "; ".join(f"gpubox down -d {d}" for d in busy) + ", then delete again",
        )


def eks_headers() -> dict[str, dict]:
    """Each EKS deployment's ledger header cluster_arn and its last approved command (in_use's input)."""
    out = {}
    for d, e in (state.load_index().get("deployments") or {}).items():
        if e.get("target") != TargetName.EKS:
            continue
        header = Ledger(state.ledger_path(d)).replay().header or {}
        out[d] = {"cluster_arn": header.get("cluster_arn"), "last_command": (state.last_plan(d) or {}).get("command")}
    return out


def fixed_cost(header: dict | None, price: dict | str | None, now: float) -> dict:
    """The cluster's own parts' bill, from its creation (the ledger header) to this delete at the plan's $/h (first-user
    trial 8: the receipt gave counts only); the nodes its node pools launched bill on top, at their EC2 rates."""
    if not header or not isinstance(price, dict):
        return {}
    from datetime import datetime

    start = datetime.fromisoformat(str(header["ts"]).replace("Z", "+00:00")).timestamp()
    hours = max(0.0, (now - start) / 3600)
    return {"hours": round(hours, 2), "usd_fixed": round(hours * float(price["usd"]), 2)}


def so_far(dep: str, doc: dict) -> Cost | None:
    """What fixed_cost would give at a delete now (offers.Offers.cost_so_far): None once the cluster is gone (`doc`, its
    status) or before its create's ledger header."""
    if doc.get("state") == "deleted":
        return None
    got = fixed_cost(
        Ledger(state.ledger_path(dep)).replay().header, (state.last_plan(dep) or {}).get("price_per_hour"), time.time()
    )
    return Cost(got["usd_fixed"], basis=CostBasis.OWN_PARTS) if got else None
