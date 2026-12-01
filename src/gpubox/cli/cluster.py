"""gpubox cluster create|delete|tunnel: a private EKS Auto Mode cluster of your own."""

import contextlib
import dataclasses
import os
from typing import Annotated

import typer

from gpubox import (
    config,
    state,
    terminal,
)
from gpubox.cli.base import Globals, handle, with_globals
from gpubox.cli.lifecycle import _gated, _no_profile
from gpubox.config import TargetName, UserConfig, resolve_region
from gpubox.errors import (
    GpuboxError,
    UsageError,
)
from gpubox.targets.base import PlanOptions


def _cluster_of(name: str | None) -> str | None:
    """An unfinished gpubox-made cluster of this name (a create to resume), or None."""
    deps = state.load_index()["deployments"]
    return next(
        (
            d
            for d, e in sorted(deps.items())
            if e.get("target") == TargetName.CLUSTER
            and e.get("app") == name
            and e.get("state") not in {"ready", "deleted"}
        ),
        None,
    )


def _cluster_dep(g: Globals, *, down: bool = False) -> str:
    """-d, else the only gpubox-made cluster in the index. `down`: an M4d cluster (index target `hyperpod`) is one
    too, renamed `cluster` in the index so its delete plans and applies as one."""
    kinds = {"cluster", "hyperpod"} if down else {"cluster"}
    if g.deployment:
        if (state.get_deployment(g.deployment) or {}).get("target") not in kinds:
            raise GpuboxError(
                "preflight",
                "not-cluster",
                f"{g.deployment} isn't a gpubox-made cluster",
                "gpubox ls lists the deployments and their targets; gpubox down takes the others",
            )
        dep = g.deployment
    else:
        deps = [
            d
            for d, e in state.load_index()["deployments"].items()
            if e.get("target") in kinds and e.get("state") != "deleted"
        ]
        if len(deps) != 1:
            raise UsageError("pass -d with the cluster's deployment ID (gpubox ls lists them)")
        dep = deps[0]
    if (state.get_deployment(dep) or {}).get("target") == "hyperpod":
        state.update_deployment(dep, target=TargetName.CLUSTER)  # an older cluster recorded `hyperpod`: rename it
    return dep


def _tools(g: Globals, *, hyperpod: bool = True) -> None:
    from gpubox.targets.cluster import spec

    if missing := spec.missing_tools(hyperpod=hyperpod):
        raise GpuboxError(
            "preflight",
            "tool-missing",
            f"gpubox cluster needs {', '.join(missing)} on PATH",
            spec.install_hint(missing),
        )


@with_globals
def cluster_create(
    name: Annotated[str, typer.Option("--name", help="The cluster's name; its ID is <name>-<hex6>.")] = "cluster",
    gpu: Annotated[
        str | None, typer.Option("--gpu", hidden=True)
    ] = None,  # gone: a clear refusal, not "no such option"
    no_gpu: Annotated[
        bool,
        typer.Option("--no-gpu", help="Make no GPU NodePool (CPU workers only); GPU pools are on by default, no cap."),
    ] = False,
    capacity_reservation: Annotated[
        list[str] | None,
        typer.Option(
            "--capacity-reservation",
            help="An EC2 capacity reservation (cr-...) the GPU pools launch into first (repeatable; you already pay for it).",
        ),
    ] = None,
    hyperpod: Annotated[
        list[str] | None,
        typer.Option(
            "--hyperpod",
            help="Add a HyperPod instance group, TYPE:COUNT (repeatable; bills per node-hour until delete).",
        ),
    ] = None,
    task_governance: Annotated[
        bool | None,
        typer.Option(
            "--task-governance/--no-task-governance",
            help="With --hyperpod: install AWS's task governance add-on (no fee).",
        ),
    ] = None,
    vpc: Annotated[
        str | None,
        typer.Option("--vpc", help="Build in your VPC (private subnets with a NAT route); gpubox never changes it."),
    ] = None,
    subnets: Annotated[
        str | None,
        typer.Option(
            "--subnets",
            help="With --vpc: the private subnets to use, a,b[,c] in 2+ zones (default: one per zone, up to 3).",
        ),
    ] = None,
    mig: Annotated[
        str | None,
        typer.Option(
            "--mig",
            help="With --hyperpod: cut every HyperPod GPU group's GPUs by this MIG config (all-3g.20gb, mixed-...); no fee.",
        ),
    ] = None,
    log_retention_days: Annotated[
        int | None,
        typer.Option(
            "--log-retention-days",
            help="Days CloudWatch keeps the cluster's four log groups (default 30; a CloudWatch value: 1, 7, 14, 30, 90, ...).",
        ),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Create a private EKS Auto Mode cluster in your account. It bills until gpubox cluster delete. Consent-gated."""
    from gpubox import ids
    from gpubox.targets.cluster import spec

    with handle(g, "cluster create") as run:
        _no_profile(g)
        if gpu is not None:
            raise UsageError(
                "--gpu: the GPU pools have no cap; the account's EC2 quotas bound them. Drop --gpu (the "
                "pools are on by default; --no-gpu makes none)"
            )
        if subnets and not vpc:
            raise UsageError("--subnets works only with --vpc: they are subnets of your VPC")
        where = {"id": vpc, "subnets": subnets.split(",") if subnets else None} if vpc else None
        groups = [spec.hp_group(x) for x in hyperpod or []]
        dep = _cluster_dep(g) if g.deployment else _cluster_of(name)
        if dep is not None and state.cluster_spec_path(dep).exists():  # a resume: the saved spec, flags only over it
            doc = spec.resumed(
                spec.load(dep),
                no_gpu=no_gpu,
                hyperpod=groups,
                task_governance=task_governance,
                region=g.region,
                capacity_reservations=capacity_reservation,
                log_retention_days=log_retention_days,
                mig=mig or "",
            )
            if where and where["id"] != (doc["vpc"] or {}).get("id"):
                raise UsageError(
                    f"--vpc: {dep} is already being created where it was first planned; delete it to build elsewhere"
                )
            doc = spec.doc_of(
                doc["name"],
                doc["region"],
                doc["gpu"],
                [tuple(x) for x in doc["hyperpod"]],
                doc["task_governance"],
                doc["vpc"],
                doc["zones"],
                doc.get("capacity_reservations"),
                doc.get("log_retention_days", config.LOG_RETENTION_DEFAULT),
                doc.get("mig", ""),
                doc.get("zones_why", ""),
            )
        else:
            doc = spec.doc_of(
                name,
                resolve_region(g.region, None, UserConfig.load(), g.profile) or "",
                not no_gpu,
                groups,
                bool(task_governance),
                where,
                capacity_reservations=capacity_reservation,
                log_retention_days=log_retention_days or config.LOG_RETENTION_DEFAULT,
                mig=mig or "",
            )
        _tools(g, hyperpod=bool(doc["hyperpod"]))
        if dep is None:
            dep = ids.new_id(name)
            state.put_deployment(dep, {"target": TargetName.CLUSTER, "app": name, "state": "initialized"})
        spec.save(dep, doc)
        run.g = dataclasses.replace(g, deployment=dep)
        _gated(run, "deploy", PlanOptions())


@with_globals
def cluster_delete(*, g: Globals) -> None:
    """Delete a gpubox-made cluster and everything gpubox made for it; billing stops. Consent-gated."""
    with handle(g, "cluster delete") as run:
        _no_profile(g)
        run.g = dataclasses.replace(g, deployment=_cluster_dep(g, down=True))
        _gated(run, "down", PlanOptions())


@with_globals
def cluster_tunnel(*, g: Globals) -> None:
    """Hold the SSM tunnel to a gpubox-made cluster's private API open on 127.0.0.1 (no bill); Ctrl-C ends it."""
    from gpubox.ledger import Ledger
    from gpubox.targets.cluster import tunnel

    with handle(g, "cluster tunnel"):
        dep = _cluster_dep(g)
        st = Ledger(state.ledger_path(dep)).replay()
        port, instance, host = (st.settings.get(k) for k in ("tunnel_port", "ssm_instance", "eks_host"))
        if not (port and instance and host and st.header):
            raise GpuboxError(
                "preflight", "not-deployed", f"{dep} has no cluster to reach yet", f"gpubox cluster create -d {dep}"
            )
        _tools(g, hyperpod=False)  # the tunnel never clones the HyperPod chart
        from gpubox.targets import aws_session
        from gpubox.targets.cluster import spec
        from gpubox.targets.sagemaker import aws as sm_aws

        profile = g.profile or UserConfig.load().aws.profile
        region = st.header["region"]
        spec.check_identity(
            st.header, sm_aws.caller(aws_session.source_session(profile, region), region)["Account"], region
        )
        env = {**os.environ, **({"AWS_PROFILE": profile} if profile else {})}

        def forward():
            p = tunnel.start(
                instance=instance,
                host=host,
                port=int(port),
                region=region,
                env=env,
                log=state.dep_dir(dep) / "tunnel.log",
            )
            g.say(f"tunnel up on 127.0.0.1:{port} for {dep}; Ctrl-C ends it")
            return p

        with terminal.interrupt_on_hangup(), contextlib.suppress(KeyboardInterrupt):
            tunnel.hold(forward, int(port), host, say=g.say)
