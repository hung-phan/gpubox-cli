"""gpubox expose: print the manifest that puts an EKS deployment behind a load balancer. Prints only, never applies."""

import sys
from typing import Annotated

import typer

from gpubox import state
from gpubox.cli.base import Globals, handle, print_json, with_globals
from gpubox.config import TargetName
from gpubox.errors import GpuboxError, UsageError

WHY: dict[str | None, str] = {
    TargetName.SAGEMAKER: "a SageMaker endpoint is reached by IAM-signed InvokeEndpoint (gpubox invoke), with no load balancer",
    TargetName.BEDROCK: "a Bedrock model is reached by IAM-signed Converse or InvokeModel, with no load balancer",
}


@with_globals
def expose(
    nlb: Annotated[bool, typer.Option("--nlb", help="A Network Load Balancer (the default).")] = False,
    alb: Annotated[bool, typer.Option("--alb", help="An Application Load Balancer.")] = False,
    internet_facing: Annotated[
        bool, typer.Option("--internet-facing", help="Reachable from the internet (the default is internal).")
    ] = False,
    *,
    g: Globals,
) -> None:
    """Print a manifest that exposes an EKS deployment through a load balancer (read-only; you apply it)."""
    with handle(g, "expose") as run:
        from gpubox.targets.eks import expose as eks_expose  # in the command: cli imports no botocore at load

        if nlb and alb:
            raise UsageError("pass --nlb or --alb, not both")
        res = run.resolve(gated=False)
        target = (state.get_deployment(res.deployment) or {}).get("target")
        if target != TargetName.EKS:
            raise GpuboxError(
                "preflight",
                "not-for-target",
                f"`gpubox expose` is for EKS deployments: {WHY.get(target, f'a {target} deployment has no serving address to put a load balancer on')}",
                "a deployment on EKS (gpubox deploy --on eks) can be exposed",
            )
        kind = eks_expose.Kind.ALB if alb else eks_expose.Kind.NLB
        text = eks_expose.for_deployment(res.deployment, kind, internet_facing).text()
        if g.json_out:
            print_json({"v": 1, "command": "expose", "deployment": res.deployment, "manifest": text})
        else:
            sys.stdout.write(text)
