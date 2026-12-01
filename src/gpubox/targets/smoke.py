"""The approved plan's smoke request, which every serving target sends once the deployment is up."""

from __future__ import annotations

from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE


def smoke_of(plan: dict) -> dict:
    """The plan's smoke request (the app's default call, invoke/defaults.py); a plan from before plans carried one
    sends the generic `{}`. One that carries only its summary (N2: no body) is refused, never sent as an empty body;
    aws.approve_operator checks it before any write."""
    req = plan.get("smoke") or GENERIC_SMOKE
    if "body_base64" not in req:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the approved plan's smoke request has no body, only its summary",
            "plan again and approve the new plan",
        )
    return req
