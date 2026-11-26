"""The wake a SageMaker call at 0 copies may act on (Wake), the [models] slot a call goes to (model_slot), and the
inference component's copy counts."""

from __future__ import annotations

from dataclasses import dataclass

from gpubox import state, targets
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ledger import Ledger
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker import render


def wants_wake(wake: str, current: int, desired: int, target_max: int | None) -> bool:
    """Whether a call asks for a copy itself (pure): only a deployment whose consent said traffic wakes it, with no
    copy serving and none asked for yet (one already asked for answers `waking`), and only while its scalable target's
    MaxCapacity allows one. A runtime-config update isn't bounded by that cap, so after `gpubox stop` or a warm
    window's end (MaxCapacity 0 both) the call must not wake it (review E-1). It asks for one instance's copies
    (Endpoint.wake_copies): target tracking adds the rest of an auto deployment's, up to its max."""
    return wake == "traffic" and current == 0 and desired == 0 and (target_max or 0) >= 1


@dataclass(frozen=True)
class Wake:
    """What a call at 0 copies may do (Endpoint.wake): "traffic" asks for `copies` (one instance's: the ledger's k);
    "start" wakes nothing."""

    mode: str = "start"
    copies: int = 1

    @classmethod
    def of(cls, dep: str, slot: int | None = None) -> Wake:
        """The wake a call may act on, and the copies it asks for (one instance's: the ledger's k). Reads the index,
        the ledger and plan.json: call it off the event loop. The deployment's approved wake (the last deploy's or
        start's, targets.last_window), but `traffic` only while the deployment is whole. Once `down` has begun (the
        index says down-incomplete or deleted) or the ledger no longer has the wake alarm live (down's first phase
        deletes it: STOP_BILLING) or scale to zero armed (start's own precondition: a copy with nothing to release it
        would bill), a call must not start a copy: `start`."""
        if str(targets.last_window(dep).get("wake", "start")) != "traffic":
            return cls()
        if (state.get_deployment(dep) or {}).get("state") in {"down-incomplete", "deleted"}:
            return cls()
        st = Ledger(state.ledger_path(dep)).replay()
        alarm = ("alarm", render.ResourceNames.of(dep, slot).alarm) in {
            (r.resource_kind, r.name) for r in st.live() if r.status == "created"
        }
        return cls("traffic", LedgerView(st).per_instance) if alarm and scaling_armed(st, dep, slot) else cls()


def model_slot(dep: str, name: str | None) -> tuple[int | None, dict | None]:
    """The slot a call goes to and its [models] entry (part D): `name`'s, slot 0 (the main model) without one on a
    [models] deployment, None on a single-model one. An unknown name, or a name on a single-model deployment, is
    refused before any AWS call."""
    models = DeployedRecord(dep).facts().get("models") or []
    if name is None:
        return (0 if models else None), None
    if not models:
        raise GpuboxError(
            "preflight", "no-models", f"{dep} serves one model, so there is no model to pick", "drop --model"
        )
    found = next((m for m in models if m.get("name") == name), None)
    if found is None:
        raise GpuboxError(
            "preflight",
            "unknown-model",
            f"{dep} has no model {shown(name)}",
            f"pass --model one of: {', '.join(shown(m['name']) for m in models)}",
        )
    return found["slot"], found


def target_max(scaling, ic: str) -> int | None:
    """The IC's scalable target's MaxCapacity (one control-plane read, only at 0 copies), or None without one."""
    found = scaling.describe_scalable_targets(
        ServiceNamespace="sagemaker", ResourceIds=[f"inference-component/{ic}"], ScalableDimension=render.DIM
    )["ScalableTargets"]
    return found[0]["MaxCapacity"] if found else None


def scaling_armed(st, dep: str, slot: int | None = None) -> bool:
    """Scale to zero is armed once the ledger has the scalable target and target tracking `created`: target tracking
    releases an idle copy (plan_lifecycle and teardown.left_billing mean the same)."""
    n = render.ResourceNames.of(dep, slot)
    made = {(r.resource_kind, r.name) for r in st.live() if r.status == "created"}
    return ("scalable-target", n.resource_id) in made and ("scaling-policy", n.tt_policy) in made


def copies(sm, ic: str) -> tuple[int, int]:
    return copy_counts(sm.describe_inference_component(InferenceComponentName=ic))


def copy_counts(described: dict) -> tuple[int, int]:
    """A response without RuntimeConfig counts as 0 copies: it fails closed, so InvokeEndpoint is never called."""
    rc = described.get("RuntimeConfig", {})
    return rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0)
