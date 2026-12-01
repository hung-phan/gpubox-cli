"""What a call acts on (InvokeTarget): the deployed state, as gpubox invoke, the page and /r/ read it, refused locally
before any AWS call when a call can't succeed."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import ids, state, targets
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.serve_runtime.contract import Contract
from gpubox.targets.deployed import DeployedRecord

if TYPE_CHECKING:
    from gpubox.config import AppConfig
    from gpubox.invoke.defaults import Defaults


@dataclass(frozen=True)
class InvokeTarget:
    """One deployment as a call sees it: the deployed state (config_for("invoke"): the ledger header and the deploy's
    carried plan fields), the account to pin the call to ("" when the index has none), its app dir, and the [models]
    slot (at) with its entry. It carries no wake: a call reads that last (Wake.of), after the body."""

    deployment: str
    cfg: AppConfig
    account: str
    app_dir: Path | None
    slot: int | None = None
    chosen: dict | None = None

    @classmethod
    def resolve(cls, dep: str) -> InvokeTarget:
        """A bad or unknown ID is refused (unknown-deployment) before any file under it is read; then one never
        deployed or taken down (not-deployed)."""
        entry = state.get_deployment(dep) if ids.is_id(dep) else None
        if entry is None:
            raise GpuboxError("preflight", "unknown-deployment", "no such deployment", "see gpubox ls")
        cfg = targets.config_for("invoke", dep)
        app_dir = Path(entry["app_dir"]) if entry.get("app_dir") else None
        return cls(dep, cfg, entry.get("account") or "", app_dir)

    def at(self, model: str | None) -> InvokeTarget:
        """The call's [models] slot (part D): `model`'s, slot 0 on a [models] deployment without one, None on a
        single-model one; an unknown model is refused (model_slot)."""
        from gpubox.targets.sagemaker.wake import model_slot  # boto3: on use

        slot, chosen = model_slot(self.deployment, model)
        return replace(self, slot=slot, chosen=chosen)

    def contract(self) -> Contract:
        """What is deployed (the slot's own contract for an extra [models] model), never gpubox.toml's."""
        if self.chosen:
            return Contract.from_dict(self.chosen["contract"])
        return DeployedRecord(self.deployment).contract()

    def defaults(self) -> Defaults:
        """The app's invoke defaults from its app dir ([invoke], which has no cloud effect, and its playground.json);
        a mid-edit gpubox.toml blocks no call (M5)."""
        from gpubox.invoke.defaults import for_app

        return for_app(self.app_dir, lenient=True)

    def pinned(self, message: str, fix: str) -> InvokeTarget:
        """Refused (unpinned) when the index has no account to pin the call to; EKS pins the kube context instead
        (portforward.Forwards.port). Each surface says it in its own words."""
        if not self.account and self.cfg.target != TargetName.EKS:
            raise GpuboxError("preflight", "unpinned", message, fix)
        return self
