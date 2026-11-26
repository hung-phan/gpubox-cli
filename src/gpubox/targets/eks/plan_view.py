"""An EKS plan document read by request kind (pure, read-only): the scans every EKS step made over plan["requests"]."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gpubox.serve_runtime import stamp
from gpubox.targets.eks.render import LLM_IMPORT


class Api(str, Enum):
    """A plan request's `api`, the call it makes. Formats as its bare value on every Python (no StrEnum on 3.10)."""

    APPLY = "kubectl:apply"
    DELETE = "kubectl:delete"
    NONE = "none"

    __str__ = str.__str__
    __format__ = str.__format__


class Kind(str, Enum):
    """A plan request's `kind`: the object or the record it is about."""

    SERVICEACCOUNT = "serviceaccount"
    CONFIGMAP = "configmap"
    RAYSERVICE = "rayservice"
    RAYJOB = "rayjob"
    STATEFULSET = "statefulset"
    SERVICE = "service"
    POD = "pod"
    BUNDLE = "bundle"
    WEIGHTS = "weights"
    DATASET = "dataset"
    RUNS = "runs"

    __str__ = str.__str__
    __format__ = str.__format__


@dataclass(frozen=True)
class EksPlan:
    """`raw`: a plan document, or {"requests": [...]} for a step that holds only the requests."""

    raw: dict

    @property
    def requests(self) -> list[dict]:
        return self.raw.get("requests") or []

    @property
    def applied(self) -> EksPlan:
        """The plan with only the requests kubectl applies, in plan order."""
        return EksPlan({**self.raw, "requests": [r for r in self.requests if r["api"] == Api.APPLY]})

    def find(self, kind: Kind) -> dict | None:
        """The first request of `kind`, or None."""
        return next((r for r in self.requests if r["kind"] == kind), None)

    def request(self, kind: Kind) -> dict:
        """The first request of `kind`; StopIteration when the plan has none (a plan bug)."""
        return next(r for r in self.requests if r["kind"] == kind)

    @property
    def is_llm(self) -> bool:
        """Whether the plan's RayService serves an LLM on Ray Serve LLM (ruling 35)."""
        rs = self.find(Kind.RAYSERVICE)
        return rs is not None and LLM_IMPORT in str(((rs.get("request") or {}).get("spec") or {}).get("serveConfigV2"))

    @property
    def flow(self) -> str:
        """The deploy's flow, on its RayService record (plan.deploy.requests_for); every other plan's is eks-deploy's."""
        return (self.find(Kind.RAYSERVICE) or {}).get("flow") or "eks-deploy"

    @property
    def wanted_bundle(self) -> str | None:
        """The digest the plan's replicas answer with (stamp.HEADER): its bundle record's, as render sets GPUBOX_BUNDLE
        from the same files (render.bundle_digest); None for a plan with no bundle record (a start that writes
        nothing)."""
        rec = self.find(Kind.BUNDLE)
        return stamp.tree_digest((rec["request"].get("FileSha256") or {}).items()) if rec else None
