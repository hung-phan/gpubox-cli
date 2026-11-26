"""The calls a deployment takes, one class per target behind one Protocol (DeploymentCaller): SageMaker's
InvokeEndpoint (invoke.sagemaker.SageMakerCaller), an EKS port-forward (invoke.eks.EksCaller) and Bedrock's Converse
(invoke.bedrock.BedrockCaller). Each surface (gpubox invoke, the page, /r/) connects its caller its own way; what a
call may carry and whether it streams are asked of the class (CALLERS) before any AWS call or stream slot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from gpubox.config import TargetName
from gpubox.invoke.bedrock import BedrockCaller
from gpubox.invoke.eks import EksCaller
from gpubox.invoke.sagemaker import SageMakerCaller

if TYPE_CHECKING:
    from gpubox.invoke.reply import Reply
    from gpubox.invoke.request import InvokeRequest
    from gpubox.invoke.stream import Stream
    from gpubox.serve_runtime.contract import Contract, RouteSpec


class DeploymentCaller(Protocol):
    @staticmethod
    def check(doc: object, /) -> None:
        """Refuses a body the target can't carry, before any credential or call."""
        ...

    @staticmethod
    def streams(contract: Contract, spec: RouteSpec, doc: object, /) -> bool:
        """Whether the call goes out as a stream (decided before its stream slot is taken)."""
        ...

    def call(self, req: InvokeRequest) -> Reply: ...

    def stream(self, req: InvokeRequest, family: str) -> Stream | Reply: ...


CALLERS: dict[TargetName, type[DeploymentCaller]] = {
    TargetName.SAGEMAKER: SageMakerCaller,
    TargetName.EKS: EksCaller,
    TargetName.BEDROCK: BedrockCaller,
}
