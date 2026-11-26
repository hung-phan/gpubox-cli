"""What init is asked to write (InitRequest), what it reports (InitDoc), and the Initializer that writes it."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Protocol

from gpubox.config import TargetName
from gpubox.errors import UsageError

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class InitRequest:
    """init's and train init's flags, with the globals they read (--dir, --region, --context, -n). `target` is --on."""

    model_id: str | None = None
    blank: bool = False
    target: str = TargetName.SAGEMAKER
    instance_type: str | None = None
    image: str | None = None
    model: str | None = None  # --model, for --image only
    custom: bool = False
    weights: tuple[str, ...] = ()
    add_models: tuple[str, ...] = ()
    trust: bool = False
    dir: Path | None = None
    region: str | None = None
    context: str | None = None
    namespace: str | None = None

    def validate(self) -> None:
        """init's flag combinations, refused in this order: --custom for a model ID on sagemaker or eks, --model for
        --image only, and --image with none of a model ID, --blank, --weights or --add-model."""
        bedrock = self.target == TargetName.BEDROCK
        if self.custom and (self.blank or self.image is not None or bedrock):
            raise UsageError(
                "--custom writes your own Ray app for a Hub model: not with --blank, --image or --on bedrock"
            )
        if self.trust and (self.image is not None or bedrock):
            raise UsageError(
                "--trust-remote-code is for a Ray app on sagemaker or eks: not with --image or --on bedrock"
            )
        if self.weights and bedrock:
            raise UsageError("--weights is for your own Ray app on sagemaker or eks, not --on bedrock")
        if self.image is None:
            if self.model:
                raise UsageError("--model is for init --image: give init a model ID instead")
            return
        if self.weights:
            raise UsageError("--weights is for your own Ray app, not init --image")
        if self.add_models:
            raise UsageError("--add-model is for engine models: drop --image, or deploy the image on its own")
        if self.model_id or self.blank:
            raise UsageError("init --image takes no model ID or --blank: --model <id> adds a Hub model")
        if self.target != TargetName.SAGEMAKER:
            raise UsageError("--image applies only to --on sagemaker")


@dataclass(frozen=True, kw_only=True)
class InitDoc:
    """The init document (schema init), its fields in the document's key order."""

    v: int = 1
    deployment: str
    app_dir: str
    model: str
    revision: str
    task: str | None
    accelerator: str | None
    instance_type: str | None
    target: str
    gated: bool
    image: str | None = None  # init --image only
    engine: str
    routes: list[str]
    ui_routes: list[str]
    edit: list[str]
    files: list[str]
    engine_args: dict
    warnings: list[dict]
    weights: dict | None = None  # --weights only

    def to_dict(self) -> dict:
        """The document --json prints: image and weights only when set."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in {"image", "weights"} or getattr(self, f.name)
        }


class Initializer(Protocol):
    """Writes the app dir a request names (the example, gpubox.toml, then the index entry) and reports it."""

    def write(self, req: InitRequest) -> InitDoc: ...
