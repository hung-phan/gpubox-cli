"""Read a Hub model's metadata for init and plan (spec section 3, `detect/`): its generic task kind, a hardware hint,
and the refusals that are real constraints. It selects no model code: every model gets the same generic app."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect.configs import RepoFiles, read, with_weights_dtype
from gpubox.detect.rules import accelerator, check, staged_bytes, task_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.detect.hub import HubMeta
    from gpubox.ship.sources import WeightsSource


@dataclass(frozen=True)
class Detection:
    meta: HubMeta
    task: str | None  # the Hub's pipeline_tag (or the library family's task): a hint, never a code path
    accelerator: str  # cpu | gpu: plan's default hardware when gpubox.toml sets no instance_type
    files: RepoFiles = field(default=RepoFiles.EMPTY)  # config.json and the other small files at meta.sha


def detect(
    repo: str,
    revision: str = "main",
    *,
    target: str = "sagemaker",
    patterns: Sequence[str] = (),
    init: bool = False,
    source: WeightsSource | None = None,
) -> Detection:
    """The size refusal uses the allowlist of the target deployed to: only SageMaker's (M1). A gated or private repo
    is read with the person's own Hugging Face login, which hub.fetch checks on every read (M2b). config.json is read
    as vLLM reads its dtype: the weights' own when it names none (configs.with_weights_dtype). The size checks read the
    weights as a CPU copy runs them, in float32 (sizing.cpu_bytes: Task 16 review I1). `patterns`: gpubox.toml's
    model_files, which make_plan passes, so the refusals and the sizes read the selection prepare stages; `init`:
    init's read (rules.check). `source`: a folder or an S3 prefix (ship.sources) read instead of the Hub repo."""
    from gpubox.ship.sources import HubSource  # boto3 on first use only

    src = source or HubSource(repo, revision)
    meta = src.meta(patterns)
    # a gated or private repo the reader's login can't read stopped in fetch (M2b)
    files = with_weights_dtype(read(meta, src.read), dict(meta.dtypes))
    check(meta, sized=target == "sagemaker", config=files.config, patterns=patterns, init=init)
    task = task_of(meta)
    staged = staged_bytes(meta, patterns)
    cpu_size = cpu_bytes(dict(meta.dtypes), files.config, staged)
    return Detection(meta=meta, task=task, accelerator=accelerator(task, staged, cpu_size), files=files)
