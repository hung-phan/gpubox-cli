"""SGLang's selection (SglangSelector): the native diffusion pipeline the pinned SGLang runs a repo with, never
through an overlay or a quantized checkpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import engines, instances
from gpubox.contracts import catalog, engine_args as knobs
from gpubox.detect.configs import RepoFiles
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.sglang_adapter.adapter import MODEL_ROOT

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.contracts.select.request import SelectionRequest
from gpubox.contracts.select.quant import quant_method
from gpubox.contracts.select.request import Selection

# SGLang's native diffusion engine (registry.get_model_info): a repo path with one of these in it goes to its generic
# fallback, which gpubox refuses at plan
SGLANG_QUANT_NAMES = ("-4bit", "-awq", "-gptq")
# SGLang's direct overlay repo (model_overlay.load_overlay_manifest_if_present): it fetches the manifest's source model
# at start
OVERLAY_MANIFEST = "_overlay/overlay_manifest.json"


def _diffusion_fix() -> str:
    """The catalog's own-code-on-a-GPU fix, its image-to-image refusal's second sentence: the text lives there only."""
    own = catalog.load().refused["image-to-image"].split(". ", 1)[1]
    return own[0].lower() + own[1:]


def _modular_misfit(files: RepoFiles, repo: str) -> str:
    """Why SGLang 0.5.22 can't load the repo's modular_model_index.json, which it reads without a model_index.json
    (_read_model_index): it loads each component from this repo's folder of the component's name, refusing another
    subfolder at start and never fetching another repo's. "" when it can."""
    if "model_index.json" in files.docs:
        return ""
    for name, spec in files.model_index.items():
        if not (isinstance(spec, list) and len(spec) == 3 and isinstance(spec[2], dict)):
            continue
        sub, source = spec[2].get("subfolder", name), spec[2].get("pretrained_model_name_or_path")
        if sub != name:
            return (
                f"its modular_model_index.json loads {shown(name)} from the subfolder {shown(str(sub))}, and "
                "SGLang loads each component only from the folder of its own name"
            )
        if source and str(source).lower() != repo.lower():  # the Hub's IDs ignore case
            return (
                f"its modular_model_index.json loads {shown(name)} from another repo, {shown(str(source))}, "
                "which SGLang never fetches: it loads each component from this repo"
            )
    return ""


def unstaged_components(files: RepoFiles, staged: Sequence[tuple[str, int]]) -> list[str]:
    """The component folders SGLang 0.5.22 requires at start that no staged file is in (verify_model_config_and_directory,
    lines 706-736 of its runtime utils module at v0.5.22): each model index key not starting with "_" whose spec is two
    strings (a modular index's first two: _read_model_index), else transformer and vae. None for a repo with no model
    index, which SGLang reads as one model."""
    if not {"model_index.json", "modular_model_index.json"} & set(files.docs):
        return []
    modular = "model_index.json" not in files.docs
    specs = {
        k: v[:2] if modular and isinstance(v, list) and len(v) == 3 and isinstance(v[2], dict) else v
        for k, v in files.model_index.items()
        if not k.startswith("_")
    }
    named = [k for k, v in specs.items() if isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v)]
    folders = {n.split("/", 1)[0] for n, _ in staged if "/" in n}
    return [k for k in named or ["transformer", "vae"] if k not in folders]


class SglangSelector:
    """SGLang's selection (a diffusion task's only engine)."""

    def check_args(self, req: SelectionRequest) -> None:
        knobs.check("sglang", req.args, accept_quality_risk=req.accept_quality_risk)

    def select(self, req: SelectionRequest) -> Selection:
        """SGLang's selection: the native pipeline SGLang would run the repo with (engines.SglangCaps.pipeline_of, from
        its repo-name table or the model index's class), never through an overlay it fetches at start (I6: an overlay
        source's ID, or a direct overlay repo) and never a quantized checkpoint; on a GPU."""
        task, meta, files, args, instance_type = req.task, req.meta, req.files, req.args, req.instance_type
        self.check_args(req)
        if files.broken:  # a diffusion file only SGLang reads (configs.DIFFUSION_FILES)
            raise next(iter(files.broken.values()))
        caps = engines.SglangCaps.load()
        named = files.model_index.get("_class_name")
        named = named if isinstance(named, str) else ""
        pipeline = caps.pipeline_of(meta.repo, named)
        if pipeline is None:  # a repo SGLang knows only by its other files (its config.json, a manifest) lands here too
            cause = (
                f"SGLang {caps.version} has no native pipeline for {shown(named)}"
                if named
                else "gpubox finds no "
                f"native SGLang {caps.version} pipeline for this repo: it has no model_index.json (or "
                "modular_model_index.json) class, and SGLang's repo-name table doesn't name it"
            )
            raise GpuboxError("preflight", "engine-not-for-model", cause, _diffusion_fix())
        misfit = _modular_misfit(files, meta.repo)
        if misfit:
            raise GpuboxError(
                "preflight",
                "engine-not-for-model",
                f"SGLang {caps.version} can't load this repo: {misfit}",
                _diffusion_fix(),
            )
        if caps.needs_overlay(meta.repo) or OVERLAY_MANIFEST in files.present:
            raise GpuboxError(
                "preflight",
                "sglang-needs-overlay",
                "SGLang completes this model with a companion repository it downloads "
                "at start, which a network-isolated copy can't",
                'serve it as your own code (task = "custom")',
            )
        dit = RepoFiles(docs={"config.json": files.dit_config})  # the DiT keeps its own quantization_config (M12)
        quant = quant_method(files) or quant_method(dit)
        if quant or any(q in meta.repo.lower() for q in SGLANG_QUANT_NAMES):
            found = f" ({shown(quant)})" if quant else ""
            raise GpuboxError(
                "preflight",
                "sglang-quantized",
                f"the checkpoint is quantized{found}, and gpubox hasn't checked SGLang "
                f"{caps.version}'s quantized diffusion paths, so it serves only unquantized diffusion "
                "checkpoints on it",
                "use the unquantized repo",
            )
        if instance_type and not instances.load()[instance_type].has_gpu:
            gpus = ", ".join(instances.shortlist(instances.picks("gpu")))
            raise GpuboxError(
                "preflight",
                "engine-needs-gpu",
                f"{task} runs on SGLang, which needs a GPU; {instance_type} is a CPU type",
                f"set instance_type to a GPU type: {gpus}",
            )
        model_id = str(args.get("model_id") or "")
        # SGLang's --model-id rule
        if model_id and model_id.lower() not in {h.rsplit("/", 1)[-1] for h in caps.hub_ids}:
            raise GpuboxError(
                "preflight",
                "engine-arg-bad-value",
                f"[engine_args] model_id = {shown(model_id)} names no model SGLang "
                f"{caps.version} registers, so it would ignore it",
                "set it to a registered model's name (the last part of its Hub ID, like the base model's), or remove it",
            )
        warnings = []
        if not model_id and not caps.by_name(meta.repo):
            if not caps.by_family(f"{MODEL_ROOT}/{meta.repo}", pipeline):  # the path the adapter gives SGLang
                raise GpuboxError(
                    "preflight",
                    "engine-not-for-model",
                    f"SGLang {caps.version} picks a model's settings by its name or its "
                    f"family, and it knows neither for {shown(meta.repo)} ({pipeline}), so it wouldn't start",
                    "set [engine_args] model_id to the base model's name if SGLang registers it, or "
                    + _diffusion_fix(),
                )
            warnings.append(
                {
                    "code": "sglang-settings-by-family",
                    "message": f"SGLang didn't register "
                    f"{shown(meta.repo)} by name, so it picks {pipeline}'s settings by family; if outputs look "
                    "wrong, set [engine_args] model_id to the base model's name",
                }
            )
        return Selection(
            task, "sglang", "gpu", f"SGLang serves the repo's {pipeline} natively", "", warnings=tuple(warnings)
        )
