"""What the pinned engines can serve, extracted from the images and sources by scripts/probe_engines.py (Task 2) and
vendored as data (vllm.json, vllm-cpu.json, tei.json, sglang.json; each records its source and sha256). Engine
capability data is not model code: these files are VENDORED in tests/unit/test_no_model_specific_code.py."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from importlib import resources


def _data(name: str) -> dict:
    return json.loads(resources.files("gpubox.engines").joinpath(name).read_text())


@dataclass(frozen=True)
class TeiCaps:
    version: str
    cpu: frozenset[str]
    gpu: frozenset[str]
    remote_code_types: frozenset[str] = frozenset()
    # the model types whose classifier head TEI's candle model loads (/predict, /rerank), per accelerator
    classifier_cpu: frozenset[str] = frozenset()
    classifier_gpu: frozenset[str] = frozenset()
    # the model types TEI's lib.rs runs only at float32 (it refuses any other dtype), per accelerator
    fp32_cpu: frozenset[str] = frozenset()
    fp32_gpu: frozenset[str] = frozenset()

    @classmethod
    @cache
    def load(cls) -> TeiCaps:
        """The contract of the pinned TEI image (engines/tei.json), read once."""
        d = _data("tei.json")
        return cls(
            d["version"],
            frozenset(d["model_types"]["cpu"]),
            frozenset(d["model_types"]["gpu"]),
            frozenset(d.get("remote_code_types", ())),
            frozenset(d.get("classifier_types", {}).get("cpu", ())),
            frozenset(d.get("classifier_types", {}).get("gpu", ())),
            frozenset(d.get("fp32_types", {}).get("cpu", ())),
            frozenset(d.get("fp32_types", {}).get("gpu", ())),
        )

    def model_types(self, accelerator: str) -> frozenset[str]:
        return self.cpu if accelerator == "cpu" else self.gpu

    def classifiers(self, accelerator: str) -> frozenset[str]:
        return self.classifier_cpu if accelerator == "cpu" else self.classifier_gpu

    def fp32_only(self, accelerator: str) -> frozenset[str]:
        return self.fp32_cpu if accelerator == "cpu" else self.fp32_gpu

    def cpu_only_classifier(self, model_type: str) -> bool:
        """A classifier head only TEI's CPU model loads (its flash model refuses it; tei.json classifier_types)."""
        return model_type in self.classifiers("cpu") - self.classifiers("gpu")


@dataclass(frozen=True)
class VllmCaps:
    version: str
    generate: frozenset[str]
    pooling: frozenset[str]
    score: frozenset[str]
    multimodal: frozenset[str]
    transcription: frozenset[str]
    tool_parsers: frozenset[str]
    reasoning_parsers: frozenset[str]
    flags: frozenset[str]
    routes: tuple[dict, ...]
    middleware: bool
    telemetry_opt_out: str
    # vLLM's architecture suffix rule (config/model.py _SUFFIX_TO_DEFAULTS): (suffix, runner, convert), in its order
    suffixes: tuple[tuple[str, str, str], ...] = ()
    # vLLM's max-length rules (config/model.py _get_and_verify_max_len): the length assumed when no config key names
    # one, the rope types whose max_position_embeddings is already scaled, and the model types it says the same of
    max_len_default: int = 2048
    rope_unscaled_types: frozenset[str] = frozenset()
    rope_prescaled_model_types: tuple[str, ...] = ()
    # and (its config utilities, model_arch_config_convertor.py) the sentence-encoder config names it tries in
    # order, the legacy rope types it renames, and model type -> (sub-config, key) its convertor reads the length from
    encoder_config_files: tuple[str, ...] = ()
    rope_type_renames: dict[str, str] = field(default_factory=dict)
    length_subconfigs: dict[str, tuple[str, str]] = field(default_factory=dict)
    # what vLLM runs only on its model-library backend, which gpubox doesn't count as served yet (decision D2)
    library_backend: frozenset[str] = frozenset()

    @classmethod
    @cache  # one per lock key
    def load(cls, key: str = "vllm") -> VllmCaps:
        """The contract of lock entry `key`'s pinned vLLM image (engines/<key>.json): vllm, the GPU image, or vllm-cpu,
        AWS's arm64 Graviton image, another vLLM version."""
        d = _data(f"{key}.json")
        a, length = d["architectures"], d.get("max_len", {})
        return cls(
            version=d["version"],
            generate=frozenset(a["generate"]),
            pooling=frozenset(a["pooling"]),
            score=frozenset(a["score"]),
            multimodal=frozenset(a["multimodal"]),
            transcription=frozenset(a.get("transcription", ())),
            tool_parsers=frozenset(d["tool_parsers"]),
            reasoning_parsers=frozenset(d["reasoning_parsers"]),
            flags=frozenset(d["flags"]),
            routes=tuple(d["routes"]),
            middleware=bool(d["middleware"]),
            telemetry_opt_out=d.get("telemetry_opt_out", ""),
            suffixes=tuple((s, r, c) for s, r, c in d.get("architecture_suffixes", ())),
            max_len_default=int(length.get("default", 2048)),
            rope_unscaled_types=frozenset(length.get("rope_unscaled_types", ())),
            rope_prescaled_model_types=tuple(length.get("rope_prescaled_model_types", ())),
            encoder_config_files=tuple(length.get("encoder_config_files", ())),
            rope_type_renames=dict(length.get("rope_type_renames", {})),
            length_subconfigs={t: (sub, key) for t, (sub, key) in length.get("length_subconfigs", {}).items()},
            library_backend=frozenset(a.get("library_backend", ())),
        )

    @property
    def architectures(self) -> frozenset[str]:
        return self.generate | self.pooling | self.score | self.multimodal | self.transcription

    def architectures_for(self, task: str) -> frozenset[str]:
        """The served architectures that run `task`."""
        if task in {"chat", "completion"}:
            return self.generate | self.multimodal
        if task == "vision-chat":
            return self.multimodal
        if task == "automatic-speech-recognition":
            return self.transcription
        if task == "embeddings":
            return self.pooling | self.generate
        return self.pooling | self.score | self.generate  # text-ranking

    def family(self, arch: str) -> str:
        """An architecture without the first of vLLM's suffixes it ends with: XForCausalLM, XModel and
        XForSequenceClassification are one family, X."""
        return next((arch.removesuffix(s) for s, _, _ in self.suffixes if arch.endswith(s)), arch)

    def same_family(self, own: list[str], arch: str, config: dict) -> bool:
        """I3: an overridden architecture stays in the checkpoint's family: the repo's own architecture's, or, with
        none in config.json, the model type's (re-review N5: vLLM then takes the model type's own class from the Hub
        library's model table, so the family is the model type, compared without case or separators)."""
        if own:
            return self.family(arch) == self.family(own[0])
        return bool(arch) and _alnum(self.family(arch)) == _alnum(str(config.get("model_type") or ""))

    def _swaps(self, arch: str, runner: str = "") -> list[str]:
        """registry._normalize_arch's candidates: the first suffix `arch` ends with (one whose default runner is
        `runner`, when given) swapped for each suffix in turn."""
        match = next((s for s, r, _ in self.suffixes if arch.endswith(s) and runner in {"", r}), "")
        return [arch.replace(match, s) for s, _, _ in self.suffixes] if match else []

    def resolve(self, arch: str, runner: str = "", among: frozenset[str] | None = None) -> str:
        """The registry architecture vLLM loads for `arch` on `runner` (preflight R56): itself when listed, else the
        first listed one its suffix swaps to, so `XForSequenceClassification` on the pooling runner is `XForCausalLM`
        with a classifier head. "" when vLLM doesn't serve it. `among`: the architectures to look in (default: the
        served ones)."""
        among = self.architectures if among is None else among
        if arch in among:
            return arch
        return next((b for b in self._swaps(arch, runner) if b in among), "")

    def generative_base(self, arch: str) -> str:
        """The text-generation architecture `arch` is built on by the same rule (an LLM's base model, its classifier),
        on vLLM's own model code or its model-library backend, or "": an encoder has no causal LM in vLLM's registry."""
        llms = self.generate | self.library_backend
        if arch in llms:
            return arch
        return next((b for b in self._swaps(arch) if b in llms), "")


@dataclass(frozen=True)
class SglangCaps:
    version: str
    pipelines: frozenset[str]  # SGLang's native pipeline_name values (its generic fallback pipeline left out)
    patterns: dict[str, str]  # registry.py's repo-name pattern -> pipeline table, in SGLang's order
    hub_ids: frozenset[str]  # the Hub IDs, lower-cased, whose settings SGLang chooses by name (register_configs)
    overlay_ids: frozenset[str]  # the source IDs SGLang serves through an overlay repo (model_overlay.py)
    telemetry_opt_out: str = ""
    name_excluded: frozenset[str] = frozenset()  # the Hub IDs, lower-cased, its name steps skip (by_name)
    detectors: tuple[list, ...] = ()  # its family detectors as data (scripts/probe_engines.py _detector), in order
    # the registered Hub IDs, lower-cased, whose DiT SGLang streams layer by layer, and in which performance modes
    dit_layerwise: dict[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    @cache
    def load(cls) -> SglangCaps:
        """The contract of the pinned SGLang DLC (engines/sglang.json), read once."""
        d = _data("sglang.json")
        return cls(
            version=d["version"],
            pipelines=frozenset(d["pipelines"]),
            patterns=dict(d["patterns"]),
            hub_ids=frozenset(i.lower() for i in d["hub_ids"]),
            overlay_ids=frozenset(d["overlay_ids"]),
            telemetry_opt_out=d.get("telemetry_opt_out", ""),
            name_excluded=frozenset(d["name_excluded"]),
            detectors=tuple(d["detectors"]),
            dit_layerwise={i: frozenset(m) for i, m in d["dit_layerwise"].items()},
        )

    def pipeline_of(self, repo: str, class_name: str) -> str | None:
        """The native pipeline SGLang runs `repo` with, in registry.get_model_info's order: the first pattern of its
        table that matches the lower-cased ID (one with "/" the whole ID or its short name, one without a substring),
        else the class model_index.json names (`class_name`); either only when SGLang has it natively. None: SGLang's
        generic fallback (for a table match too: SGLang doesn't read model_index.json then)."""
        path = repo.lower()
        for pattern, pipeline in self.patterns.items():
            p = pattern.lower()
            if (path == p or _short(path) == _short(p)) if "/" in p else p in path:
                return pipeline if pipeline in self.pipelines else None
        return class_name if class_name in self.pipelines else None

    def by_name(self, repo: str) -> bool:
        """Whether SGLang chooses `repo`'s settings by its name (registry._get_config_info steps 1 and 2): the ID is
        registered, or a registered short name is inside the repo's short name, both lower-cased (step 2 covers step 1),
        leaving out the IDs those steps skip (name_excluded)."""
        short = _short(repo.lower())
        return any(_short(h) in short for h in self.hub_ids - self.name_excluded)

    def layerwise_modes(self, repo: str, model_id: str = "") -> frozenset[str]:
        """The performance modes SGLang streams `repo`'s DiT layer by layer in (dit_layerwise), by the registered ID its
        name steps pick (registry._get_config_info: step 0, the ID whose short name is `model_id`, else step 2, whose
        short name is inside the repo's; each the longest ID first). None by family (step 3's order isn't modelled), and
        only what every ID of the longest matching length agrees on (SGLang's tie order isn't sealed): plan errs
        short."""
        short = _short(repo.lower())
        step0 = [h for h in self.hub_ids if _short(h) == model_id.lower()] if model_id else []
        hits = step0 or [h for h in self.hub_ids - self.name_excluded if _short(h) in short]
        if not hits:
            return frozenset()
        longest = max(map(len, hits))
        return frozenset.intersection(*(self.dit_layerwise.get(h, frozenset()) for h in hits if len(h) == longest))

    def by_family(self, path: str, pipeline: str) -> bool:
        """Whether one of SGLang's family detectors matches the model path it is given or the pipeline's name
        (registry._get_config_info step 3, after by_name's steps): when none does, SGLang finds no settings and won't
        start under --backend sglang."""
        return any(_detects(d, path) or _detects(d, pipeline) for d in self.detectors)

    def needs_overlay(self, repo: str) -> bool:
        """Whether SGLang serves `repo` through an overlay repo it fetches at start
        (model_overlay.resolve_model_overlay_target): as SGLang sees the repo-named local directory, its short name is a
        source's (compared with case, as SGLang does), or the ID is a source's in any case (the Hub's IDs ignore case:
        the same repo, which SGLang would load without its overlay)."""
        ids = self.overlay_ids
        return _short(repo) in {_short(i) for i in ids} or repo.lower() in {i.lower() for i in ids}


def _short(repo: str) -> str:
    """registry.get_model_short_name: the part after the last "/"."""
    return repo.rstrip("/").rsplit("/", 1)[-1]


def _detects(node: list, name: str) -> bool:
    """One sealed family detector on `name`: "in", "eq" or "re" on its lower-cased text ("lower"), that with "-" and
    "_" removed ("squash") or its part after the last "/" ("short"), under "all", "any" and "not"."""
    op, *args = node
    if op in {"all", "any", "not"}:
        found = (_detects(a, name) for a in args)
        return all(found) if op == "all" else any(found) if op == "any" else not next(found)
    low = name.lower()
    kind, s = args
    text = {"lower": low, "squash": low.replace("-", "").replace("_", ""), "short": _short(low)}[kind]
    return s in text if op == "in" else text == s if op == "eq" else re.search(s, text) is not None


def _alnum(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())
