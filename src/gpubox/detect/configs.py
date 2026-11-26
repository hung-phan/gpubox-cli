"""The small files of a Hub repo that decide its task, contract and engine (task-endpoints study 2.2 and 6.3), read at
the commit plan pins, never the weights. Files are read only when the repo's file list has them, at most 8 MiB each.

The files are untrusted input: they are size-capped before any parse, only parsed as JSON or kept as text (nothing
is evaluated, no remote code runs), read only through a path that stays inside the Hub cache, and every string from
them or about them that reaches an error goes through the escaper."""

from __future__ import annotations

import json
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, ClassVar

from gpubox import engines
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpubox.detect.hub import HubMeta

TEI_ENCODER_CONFIG = "sentence_bert_config.json"  # the sentence-encoder config whose max_seq_length TEI reads
CROSS_ENCODER_KEY = "sbert_ce_default_activation_function"  # config.json: the cross-encoder signal (study 2.2)
DIT_CONFIG = "transformer/config.json"  # a diffusion pipeline's DiT (its quantization_config is here)
JSON_FILES = (
    "config.json",
    "tokenizer_config.json",
    "generation_config.json",
    "modules.json",
    "config_sentence_transformers.json",
    TEI_ENCODER_CONFIG,
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",  # AutoVideoProcessor's: its auto_map is one repo_code checks
    "1_Pooling/config.json",
    "hf_quant_config.json",  # ModelOpt 0.29 and before: vLLM reads it when config.json has no quantization_config
    "model_index.json",  # a diffusion pipeline's: its _class_name is the pipeline SGLang runs
    "modular_model_index.json",  # a modular pipeline's, which SGLang reads when there is no model_index.json
    DIT_CONFIG,
)
DIFFUSION_FILES = frozenset({"model_index.json", "modular_model_index.json", DIT_CONFIG})  # SGLang's only (broken)
TEXT_FILES = ("chat_template.jinja",)
MAX_FILE = 8 * 2**20


def module_prefix(path: str) -> str:
    """A modules.json module's folder in the Hub's own form, ready for a file name to be joined on: "./x", "x" and
    "x/" all give "x/", and the repo root gives "". A model's own modules.json writes the path any of those ways (the
    library that writes that file does not canonicalize it), and every reader looked it up raw, so a ./-prefixed
    module's files were asked of the Hub under one name and looked up under another, and were never found (audit
    2026-11-17)."""
    folder = str(PurePosixPath(path or "."))
    return "" if folder == "." else f"{folder}/"


@dataclass(frozen=True)
class RepoFiles:
    present: frozenset[str] = frozenset()
    docs: dict = field(default_factory=dict)  # repo path -> parsed JSON
    chat_template: str = ""
    # DIFFUSION_FILES that aren't valid JSON, by path: refused only when the repo routes to SGLang (select.sglang)
    broken: dict[str, GpuboxError] = field(default_factory=dict)
    EMPTY: ClassVar[RepoFiles]

    def _doc(self, path: str) -> dict:
        d = self.docs.get(path)
        return d if isinstance(d, dict) else {}

    @property
    def config(self) -> dict:
        return self._doc("config.json")

    @property
    def architectures(self) -> list[str]:
        """config.json's architectures, the string ones only."""
        a = self.config.get("architectures")
        return [x for x in a if isinstance(x, str)] if isinstance(a, list) else []

    @property
    def tokenizer_config(self) -> dict:
        return self._doc("tokenizer_config.json")

    @property
    def generation_config(self) -> dict:
        return self._doc("generation_config.json")

    @property
    def model_index(self) -> dict:
        """model_index.json, else modular_model_index.json (SGLang's _local_model_index_path)."""
        return self._doc("model_index.json" if "model_index.json" in self.docs else "modular_model_index.json")

    @property
    def dit_config(self) -> dict:
        return self._doc(DIT_CONFIG)

    @property
    def st_config(self) -> dict:
        return self._doc("config_sentence_transformers.json")

    @property
    def encoder_config(self) -> dict:
        """The sentence-encoder config vLLM 0.31.1 reads: the first non-empty one in its order (vllm.json max_len
        encoder_config_files; vLLM's get_sentence_transformer_tokenizer_config). sizing applies
        its max_seq_length whenever it has one, as vLLM does."""
        return next((d for name in engines.VllmCaps.load().encoder_config_files if (d := self._doc(name))), {})

    @property
    def tei_encoder_config(self) -> dict:
        """The sentence-encoder config whose max_seq_length sizes TEI's queue (engine_env.tei_input_tokens: F3). Only
        TEI_ENCODER_CONFIG is read: TEI 1.9.4 reads the first of several such names, falls back to
        max_trained_positions and subtracts a padding offset for some model types, so its length is at most the one
        gpubox reads and the estimate errs safe (final re-review SEL-RR-5)."""
        return self._doc(TEI_ENCODER_CONFIG)

    @property
    def modules(self) -> list[dict]:
        m = self.docs.get("modules.json")
        return [x for x in m if isinstance(x, dict)] if isinstance(m, list) else []

    @property
    def label_count(self) -> int:
        """The Hub config rule: id2label's size, else num_labels, else 2 (PretrainedConfig's default)."""
        id2label = self.config.get("id2label")
        if isinstance(id2label, dict) and id2label:
            return len(id2label)
        n = self.config.get("num_labels")
        return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 2

    @property
    def is_regression(self) -> bool:
        return self.config.get("problem_type") == "regression"

    @property
    def is_cross_encoder(self) -> bool:
        return CROSS_ENCODER_KEY in self.config or self.st_config.get("model_type") == "CrossEncoder"

    def module_config(self, kind: str) -> dict:
        """The config of the first modules.json module whose type ends with `kind` (Pooling, Dense, ...).
        With no modules.json, TEI's own default place: 1_Pooling/config.json."""
        for m in self.modules:
            if str(m.get("type", "")).endswith("." + kind):
                return self._doc(module_prefix(str(m.get("path") or ".")) + "config.json")
        return self._doc("1_Pooling/config.json") if kind == "Pooling" else {}

    def has(self, path: str) -> bool:
        return path in self.present or any(p.startswith(path.rstrip("/") + "/") for p in self.present)


RepoFiles.EMPTY = RepoFiles()


def with_weights_dtype(files: RepoFiles, params: dict[str, int]) -> RepoFiles:
    """The files with config.json as vLLM reads its dtype (sizing.with_weights_dtype: the weights' dtype, from the
    Hub's per-dtype parameter counts, when config.json names none). Unchanged without a config.json table."""
    from dataclasses import replace

    from gpubox.contracts.sizing import with_weights_dtype as filled

    config = files.docs.get("config.json")
    if not isinstance(config, dict):
        return files
    out = filled(config, params)
    return files if out is config else replace(files, docs={**files.docs, "config.json": out})


def _too_large(repo: str, path: str, size: int) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "repo-file-too-large",
        f"{shown(repo)}'s {shown(path)} is {size} bytes, over the {MAX_FILE} byte cap",
        "pick another revision",
    )


def _template(docs: dict, texts: dict[str, bytes]) -> str:
    if "chat_template.jinja" in texts:
        return texts["chat_template.jinja"].decode("utf-8", errors="replace")
    for path in ("tokenizer_config.json", "chat_template.json"):
        doc = docs.get(path)
        t = doc.get("chat_template") if isinstance(doc, dict) else None
        if isinstance(t, list):  # named templates: the default one, else the first
            named = [x for x in t if isinstance(x, dict)]
            t = next(
                (x.get("template") for x in named if x.get("name") == "default"),
                named[0].get("template") if named else "",
            )
        if isinstance(t, str) and t:
            return t
    return ""


def parse(present: set[str] | frozenset[str], texts: dict[str, bytes]) -> RepoFiles:
    """Pure: bytes in, RepoFiles out. A file over the cap is refused before it is parsed."""
    docs, broken = {}, {}
    for path, raw in texts.items():
        if len(raw) > MAX_FILE:
            raise _too_large("the repo", path, len(raw))
        if path.endswith(".json"):
            try:
                docs[path] = json.loads(raw)
            except (ValueError, RecursionError) as e:  # a small, deeply nested file overruns the parser's stack
                err = GpuboxError(
                    "preflight",
                    "bad-repo-file",
                    f"the repo's {shown(path)} isn't valid JSON ({shown(str(e))})",
                    "pick another revision",
                )
                if path not in DIFFUSION_FILES:
                    raise err from e
                broken[path] = err
    return RepoFiles(present=frozenset(present), docs=docs, chat_template=_template(docs, texts), broken=broken)


def _wanted(meta: HubMeta, modules: list[dict]) -> list[str]:
    names = {n for n, _ in meta.files}
    module_files = {
        module_prefix(m["path"]) + "config.json" for m in modules if m.get("path") and isinstance(m.get("path"), str)
    }
    # vendored, small JSON files
    encoders = [f for f in engines.VllmCaps.load().encoder_config_files if f not in JSON_FILES]
    from gpubox.ship.weights import index_reads  # the indexes staging follows (ship.weights.indexed)

    wanted = dict.fromkeys((*JSON_FILES, *encoders, *TEXT_FILES, *sorted(module_files), *index_reads(list(names))))
    return [p for p in wanted if p in names]


def _inside(path: Path, root: Path) -> Path:
    """The real file behind `path`, only when it is a regular file inside `root` (the Hub cache); else None-ish error.
    The cache's own snapshot links point into its blobs folder, which is inside root."""
    real = path.resolve()
    if not real.is_relative_to(root.resolve()) or not real.is_file():
        raise GpuboxError(
            "preflight", "bad-repo-file", f"{shown(path.name)} resolves outside the Hub cache", "clear the Hub cache"
        )
    return real


def _read_capped(real: Path, repo: str, path: str) -> bytes:
    """Open the cached file without following a link or blocking on a pipe, take its size from the open file (the
    listing could be stale or wrong), refuse over the cap before any read, then read at most cap + 1."""
    fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):  # pragma: no cover  _inside saw a regular file; only a swap since then
            raise GpuboxError(
                "preflight", "bad-repo-file", f"{shown(path)} isn't a regular file", "clear the Hub cache"
            )
        if st.st_size > MAX_FILE:
            raise _too_large(repo, path, st.st_size)
        data = fh.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:  # pragma: no cover  only a file that grows between the fstat and the read
        raise _too_large(repo, path, len(data))
    return data


def _download(meta: HubMeta, path: str, tries: int = 3) -> bytes:
    from huggingface_hub import constants, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError

    from gpubox.detect.hub import HUB_ERRORS, PRIVATE_FIX, access_fix, hub_failure, retryable

    size = dict(meta.files).get(path, 0)
    if size > MAX_FILE:
        raise _too_large(meta.repo, path, size)
    for attempt in range(tries):
        try:
            real = _inside(Path(hf_hub_download(meta.repo, path, revision=meta.sha)), Path(constants.HF_HUB_CACHE))
            return _read_capped(real, meta.repo, path)
        except GatedRepoError as e:  # 401/403 after the terms or token: asking again won't change it
            raise GpuboxError(
                "preflight",
                "gated-repo",
                f"{shown(meta.repo)} is gated, so {shown(path)} can't be read",
                access_fix(meta.repo, meta.approval),
            ) from e
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:  # 404: asking again won't help
            raise GpuboxError(
                "preflight",
                "model-not-found",
                f"{shown(meta.repo)} or its {shown(path)} at {shown(meta.sha)} isn't on the Hugging Face Hub",
                f"check the model ID and revision; {PRIVATE_FIX}",
            ) from e
        except HUB_ERRORS as e:  # F4: hub.fetch's rule, so a dropped download is hub-unavailable, never a traceback
            if not retryable(e) or attempt + 1 == tries:
                cause = f"couldn't read {shown(meta.repo)}'s {shown(path)}: {type(e).__name__}"
                listed = f"the Hub listed it at {shown(meta.sha[:12])}; plan again, and if it repeats the repo changed"
                raise hub_failure(e, cause, listed) from e
            time.sleep(2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover  the loop returns or raises


def read(meta: HubMeta, get: Callable[[HubMeta, str], bytes] | None = None) -> RepoFiles:
    """The repo's small files at meta.sha, through `get` (a WeightsSource's read; the Hub's by default). modules.json
    first: it names the module configs to read."""
    get = get or _download
    texts: dict[str, bytes] = {}
    if "modules.json" in {n for n, _ in meta.files}:
        texts["modules.json"] = get(meta, "modules.json")
    first = parse({"modules.json"} & texts.keys(), texts)
    for path in _wanted(meta, first.modules):
        if path not in texts:
            texts[path] = get(meta, path)
    return parse({n for n, _ in meta.files}, texts)
