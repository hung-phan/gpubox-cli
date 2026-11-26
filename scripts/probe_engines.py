"""Pins and capability data for the vLLM, TEI and SGLang presets (task-endpoints plan Task 2, spike R0). $0: anonymous
public-ECR reads, one optional read-only ecr:DescribeImages for the TEI CUDA tag (after the identity pin's
sts:GetCallerIdentity), and local `docker --network none` probes of the pinned vLLM and SGLang images. Never writes to
AWS.

  uv run --group dev --group spike --group models python scripts/probe_engines.py write [--tei-cuda] [--from DIR]
  uv run --group dev --group spike --group models python scripts/probe_engines.py check [--image] [--from DIR]

`write` refreshes src/gpubox/engines/{vllm,vllm-cpu,ray-llm,sglang,tei}.json and docs/spikes/te/r0.json: one contract file per
vLLM or SGLang lock key (VLLM_KEYS, SGLANG_KEYS), each from its own pinned image (vllm-cpu is AWS's arm64 Graviton
image, another vLLM version; sglang.json is SGLang's diffusion pipelines and model tables, read_sglang); with
--tei-cuda it also resolves the TEI CUDA DLC's digest for TEI 1.9.4 (read-only, with GPUBOX_AWS_RO_PROFILE from .env,
through tests.harness.testenv's AWS config files) and prints the lock entry to add. With --from DIR it reads image copies
already made, one per key in DIR/<key> (its vllm, model_hosting_container_standards and /usr/local/bin scripts; for
sglang its multimodal_gen and bash_telemetry.sh), instead of pulling and copying the images.
The models group gives the Hub library's registered model types, which separate TEI's own implementations of
remote-code families from its stock ones.

`check` re-derives tei.json, re-seals each vLLM and SGLang contract file and holds it to its lock entry's image and that
image's engine version label (anonymous reads, no pull). Only `check --image` (pulling the images as `write` does, or reading
--from DIR) re-reads the images' source, so only it sees what `write` would change in a contract file or r0.json, after
a change to this script's readers.

Everything read from an image is read as source text (ast and regular expressions); nothing from it is imported here,
and the only process of an image that runs is one `python3 -c` that prints where the vllm package lives, with no
network. The SGLang image runs none: its source is copied out with docker cp. An image of another platform than the
host's (the arm64 one on an x86 host) runs no process at all: it is pulled and created for its platform, and its
Python's site-packages (SITE_PACKAGES) are tried with docker cp. The copies go to a temporary directory under .scratch/probe-engines/ (git-ignored), never /tmp. Route
conditions are ast.unparse output, which can change between Python minor versions: each contract file records the one
that wrote it, and a unit test holds it to .python-version.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # tests.harness.testenv: the tests' .env and AWS config files (worktrees search up)
LOCK = REPO / "src/gpubox/engines.lock.json"
OUT = REPO / "src/gpubox/engines"
EVIDENCE = REPO / "docs/spikes/te/r0.json"
SCRATCH = REPO / ".scratch/probe-engines"  # git-ignored: the image copies, never /tmp
PUBLIC = "https://public.ecr.aws"
MEDIA = (
    "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json"
)
# The vLLM lock entries, each with its own contract file: src/gpubox/engines/<key>.json
VLLM_KEYS = ("vllm", "vllm-cpu", "ray-llm")
# ray-llm (AWS's Ray LLM DLC, EKS's LLM image: M4b ruling 35) serves through Ray Serve LLM's OpenAI ingress, not vLLM's
# API server: its routes are that ingress's DEFAULT_ENDPOINTS, read as source text from beside the vllm package
RAY_INGRESS = "ray/llm/_internal/serve/core/ingress/ingress.py"
RAY_ROUTE = re.compile(r'app\.(get|post)\(\s*"([^"]+)"')
# The SGLang lock entries (engines/<key>.json the same way), and what the probe copies out of the image: SGLang's
# diffusion package and AWS's telemetry script
SGLANG_KEYS = ("sglang",)
SGLANG_GEN = "/sgl-workspace/sglang/python/sglang/multimodal_gen"
TELEMETRY = "/usr/local/bin/bash_telemetry.sh"
# Where a foreign-platform image's vllm package may live: its Python 3.12's site-packages (AWS's build config,
# .github/config/image/vllm/sagemaker-arm64-amzn2023.yml), its venv (VIRTUAL_ENV=/opt/venv) first
SITE_PACKAGES = tuple(f"{root}/lib/python3.12/site-packages" for root in ("/opt/venv", "/usr/local", "/usr"))
TEI_TAG = "v1.9.4"
TEI_COMMIT = "e80ef225ed0e6cb1717ce632a6a84b6cf211bb67"  # the commit v1.9.4 names (git ls-remote, 2026-10-14)
TEI_LIB = "backends/candle/src/lib.rs"
TEI_MODELS = "backends/candle/src/models"
TEI_RAW = f"https://raw.githubusercontent.com/huggingface/text-embeddings-inference/{TEI_COMMIT}"
TEI_REGISTRY = "683313688378"  # AWS's Hugging Face DLC registry (TEI), read-only
ROUTE_METHODS = ("get", "post", "put", "delete", "patch")
ADD_ARGUMENT = re.compile(r"add_argument\(\s*[\"']--([a-z0-9][a-z0-9-]*)[\"']")
# vLLM 0.31.1's model registry tables behind each capability (vllm/model_executor/models/registry.py). Scoring serves
# cross-encoders (sequence classification, one label) and late-interaction models (vllm/entrypoints/pooling/utils.py,
# enable_scoring_api); 0.31.1 has no separate cross-encoder table. library_backend is what vLLM runs only on its
# Transformers modeling backend, which gpubox doesn't count as served yet: plan refuses it (D2, product-decisions.md).
TABLES = {
    "generate": ("_TEXT_GENERATION_MODELS",),
    "pooling": ("_EMBEDDING_MODELS",),
    "score": ("_SEQUENCE_CLASSIFICATION_MODELS", "_LATE_INTERACTION_MODELS"),
    "multimodal": ("_MULTIMODAL_MODELS",),
    "library_backend": ("_TRANSFORMERS_SUPPORTED_MODELS",),
}
# What the arguments vLLM's CLI is generated from live in (one flag per public dataclass field). The frontend args have
# moved twice, so each entry lists every path a pinned image may keep them at, newest first: 0.33.0 holds them in
# entrypoints/common/, 0.31.1 in entrypoints/launchers/, 0.26 (ray-llm, the oldest pin) in entrypoints/openai/. A file
# at none of its paths is refused rather than read as empty, because reading it as empty is silent and wrong: when
# 0.33.0 moved the file, the probe found neither path it knew and wrote a contract missing 22 flags the image really
# takes, --api-key and --chat-template among them, which engine_args would then refuse as unknown flags.
ARG_CLASSES = (
    (("vllm/engine/arg_utils.py",), ("EngineArgs", "AsyncEngineArgs")),
    (
        (
            "vllm/entrypoints/common/cli_args.py",
            "vllm/entrypoints/launchers/cli_args.py",
            "vllm/entrypoints/openai/cli_args.py",
        ),
        ("BaseFrontendArgs", "FrontendArgs"),
    ),
)
ROUTERS = "vllm/entrypoints/launchers/api_server/routers.py"
STANDARDS = "model_hosting_container_standards"  # AWS's SageMaker hosting and supervisor library, beside vllm
# The image's start path in /usr/local/bin: the entrypoint, what it runs before vLLM, and the route middleware.
START_SCRIPTS = (
    "sagemaker_entrypoint.sh",
    "bash_telemetry.sh",
    "deep_learning_container.py",
    "sagemaker_args.py",
    "sagemaker_serve.py",
)
# Every env read on the vLLM image's start path, reviewed by hand against the pinned source: a name (or PREFIX*) ->
# (its family, whether it changes what runs, what it does). `write` refuses an env read that isn't here, and an entry
# no longer read, so a new pin's new path is reviewed before it lands; tests/unit/test_engines_lock.py asserts what
# r0.json records. Preflight R53: Task 10's FORBIDDEN_ENV refuses the families that change what runs.
STARTUP_ENV = {
    "STANDARD_AUTO_INSTALL_REQ": (
        "STANDARD_",
        True,
        (
            "standard-supervisor installs <model dir>/requirements.txt with uv or pip before vLLM starts, unless this is "
            "false, 0, no or off; a failed install stops the container"
        ),
    ),
    "STANDARD_PIP_ARGS": ("STANDARD_", True, "replaces that install's arguments: any package, index or file"),
    "SAGEMAKER_MODEL_PATH": (
        "SAGEMAKER_",
        True,
        "the model dir: its model.py is imported at app start, its requirements.txt installed before vLLM starts",
    ),
    "SAGEMAKER_*": (
        "SAGEMAKER_",
        True,
        (
            "SageMakerConfig's fields from SAGEMAKER_<FIELD> (stateful sessions, their expiry and storage path); "
            "SAGEMAKER_MODEL_PATH is of the family"
        ),
    ),
    "SAGEMAKER_TRANSFORMS_*": ("SAGEMAKER_", False, "JSON defaults for the LoRA and session request transforms"),
    "SAGEMAKER_CONTAINER_LOG_LEVEL": ("SAGEMAKER_", False, "the hosting library's log level"),
    "CUSTOM_SCRIPT_FILENAME": ("CUSTOM_", True, "the model-dir file imported at app start"),
    "CUSTOM_FASTAPI_PING_HANDLER": (
        "CUSTOM_",
        True,
        "a function spec (file.py:function or module:function, loaded as code) or a router path for /ping",
    ),
    "CUSTOM_FASTAPI_INVOCATION_HANDLER": ("CUSTOM_", True, "the same for /invocations"),
    "CUSTOM_PRE_PROCESS": ("CUSTOM_", True, "a function spec loaded as request middleware"),
    "CUSTOM_POST_PROCESS": ("CUSTOM_", True, "a function spec loaded as response middleware"),
    "CUSTOM_FASTAPI_MIDDLEWARE_THROTTLE": ("CUSTOM_", True, "a function spec loaded as throttle middleware"),
    "CUSTOM_FASTAPI_MIDDLEWARE_PRE_POST_PROCESS": ("CUSTOM_", True, "a function spec loaded as pre/post middleware"),
    "SUPERVISOR_*": (
        "SUPERVISOR_",
        True,
        (
            "SUPERVISOR_<SECTION>_<KEY> sets supervisord config: SUPERVISOR_PROGRAM__<NAME>_COMMAND adds a program running "
            "any command, SUPERVISOR_PROGRAM__APP_COMMAND replaces vLLM's, SUPERVISOR_INCLUDE_FILES includes other files"
        ),
    ),
    "SUPERVISOR_CONFIG_PATH": (
        "SUPERVISOR_",
        True,
        "where the generated supervisord config is written (a file there is overwritten)",
    ),
    "PROCESS_AUTO_RECOVERY": (
        "PROCESS_",
        True,
        "true runs vLLM under supervisord with restarts; false execs it directly (requirements install either way)",
    ),
    "PROCESS_MAX_START_RETRIES": ("PROCESS_", False, "supervisord's start retries"),
    "LOG_LEVEL": ("LOG_LEVEL", False, "the supervisor's and the hosting library's log level"),
    "SM_VLLM_*": (
        "SM_VLLM_",
        True,
        (
            "sagemaker_args.py turns each SM_VLLM_<FLAG> into vLLM's --<flag>: any CLI flag, --middleware and "
            "--trust-remote-code included"
        ),
    ),
    "SM_VLLM_MODEL": ("SM_VLLM_", True, "the model vLLM loads"),
    # Both are new in v2.8 and are the same move: the entrypoint hands the credential to vLLM through the variable
    # vLLM reads natively, then unsets its own name, so no `--api-key <key>` or `--hf-token <token>` reaches the
    # command line, which shows in `ps` and which standard-supervisor logs at startup.
    "SM_VLLM_API_KEY": (
        "SM_VLLM_",
        True,
        (
            "sagemaker_entrypoint.sh exports it as VLLM_API_KEY, which gates every request vLLM answers, and refuses "
            "a JSON list of keys (VLLM_API_KEY holds one)"
        ),
    ),
    "SM_VLLM_HF_TOKEN": (
        "SM_VLLM_",
        True,
        (
            "sagemaker_entrypoint.sh exports it as HF_TOKEN, which Hub downloads read, so it decides which gated "
            "weights load; empty, true and false are left alone, since a bare --hf-token means the saved login's token"
        ),
    ),
    "HF_MODEL_ID": (
        "HF_MODEL_ID",
        True,
        "the model vLLM loads, from the Hub, when SM_VLLM_MODEL is unset and /opt/ml/model is empty",
    ),
    "OPT_OUT_TRACKING": (
        "OPT_OUT_TRACKING",
        True,
        (
            "unset or not true: bash_telemetry.sh starts deep_learning_container.py, which calls instance metadata and an "
            "S3 URL"
        ),
    ),
    "TEST_MODE": ("TEST_MODE", False, "deep_learning_container.py's test mode"),
}
# What each vendored file's sha256 covers (tests/unit/test_engines_lock.py recomputes it).
COVERS = (
    "this file's keys without sha256, as JSON with sort_keys=True, separators=(',', ':') and ensure_ascii=False, "
    "UTF-8 encoded"
)


def _get(url: str, headers: dict | None = None) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as r:  # noqa: S310  fixed https URLs
        return r.read()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal(doc: dict) -> dict:
    """`doc` with `sha256_covers` and a `sha256` of every other key (COVERS), so a hand edit shows."""
    out = {k: v for k, v in doc.items() if k != "sha256"}
    out["sha256_covers"] = COVERS
    canonical = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {**out, "sha256": sha256(canonical.encode("utf-8"))}


def public_config(repo: str, digest: str) -> dict:
    """The image config of a public-ECR digest (anonymous token): labels, env, entrypoint; and the manifest's sha256."""
    token = json.loads(_get(f"{PUBLIC}/token/?scope=repository:{repo}:pull"))["token"]
    auth = {"Authorization": f"Bearer {token}", "Accept": MEDIA}
    raw = _get(f"{PUBLIC}/v2/{repo}/manifests/{digest}", auth)
    manifest = json.loads(raw)
    config = json.loads(_get(f"{PUBLIC}/v2/{repo}/blobs/{manifest['config']['digest']}", auth))
    c = config.get("config", {})
    return {
        "manifest_sha256": "sha256:" + sha256(raw),
        "labels": c.get("Labels") or {},
        "env": dict(e.split("=", 1) for e in c.get("Env") or []),
        "entrypoint": c.get("Entrypoint"),
        "compressed_bytes": sum(layer["size"] for layer in manifest.get("layers", [])),
    }


def label_version(labels: dict, framework: str) -> str:
    """`com.amazonaws.ml.engines.sagemaker.dlc.framework.<framework>.0-30-0` -> `0.30.0`; for vllm-server, the Ray LLM
    DLC's own `vllm_version` label where the image has one."""
    if framework == "vllm-server" and "vllm_version" in labels:
        return labels["vllm_version"]
    prefix = f"com.amazonaws.ml.engines.sagemaker.dlc.framework.{framework}."
    found = [k[len(prefix) :] for k in labels if k.startswith(prefix)]
    if len(found) != 1:
        raise SystemExit(f"expected one {prefix}* label, found {found}")
    return found[0].replace("-", ".")


def docker(*args: str, check: bool = True) -> str:
    exe = shutil.which("docker") or "docker"
    return subprocess.run([exe, *args], capture_output=True, text=True, check=check, timeout=3600).stdout


def copy_tree(image: str, inside: str, dest: Path, platform: str) -> None:
    """`docker create` + `docker cp`: no process of the image runs."""
    cid = docker("create", "--platform", platform, "--network", "none", image).strip()
    try:
        docker("cp", f"{cid}:{inside}", str(dest))
    finally:
        docker("rm", "-f", cid)


def vllm_package_dir(image: str, platform: str, foreign: bool) -> str:
    """Where the image's vllm package lives, found without importing vllm (no GPU, no network). A `foreign` image (one
    this host can't run) runs nothing: the first of SITE_PACKAGES that holds vllm/__init__.py, by docker cp."""
    if not foreign:
        code = 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])'
        out = docker(
            "run", "--rm", "--network", "none", "--platform", platform, "--entrypoint", "python3", image, "-c", code
        )
        return out.strip().splitlines()[-1]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        for site in SITE_PACKAGES:
            with contextlib.suppress(subprocess.CalledProcessError):
                copy_tree(image, f"{site}/vllm/__init__.py", Path(tmp) / "__init__.py", platform)
                return f"{site}/vllm"
    raise SystemExit(
        f"{image} has no vllm/ in {', '.join(SITE_PACKAGES)}: find its site-packages, add it to SITE_PACKAGES"
    )


def copy_image(image: str, t: Path, platform: str, foreign: bool) -> None:
    """The parts of the image the probe reads, into t: the vllm package, the hosting library beside it, and the start
    scripts (absent ones are recorded as absent)."""
    pkg = vllm_package_dir(image, platform, foreign)
    for f in START_SCRIPTS:
        with contextlib.suppress(subprocess.CalledProcessError):
            copy_tree(image, f"/usr/local/bin/{f}", t / f, platform)
    copy_tree(image, pkg, t / "vllm", platform)
    with contextlib.suppress(subprocess.CalledProcessError):
        copy_tree(image, str(Path(pkg).parent / STANDARDS), t / STANDARDS, platform)
    with contextlib.suppress(subprocess.CalledProcessError):  # the Ray LLM image's ingress (ray-llm)
        (t / RAY_INGRESS).parent.mkdir(parents=True, exist_ok=True)
        copy_tree(image, str(Path(pkg).parent / RAY_INGRESS), t / RAY_INGRESS, platform)


def _constants(node: ast.expr | None) -> tuple:
    return tuple(e.value for e in node.elts if isinstance(e, ast.Constant)) if isinstance(node, ast.Tuple) else ()


def _comprehension(comp: ast.DictComp, tables: dict[str, dict[str, tuple]]) -> dict[str, tuple]:
    """The entries `{k: v for k, (a, b) in TABLE.items() if b == "X"}` picks from a table read before it."""
    gen = comp.generators[0]
    it = gen.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and isinstance(it.func.value, ast.Name)):
        return {}
    target = gen.target
    names: list[str] = []
    if isinstance(target, ast.Tuple) and len(target.elts) == 2 and isinstance(target.elts[1], ast.Tuple):
        names = [getattr(e, "id", "") for e in target.elts[1].elts]

    def keep(value: tuple) -> bool:
        env = dict(zip(names, value, strict=False))  # a value may hold more than the target names
        return all(
            isinstance(c, ast.Compare)
            and isinstance(c.left, ast.Name)
            and len(c.ops) == 1
            and isinstance(c.ops[0], ast.Eq)
            and isinstance(c.comparators[0], ast.Constant)
            and env.get(c.left.id) == c.comparators[0].value
            for c in gen.ifs
        )

    return {k: v for k, v in tables.get(it.func.value.id, {}).items() if keep(v)}


def registry_tables(registry_py: str) -> dict[str, dict[str, tuple]]:
    """vLLM's model registry tables, read with ast (no import): `_TEXT_GENERATION_MODELS` and the rest, each
    architecture -> its (module, class), with `**TABLE` and `**{... for ... in TABLE.items() if ...}` merges followed."""
    out: dict[str, dict[str, tuple]] = {}
    for node in ast.parse(registry_py).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            name = getattr(target, "id", "")
            if not name.endswith("_MODELS"):
                continue
            table: dict[str, tuple] = {}
            for k, v in zip(node.value.keys, node.value.values, strict=True):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    table[k.value] = _constants(v)
                elif k is None and isinstance(v, ast.Name):
                    table.update(out.get(v.id, {}))
                elif k is None and isinstance(v, ast.DictComp):
                    table.update(_comprehension(v, out))
            out[name] = table
    return out


def architecture_suffixes(model_py: str) -> list[list[str]]:
    """vLLM's `_SUFFIX_TO_DEFAULTS` (vllm/config/model.py), read with ast: each architecture suffix with the runner
    and convert type it defaults to, in vLLM's priority order. registry._normalize_arch serves an architecture the
    registry doesn't list by swapping its suffix for each of these in turn, so a `*ForSequenceClassification` head is
    built from the registry's causal LM (preflight R56)."""
    for node in ast.parse(model_py).body:
        if isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        elif isinstance(node, ast.Assign):
            target, value = node.targets[0], node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id == "_SUFFIX_TO_DEFAULTS" and isinstance(value, ast.List):
            return [[suffix, runner, convert] for suffix, (runner, convert) in ast.literal_eval(value)]
    raise SystemExit("vLLM's _SUFFIX_TO_DEFAULTS wasn't found in vllm/config/model.py")


def max_len_rules(model_py: str) -> dict:
    """The data in vLLM's `_get_and_verify_max_len` (vllm/config/model.py), read with ast: `default_max_len`, the
    length it assumes when no config key names one; the rope types whose max_position_embeddings is already scaled
    (`rope_type not in (...)`, so the RoPE factor isn't applied again); and the model types it says the same of
    (`"<type>" not in hf_config.model_type`). Sizing derives a model's maximum length by them (preflight review I1)."""
    for node in ast.parse(model_py).body:
        if not (isinstance(node, ast.FunctionDef) and node.name == "_get_and_verify_max_len"):
            continue
        default, unscaled, prescaled = None, None, []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and getattr(sub.targets[0], "id", "") == "default_max_len":
                default = ast.literal_eval(sub.value)
            elif isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.NotIn):
                left, right = sub.left, sub.comparators[0]
                if isinstance(left, ast.Name) and left.id == "rope_type" and isinstance(right, ast.Tuple):
                    unscaled = [ast.literal_eval(e) for e in right.elts]
                elif isinstance(left, ast.Constant) and getattr(right, "attr", "") == "model_type":
                    prescaled.append(left.value)
        if isinstance(default, int) and unscaled:
            return {"default": default, "rope_prescaled_model_types": prescaled, "rope_unscaled_types": unscaled}
    raise SystemExit("vLLM's _get_and_verify_max_len rules weren't found in vllm/config/model.py")


def encoder_config_files(config_py: str) -> list[str]:
    """The sentence-encoder config names vLLM tries, in its order (vllm/transformers_utils/config.py
    get_sentence_transformer_tokenizer_config's `sentence_transformer_config_files`), read with ast. Their
    max_seq_length replaces the derived max length (preflight re-review N4)."""
    for node in ast.walk(ast.parse(config_py)):
        if isinstance(node, ast.FunctionDef) and node.name == "get_sentence_transformer_tokenizer_config":
            for sub in ast.walk(node):
                target = getattr(sub.targets[0], "id", "") if isinstance(sub, ast.Assign) else ""
                if isinstance(sub, ast.Assign) and target == "sentence_transformer_config_files":
                    return list(ast.literal_eval(sub.value))
    raise SystemExit("vLLM's sentence_transformer_config_files wasn't found in vllm/transformers_utils/config.py")


def _rope_type_of(node: ast.expr) -> bool:
    """`<x>["rope_type"]`."""
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "rope_type"


def rope_type_renames(config_py: str) -> dict[str, str]:
    """The legacy rope types vLLM renames before it reads the RoPE factor (vllm/transformers_utils/config.py
    patch_legacy_rope_type: `if rp["rope_type"] == "<old>": ... rp["rope_type"] = "<new>"`), read with ast."""
    for node in ast.walk(ast.parse(config_py)):
        if not (isinstance(node, ast.FunctionDef) and node.name == "patch_legacy_rope_type"):
            continue
        renames = {}
        for sub in ast.walk(node):
            test = sub.test if isinstance(sub, ast.If) else None
            if not (isinstance(test, ast.Compare) and _rope_type_of(test.left) and isinstance(test.ops[0], ast.Eq)):
                continue
            old = test.comparators[0]
            new = next((s.value for s in sub.body if isinstance(s, ast.Assign) and _rope_type_of(s.targets[0])), None)
            if isinstance(old, ast.Constant) and isinstance(new, ast.Constant):
                renames[old.value] = new.value
        return renames
    raise SystemExit("vLLM's patch_legacy_rope_type wasn't found in vllm/transformers_utils/config.py")


def length_subconfigs(convertor_py: str) -> dict[str, list[str]]:
    """The model types whose arch-config convertor reads the length from a sub-config of the config
    (vllm/transformers_utils/model_arch_config_convertor.py: a `derive_max_model_len_and_key` calling a helper that
    returns `self.hf_config.<sub>`, then `getattr(<it>, "<key>", None)`), through MODEL_ARCH_CONFIG_CONVERTORS:
    model type -> [sub-config, key]. Read with ast; a class inherits its module bases' methods."""
    tree = ast.parse(convertor_py)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

    def method(cls: ast.ClassDef | None, name: str) -> ast.FunctionDef | None:
        while cls is not None:
            found = next((f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == name), None)
            if found is not None:
                return found
            cls = next((classes[b.id] for b in cls.bases if isinstance(b, ast.Name) and b.id in classes), None)
        return None

    def sub_config(cls: ast.ClassDef) -> list[str] | None:
        derive = method(cls, "derive_max_model_len_and_key")
        calls = [c for c in ast.walk(derive) if isinstance(c, ast.Call)] if derive else []
        keys = [
            c.args[1].value
            for c in calls
            if getattr(c.func, "id", "") == "getattr" and len(c.args) > 1 and isinstance(c.args[1], ast.Constant)
        ]
        for call in calls:
            f = call.func
            on_self = isinstance(f, ast.Attribute) and getattr(f.value, "id", "") == "self"
            helper = method(cls, f.attr) if isinstance(f, ast.Attribute) and on_self else None
            ret = next((r.value for r in ast.walk(helper) if isinstance(r, ast.Return)), None) if helper else None
            if isinstance(ret, ast.Attribute) and getattr(ret.value, "attr", "") == "hf_config" and keys:
                return [ret.attr, keys[0]]
        return None

    table = next(
        (
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign | ast.AnnAssign)
            and getattr(n.targets[0] if isinstance(n, ast.Assign) else n.target, "id", "")
            == "MODEL_ARCH_CONFIG_CONVERTORS"
        ),
        None,
    )
    if not isinstance(table, ast.Dict):
        raise SystemExit("vLLM's MODEL_ARCH_CONFIG_CONVERTORS wasn't found in model_arch_config_convertor.py")
    out = {}
    for key, value in zip(table.keys, table.values, strict=True):
        cls = classes.get(getattr(value, "id", ""))
        sub = sub_config(cls) if cls is not None else None
        if isinstance(key, ast.Constant) and sub:
            out[key.value] = sub
    return out


def parser_names(source: str) -> set[str]:
    """Parser names a module registers: the keys of a top-level `*PARSERS*` dict the package registers lazily
    (`{"hermes": ("module", "Class"), ...}`) and `@Manager.register_module("name")` decorators (a list registers each
    name). Read with ast, so the examples in docstrings don't count."""
    names: set[str] = set()
    tree = ast.parse(source)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Dict)
            and "PARSER" in getattr(node.targets[0], "id", "").upper()
        ):
            names.update(k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "register_module" and d.args:
                    first = d.args[0]
                    items = first.elts if isinstance(first, (ast.List, ast.Tuple)) else [first]
                    names.update(e.value for e in items if isinstance(e, ast.Constant) and isinstance(e.value, str))
    return names


def dataclass_fields(source: str | ast.Module, cls: str) -> list[str]:
    """Public field names of a dataclass in source, or its tree (EngineArgs, FrontendArgs; SGLang's ServerArgs): vLLM
    0.31.1 generates its CLI flags from them. A `_private` field (EngineArgs._api_process_count) is internal, not a
    flag."""
    tree = source if isinstance(source, ast.Module) else ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return [
                s.target.id
                for s in node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and not s.target.id.startswith("_")
            ]
    return []


# The calls that add a route, with the methods each takes when none are given: FastAPI's GET, and every method for
# Starlette's add_route, whose ASGI endpoint answers any. A decorator's method name is its own method.
ADDERS = {"add_api_route": ("GET",), "add_route": tuple(m.upper() for m in ROUTE_METHODS)}
DECORATORS = {m: (m.upper(),) for m in ROUTE_METHODS} | {"api_route": ("GET",)}


def _route_call(c: ast.AST, kinds: dict[str, tuple[str, ...]]) -> list[tuple[str, str, str]]:
    """(router, METHOD, path) for `<router>.<kind>(path, ..., methods=[...])`, a kind in `kinds`. The router is its
    source text (`app.router` is `app`); a path that isn't a literal (or path=) is its source text, and methods that
    can't be read are every one of ROUTE_METHODS, so the route is still listed and reviewed, never dropped."""
    if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in kinds):
        return []
    path = c.args[0] if c.args else next((k.value for k in c.keywords if k.arg == "path"), c)
    given = next((k.value for k in c.keywords if k.arg == "methods"), None)
    methods = list(kinds[c.func.attr]) if given is None else [m.upper() for m in ROUTE_METHODS]
    if isinstance(given, (ast.List, ast.Tuple, ast.Set)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in given.elts
    ):
        methods = [e.value.upper() for e in given.elts]
    router = ast.unparse(c.func.value)
    text = path.value if isinstance(path, ast.Constant) and isinstance(path.value, str) else ast.unparse(path)
    return [("app" if router == "app.router" else router, m, text) for m in methods]


def _decorated_routes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[str, str, str]]:
    """(router, METHOD, path) for each `@<router>.<method>("<path>", ...)` or `@<router>.api_route(...)` on a
    function."""
    return [r for d in fn.decorator_list for r in _route_call(d, DECORATORS)]


def _added_routes(node: ast.AST) -> list[tuple[str, str, str]]:
    """(router, METHOD, path) for `<router>.add_api_route(...)` or `<router>.add_route(...)`."""
    return _route_call(node, ADDERS)


def _negate(test: ast.expr) -> ast.expr:
    return (
        test.operand if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) else ast.UnaryOp(ast.Not(), test)
    )


class _Inline(ast.NodeTransformer):
    """Puts back a local the test reads (`enabled = envs.X` ... `if not enabled: return`), so the condition names the
    flag. Only boolean expressions, names and attributes are put back; a call result keeps its local's name."""

    def __init__(self, local: dict[str, ast.expr]):
        self.local = local

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return copy.deepcopy(self.local[node.id]) if node.id in self.local else node


INLINED = (ast.BoolOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Attribute, ast.Constant)


def _merge(local: dict, *branches: dict) -> None:
    """After an `if` or a loop, forget each local a branch set differently: its value then depends on the branch."""
    for name in set(local).union(*branches):
        if any(b.get(name) is not local.get(name) for b in branches):
            local.pop(name, None)


class Registrations:
    """Which routes (decorated, or added with `add_api_route`) vLLM's register_api_routers includes in the app, and
    under which `if` tests: read from the source of routers.py and every function it calls, through
    `app.include_router(...)` (ast, no import).

    A nested test joins with " and " (an `or` keeps its parentheses); an `else` takes the test's negation; a test whose
    body returns guards the rest of its function with its negation; a route with no test is "always". A local a test
    reads is put back when it holds a flag (`enabled = envs.X`), unless a branch reassigns it. Calls are followed by
    name, `await` included; a router included twice is registered under each condition. A decorator scan alone can't
    tell a dev-mode route from an always-on one, and spike V's 4xx can't either (a live route rejects an empty body).

    Known gaps failing toward "reachable" (an unregistered route, or a weaker condition), so a route test asks for
    review rather than hiding a route: a call through a loop variable, an attribute (`module.attach(app)`) or a
    lambda isn't followed, so its routes stay "unregistered"; an early return inside a `with`, `try` or loop body
    guards only that body; a router other than a name or `app.router` (`self.router`) is never included, so its
    routes stay "unregistered". Gaps that hide a route: routes added other than by a route decorator, `add_api_route`
    or `add_route` (`mount`, `routes.append`, an Instrumentator's `expose`, a websocket) aren't listed, nor are
    routes outside vllm/entrypoints (the hosting library's own router)."""

    def __init__(self, site: Path):
        self.site = site  # the directory that holds the vllm package
        self.trees: dict[Path, ast.Module] = {}
        self.found: list[dict] = []
        self.seen: set = set()

    def module_file(self, mod: str) -> Path:
        base = self.site / Path(*mod.split("."))
        return base.with_suffix(".py") if base.with_suffix(".py").exists() else base / "__init__.py"

    def module_name(self, path: Path) -> str:
        return ".".join(path.relative_to(self.site).with_suffix("").parts).removesuffix(".__init__")

    def tree(self, path: Path) -> ast.Module:
        if path not in self.trees:
            self.trees[path] = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        return self.trees[path]

    def imported(self, node: ast.ImportFrom, path: Path) -> dict[str, tuple[str, str]]:
        if node.level:
            parts = path.relative_to(self.site).with_suffix("").parts[: -node.level]
            mod = ".".join([*parts, node.module] if node.module else parts)
        else:
            mod = node.module or ""
        return {a.asname or a.name: (mod, a.name) for a in node.names}

    def module_routes(self, path: Path) -> list[tuple[str, str, str, list[str]]]:
        """(router variable, METHOD, path, tests) of the routes decorated or added at a module's top level (or in
        its top-level `if` blocks)."""
        out: list[tuple[str, str, str, list[str]]] = []

        def scan(stmts: list[ast.stmt], here: list[str]) -> None:
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.extend((var, method, route, here) for var, method, route in _decorated_routes(s))
                elif isinstance(s, ast.Expr):
                    out.extend((var, method, route, here) for var, method, route in _added_routes(s.value))
                elif isinstance(s, ast.If):
                    scan(s.body, [*here, ast.unparse(s.test)])
                    scan(s.orelse, [*here, ast.unparse(_negate(s.test))])
                elif isinstance(s, ast.Try):
                    scan(s.body + s.orelse + s.finalbody, here)

        if path.exists():
            scan(self.tree(path).body, [])
        return out

    def emit(self, path: Path, method: str, route: str, conds: list[str]) -> None:
        tests = [ast.parse(c, mode="eval").body for c in dict.fromkeys(conds)]
        joined = tests[0] if len(tests) == 1 else ast.BoolOp(ast.And(), tests)  # parenthesizes an `or` among them
        self.found.append(
            {
                "method": method,
                "path": route,
                "file": path.relative_to(self.site).as_posix(),
                "condition": ast.unparse(joined) if tests else "always",
            }
        )

    def include(self, owner: str, var: str, here: list[str], pending: dict) -> None:
        path = self.module_file(owner)
        for v, method, route, conds in self.module_routes(path):
            if v == var:
                self.emit(path, method, route, here + conds)
        for method, route, conds in pending.get((owner, var), []):  # decorated earlier in this function's body
            self.emit(path, method, route, conds + here)

    def walk(self, path: Path, func: str, conds: list[str]) -> None:
        key = (path, func, tuple(conds))
        if key in self.seen or not path.exists():
            return
        self.seen.add(key)
        tree = self.tree(path)
        fn = next(
            (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func), None
        )
        if fn is None:
            return
        aliases: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                aliases.update(self.imported(node, path))
        self.block(fn.body, list(conds), path, aliases, {}, {})

    def block(
        self, stmts: list[ast.stmt], here: list[str], path: Path, aliases: dict, local: dict, pending: dict
    ) -> None:
        here = list(here)
        mod = self.module_name(path)
        for s in stmts:
            if isinstance(s, ast.If):
                test = _Inline(local).visit(copy.deepcopy(s.test))
                body, other = dict(local), dict(local)
                self.block(s.body, [*here, ast.unparse(test)], path, aliases, body, pending)
                self.block(s.orelse, [*here, ast.unparse(_negate(test))], path, aliases, other, pending)
                _merge(local, body, other)
                if s.body and isinstance(s.body[-1], (ast.Return, ast.Raise)) and not s.orelse:
                    here.append(ast.unparse(_negate(test)))
            elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
                inner = dict(local)
                self.block(s.body + s.orelse, here, path, aliases, inner, pending)  # may run, and may not
                _merge(local, inner)
            elif isinstance(s, ast.Try):
                self.block(s.body + s.orelse + s.finalbody, here, path, aliases, local, pending)  # handlers: on error
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                self.block(s.body, here, path, aliases, local, pending)
            elif isinstance(s, ast.ImportFrom):
                aliases.update(self.imported(s, path))
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for var, method, route in _decorated_routes(s):
                    if var == "app":  # straight onto the app: registered as the function runs
                        self.emit(path, method, route, here)
                    else:
                        pending.setdefault((mod, var), []).append((method, route, here))
            else:
                if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                    if isinstance(s.value, INLINED):
                        local[s.targets[0].id] = _Inline(local).visit(copy.deepcopy(s.value))
                    else:
                        local.pop(s.targets[0].id, None)
                value = s.value if isinstance(s, (ast.Expr, ast.Assign)) else None
                if isinstance(value, ast.Await):
                    value = value.value
                if isinstance(value, ast.Call):
                    self.call(value, here, path, mod, aliases, pending)
                    for var, method, route in _added_routes(value):
                        if var == "app":
                            self.emit(path, method, route, here)
                        else:
                            pending.setdefault((mod, var), []).append((method, route, here))

    def call(self, c: ast.Call, here: list[str], path: Path, mod: str, aliases: dict, pending: dict) -> None:
        f = c.func
        if isinstance(f, ast.Attribute) and f.attr == "include_router" and c.args and isinstance(c.args[0], ast.Name):
            owner, var = aliases.get(c.args[0].id, (mod, c.args[0].id))
            self.include(owner, var, here, pending)
        elif isinstance(f, ast.Name):
            owner, func = aliases.get(f.id, (mod, f.id))
            self.walk(self.module_file(owner), func, here)

    def routes(self, entrypoints: Path) -> list[dict]:
        """Every decorated or added route under vllm/entrypoints, with the condition that registers it, or
        "unregistered" when register_api_routers never includes it."""
        self.walk(self.site / ROUTERS, "register_api_routers", [])
        registered = {(r["file"], r["method"], r["path"]) for r in self.found}
        out = list(self.found)
        for py in sorted(entrypoints.rglob("*.py")):
            for node in ast.walk(self.tree(py)):
                fn = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                for _var, method, route in _decorated_routes(node) if fn else _added_routes(node):
                    where = py.relative_to(self.site).as_posix()
                    if (where, method, route) not in registered:
                        out.append({"method": method, "path": route, "file": where, "condition": "unregistered"})
        unique = {json.dumps(r, sort_keys=True): r for r in out}
        return sorted(unique.values(), key=lambda r: (r["path"], r["method"], r["file"], r["condition"]))


def transcription_archs(pkg: Path, tables: dict[str, dict[str, tuple]]) -> list[str]:
    """Architectures whose model class subclasses SupportsTranscription (ast, no import): the registry maps each
    architecture to a (module, class) under vllm/model_executor/models."""
    classes: set[tuple[str, str]] = set()
    for py in (pkg / "model_executor/models").glob("*.py"):
        for node in ast.parse(py.read_text(encoding="utf-8", errors="replace")).body:
            if isinstance(node, ast.ClassDef) and any(
                ast.unparse(b).endswith("SupportsTranscription") for b in node.bases
            ):
                classes.add((py.stem, node.name))
    return sorted({arch for table in tables.values() for arch, where in table.items() if tuple(where[:2]) in classes})


ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*_[A-Z0-9_]+")
ENV_PREFIX = re.compile(r"\^([A-Z][A-Z0-9]*_(?:[A-Z0-9]+_)*)")


def _string_constants(trees: dict[str, ast.Module]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """A library's string constants (`NAME` and `Class.NAME` -> value) and the env names it declares as constants
    (`NAME = "NAME"`, or any attribute of a class named *EnvVars) -> the files declaring them."""
    consts: dict[str, str] = {}
    declared: dict[str, set[str]] = {}
    for where, tree in trees.items():
        for node in tree.body:
            body = node.body if isinstance(node, ast.ClassDef) else [node]
            owner = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
            for s in body:
                if not (isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant)):
                    continue
                if not isinstance(s.value.value, str):
                    continue
                for t in s.targets:
                    if isinstance(t, ast.Name):
                        consts[owner + t.id] = s.value.value
                        env_class = owner.endswith("EnvVars.")
                        if ENV_NAME.fullmatch(s.value.value) and (env_class or (not owner and t.id == s.value.value)):
                            declared.setdefault(s.value.value, set()).add(where)
    return consts, declared


def _resolve(node: ast.expr | None, consts: dict[str, str]) -> str | None:
    """A string an expression holds when it's a literal, a constant, `Class.CONSTANT`, an f-string or a `+` of those."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (str, int, float))
        and not isinstance(node.value, bool)
    ):
        return str(node.value)
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return consts.get(f"{node.value.id}.{node.attr}")
    if isinstance(node, ast.JoinedStr):
        parts = [_resolve(v.value if isinstance(v, ast.FormattedValue) else v, consts) for v in node.values]
        return None if None in parts else "".join(p or "" for p in parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _resolve(node.left, consts), _resolve(node.right, consts)
        return None if left is None or right is None else left + right
    return None


def _functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _own_nodes(scope: ast.AST) -> list[ast.AST]:
    """A scope's nodes without those of the functions defined in it (each function is its own scope)."""
    out, todo = [], list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        out.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(ast.iter_child_nodes(node))
    return out


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [a.arg for a in fn.args.args if a.arg not in {"self", "cls"}]


def _is_environ(node: ast.AST, aliases: set[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    ) or (isinstance(node, ast.Name) and node.id in aliases)


def _read(node: ast.AST, aliases: set[str]) -> tuple[ast.expr, ast.expr | None, bool] | None:
    """(key, default, has a default) when a node reads the env: os.getenv, environ.get, environ[...] or `in environ`."""
    if isinstance(node, ast.Call) and node.args:
        f = node.func
        getenv = isinstance(f, ast.Attribute) and f.attr == "getenv" and getattr(f.value, "id", "") == "os"
        get = isinstance(f, ast.Attribute) and f.attr == "get" and _is_environ(f.value, aliases)
        if getenv or get:
            return node.args[0], (node.args[1] if len(node.args) > 1 else None), len(node.args) > 1
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and _is_environ(node.value, aliases):
        return node.slice, None, False
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.In, ast.NotIn))
        and _is_environ(node.comparators[0], aliases)
    ):
        return node.left, None, False
    return None


def _scan_keys(fn: ast.AST, aliases: set[str]) -> set[str] | None:
    """The loop variables that hold env names when a function iterates the env (`for k in os.environ`, `.items()`,
    `.keys()`, `sorted(env)`), or None when it doesn't: a read keyed by one is covered by the scan's prefix."""
    keys: set[str] | None = None
    for node in ast.walk(fn):
        it = node.iter if isinstance(node, (ast.For, ast.comprehension)) else None
        if it is None:
            continue
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in {"items", "keys"}:
            it = it.func.value
        elif isinstance(it, ast.Call) and getattr(it.func, "id", "") == "sorted" and it.args:
            it = it.args[0]
        if _is_environ(it, aliases):
            target = node.target
            first = target.elts[0] if isinstance(target, ast.Tuple) and target.elts else target
            keys = (keys or set()) | ({first.id} if isinstance(first, ast.Name) else set())
    return keys


def env_reads(sources: dict[str, str]) -> dict:
    """Every env name and env prefix one library's Python source reads, by ast (no import): os.getenv,
    os.environ.get/[...]/`in`, the same on a parameter the library passes os.environ to, and calls to its own wrappers
    (a function that reads the env name it's given: `_get_env_int(NAME, 3)`). A name resolves from a literal, a
    constant, `Class.CONSTANT` or an f-string; a default is the read's second argument, or the constant after it in an
    `or`. Prefixes come from `.startswith(...)` and `^PREFIX_` patterns in a function that iterates the env. Names the
    library declares as constants are kept even when their read can't be resolved, and each unresolved read is listed.
    -> {"names": {name: {"defaults", "read_in"}}, "prefixes": {prefix: [files]}, "unresolved": ["file:function"]}."""
    trees = {where: ast.parse(text) for where, text in sources.items()}
    consts, declared = _string_constants(trees)
    names: dict[str, dict[str, set]] = {}
    prefixes: dict[str, set[str]] = {}
    unresolved: set[str] = set()

    def record(name: str, where: str, default: str | None, has_default: bool) -> None:
        entry = names.setdefault(name, {"defaults": set(), "read_in": set()})
        entry["read_in"].add(where)
        if default is not None or not has_default:
            entry["defaults"].add(default)

    # env parameters: a function's parameter that receives os.environ (or another such parameter), to a fixed point
    funcs = {fn.name: fn for tree in trees.values() for fn in _functions(tree)}
    env_params: dict[str, set[str]] = {name: set() for name in funcs}
    changed = True
    while changed:
        changed = False
        callers = [(fn.name, fn) for fn in funcs.values()] + [("", t) for t in trees.values()]
        for caller, scope in callers:
            for node in ast.walk(scope):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") in funcs:
                    callee = funcs[node.func.id]  # type: ignore[union-attr]
                    params = _params(callee)
                    for i, arg in enumerate(node.args[: len(params)]):
                        if _is_environ(arg, env_params.get(caller, set())) and params[i] not in env_params[callee.name]:
                            env_params[callee.name].add(params[i])
                            changed = True
    # wrappers: functions that read the env name one of their parameters holds -> (its index, the default's index)
    wrappers: dict[str, tuple[int, int | None]] = {}
    for fn in funcs.values():
        params = _params(fn)
        for node in ast.walk(fn):
            read = _read(node, env_params[fn.name])
            if read and isinstance(read[0], ast.Name) and read[0].id in params:
                default = read[1].id if isinstance(read[1], ast.Name) and read[1].id in params else None
                if default is None and "default" in params:
                    default = "default"
                wrappers[fn.name] = (params.index(read[0].id), params.index(default) if default else None)
    for where, tree in trees.items():
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for fn in [*_functions(tree), tree]:
            fname = getattr(fn, "name", "<module>")
            aliases = env_params.get(fname, set())
            params = _params(fn) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
            scan_keys = _scan_keys(fn, aliases) if not isinstance(fn, ast.Module) else None
            for node in _own_nodes(fn):
                read = _read(node, aliases)
                if read:
                    key, default, has_default = read
                    if isinstance(key, ast.Name) and key.id in params and fname in wrappers:
                        continue  # a wrapper's own read: its callers name the variable
                    if isinstance(key, ast.Name) and key.id in (scan_keys or set()):
                        continue  # a scanned name: the scan's prefix covers it
                    name = _resolve(key, consts)
                    if name is None:
                        unresolved.add(f"{where}:{fname}")
                        continue
                    if default is None:
                        parent = parents.get(node)
                        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or):
                            rest = parent.values[parent.values.index(node) + 1 :] if node in parent.values else []
                            default, has_default = (rest[0], True) if rest else (None, False)
                    record(name, where, _resolve(default, consts), has_default)
                elif isinstance(node, ast.Call):
                    target = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
                    if target in wrappers and node.args:
                        key_index, default_index = wrappers[target]
                        if key_index < len(node.args):
                            name = _resolve(node.args[key_index], consts)
                            if name is None:
                                unresolved.add(f"{where}:{fname}")
                                continue
                            has = default_index is not None and default_index < len(node.args)
                            default = _resolve(node.args[default_index], consts) if has else None  # type: ignore[index]
                            record(name, where, default, has)
            if scan_keys is not None:
                found = set()
                for node in ast.walk(fn):
                    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "startswith" and node.args:
                        value = _resolve(node.args[0], consts)
                        if value and ENV_NAME.fullmatch(value + "X"):
                            found.add(value)
                    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                        m = ENV_PREFIX.match(node.value)
                        if m:
                            found.add(m.group(1))
                for p in found:
                    prefixes.setdefault(p, set()).add(where)
                if not found:
                    unresolved.add(f"{where}:{fname}")
    for name, files in declared.items():
        names.setdefault(name, {"defaults": set(), "read_in": set()})["read_in"].update(files)

    def ordered(values: set) -> list:
        return sorted(values, key=lambda v: (v is not None, v or ""))

    return {
        "names": {
            n: {"defaults": ordered(v["defaults"]), "read_in": sorted(v["read_in"])} for n, v in sorted(names.items())
        },
        "prefixes": {p: sorted(files) for p, files in sorted(prefixes.items())},
        "unresolved": sorted(unresolved),
    }


def shell_env_reads(script: str) -> dict[str, list]:
    """The env a shell script reads (`$X`, `${X}`, `${X:-default}`) -> its defaults; the script's own variables (assigned
    in it) and lower-case names aren't the env."""
    own = set(re.findall(r"(?m)^\s*(?:export\s+|local\s+|readonly\s+)?([A-Z_][A-Z0-9_]*)\+?=", script))
    out: dict[str, set] = {}
    for m in re.finditer(r"\$\{?([A-Z_][A-Z0-9_]*)(?::?-([^}]*))?", script):
        if m.group(1) not in own:
            out.setdefault(m.group(1), set()).add(m.group(2))
    return {n: sorted(v, key=lambda d: (d is not None, d or "")) for n, v in out.items()}


def _summary(defaults: list) -> str | list | None:
    known = [d for d in defaults if d is not None]
    if not known:
        return None
    return defaults[0] if len(defaults) == 1 else defaults


def read_names(found: dict) -> set[str]:
    """The env names and PREFIX* one image's start path reads (pure), as STARTUP_ENV keys them."""
    return set(found["names"]) | {p + "*" for p in found["prefixes"]}


def unread(seen: set[str], table: dict[str, tuple[str, bool, str]]) -> list[str]:
    """The reviewed names no pinned image reads any more (pure), for `write` to refuse once it has read them all.

    It cannot be asked of one image. VLLM_KEYS pins three images of different vLLM versions, and the table is the
    union of what they read, so an entry only one of them reads is normal: v2.8 added SM_VLLM_API_KEY and
    SM_VLLM_HF_TOKEN, which the arm64 vllm-cpu image (vLLM 0.30.0) does not read. The unreviewed check stays per
    image, because that one is the gate: a name read by any image must have been reviewed before the pin lands."""
    return sorted(set(table) - seen)


def classify(found: dict, table: dict[str, tuple[str, bool, str]]) -> dict:
    """Every found env name and PREFIX* against the reviewed table: refuses one that isn't reviewed (`unread` covers
    the other direction). -> env and env_prefixes with their review, and changes_what_runs: family -> {name or
    PREFIX*: its default (None when none, a list when the source gives several)}."""
    keys = read_names(found)
    if unreviewed := sorted(keys - set(table)):
        raise SystemExit(
            f"unreviewed env reads on the vLLM start path: {unreviewed}: review each, add it to STARTUP_ENV"
        )

    def review(key: str) -> dict:
        family, runs, what = table[key]
        return {"family": family, "changes_what_runs": runs, "what": what}

    summary: dict[str, dict] = {}
    for key in sorted(keys):
        family, runs, _what = table[key]
        if runs:
            defaults = found["names"][key]["defaults"] if key in found["names"] else [None]
            summary.setdefault(family, {})[key] = _summary(defaults)
    return {
        "env": {n: {**v, **review(n)} for n, v in found["names"].items()},
        "env_prefixes": {p: {"read_in": files, **review(p + "*")} for p, files in found["prefixes"].items()},
        "changes_what_runs": dict(sorted(summary.items())),
    }


def sagemaker_standards(site: Path) -> dict:
    """The vLLM image's start path, from its source: sagemaker_entrypoint.sh runs bash_telemetry.sh, turns SM_VLLM_*
    into flags (sagemaker_args.py), then execs `standard-supervisor python3 -m vllm.entrypoints.openai.api_server`.
    standard-supervisor (AWS's hosting library) installs the model dir's requirements.txt and builds supervisord's
    config from the env before vLLM starts; at app start the library's bootstrap imports the model dir's model.py, loads
    the handlers and middleware its CUSTOM_* variables name, and mounts its LoRA routes once vLLM registers a handler
    (only with VLLM_ALLOW_RUNTIME_LORA_UPDATING). Records every env read on that path, reviewed (STARTUP_ENV), and the
    model-dir files run as code."""
    lib = site / STANDARDS
    if not lib.exists():
        return {"present": False}

    def text(rel: str) -> str:
        path = site / rel
        return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    library = {p.relative_to(site).as_posix(): text(p.relative_to(site).as_posix()) for p in sorted(lib.rglob("*.py"))}
    found = env_reads(library)
    for script in START_SCRIPTS:
        if script.endswith(".py") and (site / script).exists():
            more = env_reads({f"usr/local/bin/{script}": text(script)})
        elif (site / script).exists():
            reads = shell_env_reads(text(script))
            more = {
                "names": {n: {"defaults": d, "read_in": [f"usr/local/bin/{script}"]} for n, d in reads.items()},
                "prefixes": {},
                "unresolved": [],
            }
        else:
            continue
        for n, v in more["names"].items():
            entry = found["names"].setdefault(n, {"defaults": [], "read_in": []})
            entry["defaults"] = sorted(
                set(entry["defaults"]) | set(v["defaults"]), key=lambda d: (d is not None, d or "")
            )
            entry["read_in"] = sorted(set(entry["read_in"]) | set(v["read_in"]))
        for p, files in more["prefixes"].items():
            found["prefixes"][p] = sorted(set(found["prefixes"].get(p, [])) | set(files))
        found["unresolved"] = sorted(set(found["unresolved"]) | set(more["unresolved"]))
    reviewed = classify(found, STARTUP_ENV)

    config = text(f"{STANDARDS}/sagemaker/config.py")
    script_defaults = dict(re.findall(r'\b(SCRIPT_PATH|SCRIPT_FILENAME) = "([^"]*)"', config))
    loader = text(f"{STANDARDS}/sagemaker/sagemaker_loader.py")
    deps = text(f"{STANDARDS}/common/dependency_manager.py")
    supervisor = text(f"{STANDARDS}/supervisor/scripts/standard_supervisor.py")
    install_on = (_summary(found["names"].get("STANDARD_AUTO_INSTALL_REQ", {}).get("defaults", [])) or "") in {
        "true",
        "1",
        "yes",
        "on",
    }
    installs = "install_requirements(" in supervisor and '["-r", str(req_file)]' in deps
    requirements = next(iter(re.findall(r'REQUIREMENTS_FILENAME = "([^"]+)"', deps)), "")
    model_dir_code = [
        {
            "path": script_defaults.get("SCRIPT_FILENAME", ""),
            "default_on": "load_module_from_file(model_file_path)" in loader,
            "how": "imported at app start by the hosting library's bootstrap (sagemaker/sagemaker_loader.py), "
            "whatever --trust-remote-code says",
            "set_by": "CUSTOM_SCRIPT_FILENAME, in SAGEMAKER_MODEL_PATH",
        },
        {
            "path": requirements,
            "default_on": installs and install_on,
            "how": "installed with `uv pip install -r` (or pip) by standard-supervisor before vLLM starts: a package's "
            "build code or a wheel's .pth runs; a failed install stops the container",
            "set_by": "STANDARD_AUTO_INSTALL_REQ (default true), STANDARD_PIP_ARGS, SAGEMAKER_MODEL_PATH",
        },
        {
            "path": "requirements/",
            "default_on": installs and install_on and '"requirements"' in deps and "--find-links" in deps,
            "how": "that install's --find-links: local wheels and sdists, no network needed",
            "set_by": "the same",
        },
    ]
    entry = text("sagemaker_entrypoint.sh")
    lora = text(f"{STANDARDS}/sagemaker/lora/routes.py")
    return {
        "present": True,
        "start": [ln.strip() for ln in entry.splitlines() if re.match(r"\s*(?:exec |bash |if ! python3 )", ln)],
        "model_dir": _summary(found["names"].get("SAGEMAKER_MODEL_PATH", {}).get("defaults", [])),
        "model_dir_code": model_dir_code,
        "preloads": script_defaults.get("SCRIPT_PATH", "") + script_defaults.get("SCRIPT_FILENAME", ""),
        "preloaded_at_bootstrap": "load_module_from_file(model_file_path)" in loader,
        **reviewed,
        "unresolved_reads": found["unresolved"],
        "lora_routes": [{"method": m, "path": p} for p, m in re.findall(r'path="([^"]+)",\s*method="([A-Z]+)"', lora)],
    }


def ray_routes(ingress_py: str) -> list[dict]:
    """Ray Serve LLM's OpenAI ingress routes (pure): each `app.get` or `app.post` of its DEFAULT_ENDPOINTS, which
    build_openai_app registers unconditionally."""
    table = (
        ingress_py.split("DEFAULT_ENDPOINTS = {", 1)[1].split("\n}", 1)[0]
        if "DEFAULT_ENDPOINTS = {" in ingress_py
        else ""
    )
    return sorted(
        (
            {"condition": "always", "file": RAY_INGRESS, "method": m.upper(), "path": path}
            for m, path in RAY_ROUTE.findall(table)
        ),
        key=lambda r: (r["path"], r["method"]),
    )


def read_image(t: Path, cfg: dict, entry: dict, image: str) -> tuple[dict, dict]:
    """A vLLM contract file (vllm.json's shape) and its r0.json evidence from an image copy in t (copy_image's
    layout). A ray-llm entry's routes are Ray Serve LLM's ingress's (ray_routes)."""

    def text(rel: str) -> str:
        return (t / rel).read_text(encoding="utf-8", errors="replace") if (t / rel).exists() else ""

    tables = registry_tables(text("vllm/model_executor/models/registry.py"))
    archs = {name: sorted(table) for name, table in tables.items()}
    tool, reasoning = set(), set()
    for sub, names in (("tool_parsers", tool), ("reasoning", reasoning)):
        for py in (t / "vllm" / sub).rglob("*.py"):
            names.update(parser_names(py.read_text(encoding="utf-8", errors="replace")))
    fields, explicit = [], set()
    for paths, classes in ARG_CLASSES:
        source = next((s for s in (text(p) for p in paths) if s), "")
        if not source:
            raise SystemExit(f"{classes[-1]} is at none of {list(paths)} in this image: find where vLLM moved it")
        fields += [f for cls in classes for f in dataclass_fields(source, cls)]
        explicit |= set(ADD_ARGUMENT.findall(source))
    serve, entry_sh, telemetry = text("sagemaker_serve.py"), text("sagemaker_entrypoint.sh"), text("bash_telemetry.sh")
    opt_out = next(iter(re.findall(r"\b(OPT_OUT_TRACKING)\b", telemetry)), "")
    caps = seal(
        {
            "v": 1,
            "version": label_version(cfg["labels"], "vllm-server"),
            "image": entry["uri"],
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",  # ast.unparse wrote the conditions
            "source": (
                f"{image}: vllm/model_executor/models/registry.py, vllm/config/model.py, vllm/entrypoints/** (from {ROUTERS}), "
                "vllm/transformers_utils/config.py, vllm/transformers_utils/model_arch_config_convertor.py, "
                "vllm/engine/arg_utils.py, vllm/entrypoints/launchers/cli_args.py, vllm/tool_parsers, vllm/reasoning, "
                "/usr/local/bin/sagemaker_serve.py and sagemaker_entrypoint.sh"
                + (f"; routes from {RAY_INGRESS}" if entry.get("family") == "ray-llm" else "")
            ),
            "architecture_suffixes": architecture_suffixes(text("vllm/config/model.py")),
            "max_len": {
                **max_len_rules(text("vllm/config/model.py")),
                "encoder_config_files": encoder_config_files(text("vllm/transformers_utils/config.py")),
                "rope_type_renames": rope_type_renames(text("vllm/transformers_utils/config.py")),
                "length_subconfigs": length_subconfigs(text("vllm/transformers_utils/model_arch_config_convertor.py")),
            },
            "architecture_tables": {k: list(v) for k, v in TABLES.items()},
            "architectures": {
                **{k: sorted({a for name in v for a in archs.get(name, [])}) for k, v in TABLES.items()},
                "transcription": transcription_archs(t / "vllm", tables),
            },
            "tool_parsers": sorted(tool),
            "reasoning_parsers": sorted(reasoning),
            "flags": sorted({f.replace("_", "-") for f in fields} | explicit),
            "routes": ray_routes(text(RAY_INGRESS))
            if entry.get("family") == "ray-llm"
            else Registrations(t).routes(t / "vllm/entrypoints"),
            "middleware": "SageMakerRouteMiddleware" in serve and "--middleware sagemaker_serve" in entry_sh,
            "middleware_regex": next(iter(re.findall(r're\.search\(r"([^"]+)"', serve)), ""),
            "telemetry_opt_out": opt_out,
        }
    )
    evidence = {
        "digest": entry["uri"].split("@", 1)[1],
        "public_manifest_matches": True,
        **{k: cfg[k] for k in ("entrypoint", "compressed_bytes")},
        "env": cfg["env"],
        "version": caps["version"],
        "python": caps["python"],
        "middleware": caps["middleware"],
        "middleware_regex": caps["middleware_regex"],
        "telemetry_opt_out": opt_out,
        "dev_mode_in_image_env": "VLLM_SERVER_DEV_MODE" in cfg["env"],
        # ray-llm: KubeRay starts the container with its own command, so SageMaker's start path never runs
        "sagemaker_standards": {"present": False, "why": "KubeRay starts the container: no SageMaker start path"}
        if entry.get("family") == "ray-llm"
        else sagemaker_standards(t),
        "endpoint_plugins": {
            "inventoried": False,
            "note": "vllm/entrypoints/launchers/app.py's build_app calls attach_endpoint_plugins after "
            "register_api_routers; plugins come from entry_points(group='vllm.endpoint_plugins') and may add or "
            "shadow routes. This probe doesn't list them: spike V (Task 3) does, before D2 is decided.",
        },
    }
    return caps, evidence


def mirror(entry: dict) -> str:
    """The entry's public-ECR repository: the probe pulls only from public ECR, never from AWS's registry."""
    repo = entry.get("public_mirror", "").removeprefix("public.ecr.aws/")
    if not repo:
        raise SystemExit(f"{entry['uri']} has no public_mirror in the lock: the probe pulls only from public ECR")
    return repo


def pinned(lock: dict, key: str) -> tuple[dict, dict, str]:
    """Lock entry `key`, its image's public config, and its public-ECR reference, which must serve the pinned digest."""
    entry = lock["sagemaker"][key]
    digest, repo = entry["uri"].split("@", 1)[1], mirror(entry)
    cfg = public_config(repo, digest)
    if cfg["manifest_sha256"] != digest:
        raise SystemExit(f"public ECR's {key} manifest is {cfg['manifest_sha256']}, the lock pins {digest}")
    return entry, cfg, f"public.ecr.aws/{repo}@{digest}"


def probe_vllm(lock: dict, key: str, source: Path | None = None) -> tuple[dict, dict]:
    """Lock entry `key`'s contract file and r0.json evidence (`{key: ...}`), from its image on public ECR, which must
    serve the pinned digest; with `source`, from an image copy already made there."""
    entry, cfg, image = pinned(lock, key)
    if source is not None:
        caps, evidence = read_image(source, cfg, entry, image)
    else:
        arch = entry.get("arch", "amd64")
        foreign = docker("version", "--format", "{{.Server.Arch}}").strip() != arch
        docker("pull", "--platform", f"linux/{arch}", image)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            copy_image(image, Path(tmp), f"linux/{arch}", foreign)
            caps, evidence = read_image(Path(tmp), cfg, entry, image)
    return caps, {key: evidence}


def _parse(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as e:
        raise SystemExit(f"{path}: SGLang's source doesn't parse here ({e.msg}, line {e.lineno})") from e


def _assigned(scope: ast.Module | ast.ClassDef, name: str) -> ast.expr | None:
    """The value of `name = ...` or `name: T = ...` directly in a module or class body (None: not assigned there)."""
    for n in scope.body:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return n.value
    return None


def _eval(path: Path, node: ast.expr | None, default=None):
    """ast.literal_eval of a node read from `path` (`default` for None), refused naming the file when not a literal."""
    try:
        return default if node is None else ast.literal_eval(node)
    except ValueError as e:
        raise SystemExit(f"{path}: {ast.unparse(node)[:80]} isn't a literal (line {node.lineno})") from e


def _hub_ids(path: Path) -> set[str]:
    """The Hub IDs every register_configs call in a pipeline config passes as hf_model_paths: a list of string literals,
    or a module-level name assigned one in the same file."""
    tree, found = _parse(path), set()
    for c in ast.walk(tree):
        if isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", "")) == "register_configs":
            arg = next((k.value for k in c.keywords if k.arg == "hf_model_paths"), None)  # SGLang passes it by name
            if isinstance(arg, ast.Name):
                name, arg = arg.id, _assigned(tree, arg.id)
                if arg is None:
                    raise SystemExit(f"{path}: hf_model_paths={name} isn't assigned in this file")
            found |= set(_eval(path, arg, ()))
    return found


# The texts SGLang's family detectors test, as ast.unparse writes them for a parameter p: the lower-cased name, with
# "-" and "_" removed too, or its part after the last "/" (engines._detects reads the same three)
PIPELINE_CONFIGS = "sglang.multimodal_gen.configs.pipeline_configs."  # a sibling config, imported by name
DETECTOR_TEXTS = {
    "{}.lower()": "lower",
    "{}.lower().replace('-', '').replace('_', '')": "squash",
    "{}.lower().rstrip('/').split('/')[-1]": "short",
}


def _text(x: ast.expr, names: dict[str, str]) -> str:
    """The DETECTOR_TEXTS kind `x` is: a variable bound to one (`names`), or one of the parameter's (names[p] == "");
    "" when neither."""
    if isinstance(x, ast.Name) and names.get(x.id):
        return names[x.id]
    src = ast.unparse(x)
    return next((k for t, k in DETECTOR_TEXTS.items() for p, v in names.items() if not v and src == t.format(p)), "")


def _string(x: ast.expr) -> str | None:
    return x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None


def _detector(path: Path, funcs: dict[str, ast.FunctionDef], node: ast.expr, names: dict[str, str]) -> list:
    """One family detector's expression as data: ["in" | "eq" | "re", text, string] (a substring, equality or
    re.search test of a DETECTOR_TEXTS text) under "all", "any" and "not"; any(s in text for s in (...)); a call of a
    function of the same file (_function). `names`: the parameter ("") and the variables bound to a text. Any other
    shape stops the probe, naming the file."""
    if isinstance(node, ast.BoolOp):
        return [
            "all" if isinstance(node.op, ast.And) else "any",
            *(_detector(path, funcs, v, names) for v in node.values),
        ]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ["not", _detector(path, funcs, node.operand, names)]
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        op, left, right = node.ops[0], node.left, node.comparators[0]
        if isinstance(op, ast.In | ast.NotIn) and _string(left) is not None and _text(right, names):
            found = ["in", _text(right, names), _string(left)]
            return ["not", found] if isinstance(op, ast.NotIn) else found
        if isinstance(op, ast.Eq) and _text(left, names) and _string(right) is not None:
            return ["eq", _text(left, names), _string(right)]
        search = isinstance(left, ast.Call) and ast.unparse(left.func) == "re.search" and not left.keywords
        if isinstance(op, ast.IsNot) and search and len(left.args) == 2 and ast.unparse(right) == "None":
            pattern, of = left.args  # no flags: a third argument or a keyword stops the probe
            if _string(pattern) is not None and _text(of, names):
                return ["re", _text(of, names), _string(pattern)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
        arg = node.args[0]
        if node.func.id == "any" and isinstance(arg, ast.GeneratorExp) and isinstance(arg.elt, ast.Compare):
            gen, elt = arg.generators[0], arg.elt
            loop = isinstance(gen.target, ast.Name) and ast.unparse(elt.left) == gen.target.id
            if (
                loop
                and isinstance(elt.ops[0], ast.In)
                and isinstance(gen.iter, ast.Tuple)
                and _text(elt.comparators[0], names)
            ):
                return ["any", *(["in", _text(elt.comparators[0], names), s] for s in _eval(path, gen.iter))]
        if node.func.id in funcs and isinstance(arg, ast.Name) and names.get(arg.id) == "":
            return _function(path, funcs, node.func.id)
    raise SystemExit(
        f"{path}: a model detector gpubox can't read as data: {ast.unparse(node)[:80]} (line {node.lineno})"
    )


def _function(path: Path, funcs: dict[str, ast.FunctionDef], name: str) -> list:
    """A detector that is a function of the same file: `v = <a text>` lines, then `return <a detector expression>`."""
    f = funcs[name]
    names = {f.args.args[0].arg: ""} if f.args.args else {}
    for stmt in f.body:
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            return _detector(path, funcs, stmt.value, names)
        target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
        kind = _text(stmt.value, names) if isinstance(stmt, ast.Assign) else ""
        if not (isinstance(target, ast.Name) and kind):
            raise SystemExit(
                f"{path}: the model detector {name} isn't text assignments and a return (line {stmt.lineno})"
            )
        names[target.id] = kind
    raise SystemExit(f"{path}: the model detector {name} returns nothing (line {f.lineno})")


def _detectors(path: Path) -> list[list]:
    """The model_detectors every register_configs call in a pipeline config passes (lambdas, or names of functions of
    the same file or imported by name from a sibling config), each as data (_detector), in the file's order."""
    tree, found = _parse(path), []
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    for n in tree.body:  # and the functions it imports by name from a sibling config
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith(PIPELINE_CONFIGS):
            sibling = path.parent / f"{(n.module or '').rsplit('.', 1)[1]}.py"
            there = (
                {f.name: f for f in _parse(sibling).body if isinstance(f, ast.FunctionDef)} if sibling.exists() else {}
            )
            funcs |= {a.name: there[a.name] for a in n.names if a.name in there}
    for c in ast.walk(tree):
        if isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", "")) == "register_configs":
            arg = next((k.value for k in c.keywords if k.arg == "model_detectors"), ast.List(elts=[]))
            for d in arg.elts if isinstance(arg, ast.List) else [arg]:
                if isinstance(d, ast.Lambda) and len(d.args.args) == 1:
                    found.append(_detector(path, funcs, d.body, {d.args.args[0].arg: ""}))
                elif isinstance(d, ast.Name) and d.id in funcs:
                    found.append(_function(path, funcs, d.id))
                else:
                    raise SystemExit(
                        f"{path}: a model detector gpubox can't read as data: {ast.unparse(d)[:80]} (line {d.lineno})"
                    )
    return found


LAYERWISE = "dit_layerwise_offload_modes"  # ModelDeploymentConfig's: the modes SGLang streams a config's DiT in


def _deployment_modes(path: Path, fn: ast.FunctionDef) -> list[str] | None:
    """A get_model_deployment_config's LAYERWISE, when every return is `ModelDeploymentConfig(...)` with keywords only,
    all naming the same literal (or leaving it out: SGLang's default, none). Any other shape stops the probe."""
    rets = [n.value for n in ast.walk(fn) if isinstance(n, ast.Return)]
    plain = all(
        isinstance(r, ast.Call) and ast.unparse(r.func) == "ModelDeploymentConfig" and all(k.arg for k in r.keywords)
        for r in rets
    )
    found = {
        tuple(_eval(path, next((k.value for k in r.keywords if k.arg == LAYERWISE), None), ()))
        for r in rets
        if isinstance(r, ast.Call)
    }
    if not rets or not plain or len(found) != 1:
        raise SystemExit(f"{path}: {fn.name} isn't one ModelDeploymentConfig(...) gpubox can read (line {fn.lineno})")
    return list(found.pop())


def _dit_layerwise(gen: Path) -> dict[str, list[str]]:
    """The registered Hub IDs (lower-cased) whose pipeline config SGLang streams the DiT of, layer by layer, and in
    which modes: the config's get_model_deployment_config LAYERWISE (configs/pipeline_configs/model_deployment_config.py
    :14, default none), the nearest class's along its bases; none when the class sets dmd_denoising_steps
    (auto_tune.py _should_auto_enable_dit_layerwise_offload). An ID registered with two different answers, or a
    registered config class no pipeline config defines, stops the probe."""
    classes: dict[str, tuple[Path, ast.ClassDef]] = {}
    files = sorted((gen / "configs/pipeline_configs").rglob("*.py"))
    for py in files:
        classes |= {c.name: (py, c) for c in _parse(py).body if isinstance(c, ast.ClassDef)}

    def own(name: str, attr: str):
        """(found, value) of `attr` (the method's modes, or dmd_denoising_steps not None) along `name`'s bases."""
        if name not in classes:
            return False, None
        py, c = classes[name]
        fn = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == attr), None)
        if fn is not None:
            return True, _deployment_modes(py, fn)
        value = _assigned(c, attr)
        if isinstance(value, ast.Call) and ast.unparse(value.func) == "field" and not value.args:  # a dataclass field
            value = next((k.value for k in value.keywords if k.arg in {"default", "default_factory"}), None)
        if value is not None:
            return True, not (isinstance(value, ast.Constant) and value.value is None)
        return next((f for b in c.bases if (f := own(ast.unparse(b).rsplit(".", 1)[-1], attr))[0]), (False, None))

    out: dict[str, list[str]] = {}
    for py in files:
        tree = _parse(py)
        for c in ast.walk(tree):
            if not (
                isinstance(c, ast.Call) and getattr(c.func, "id", getattr(c.func, "attr", "")) == "register_configs"
            ):
                continue
            kw = {k.arg: k.value for k in c.keywords}
            cls = ast.unparse(kw["pipeline_config_cls"]) if "pipeline_config_cls" in kw else ""
            if cls not in classes:
                raise SystemExit(
                    f"{py}: register_configs' pipeline_config_cls {cls or '(none)'} isn't a class of "
                    f"the pipeline configs (line {c.lineno})"
                )
            paths = kw.get("hf_model_paths")
            ids = _eval(py, _assigned(tree, paths.id) if isinstance(paths, ast.Name) else paths, ())
            modes = [] if own(cls, "dmd_denoising_steps")[1] else own(cls, "get_model_deployment_config")[1] or []
            for i in ids:
                if out.get(i.lower(), modes) != modes:
                    raise SystemExit(f"{py}: {i} is registered with two DiT layerwise answers (line {c.lineno})")
                out[i.lower()] = modes
    return {i: m for i, m in sorted(out.items()) if m}


def read_sglang(t: Path) -> dict:
    """What gpubox reads of the SGLang DLC, from an image copy in t (multimodal_gen/, bash_telemetry.sh), as source text
    only: the native pipelines (each class-level `pipeline_name` under runtime/pipelines, the generic fallback
    DiffusersPipeline left out), registry.py's non-diffusers pattern table, the overlay registry's source IDs, the Hub
    IDs register_configs names and its family detectors (as data: _detector), the registered IDs whose DiT SGLang
    streams layer by layer (_dit_layerwise), the IDs registry._get_config_info's name
    steps skip (configs/sensenova_u1.py's SENSENOVA_U1_MODEL_IDS, lower-cased), ServerArgs' fields (the serve flags'
    dests) and the telemetry opt-out variable. An absent file reads as nothing; one that doesn't parse, or a value that
    isn't a literal, is refused, naming it."""
    gen, pipelines = t / "multimodal_gen", set()
    for py in sorted((gen / "runtime/pipelines").rglob("*.py")):
        classes = (c for c in ast.walk(_parse(py)) if isinstance(c, ast.ClassDef))
        pipelines |= {_eval(py, v) for v in (_assigned(c, "pipeline_name") for c in classes) if v is not None}

    def tree(rel: str) -> ast.Module:
        return _parse(gen / rel) if (gen / rel).exists() else ast.Module(body=[], type_ignores=[])

    def literal(rel: str, name: str) -> dict:
        return _eval(gen / rel, _assigned(tree(rel), name), {})

    telemetry = (t / "bash_telemetry.sh").read_text(encoding="utf-8") if (t / "bash_telemetry.sh").exists() else ""
    table = literal("registry.py", "KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS")
    return {
        "pipelines": sorted(pipelines - {"DiffusersPipeline"}),
        "patterns": [[k, v] for k, v in table.items()],  # pairs: SGLang's order, which sort_keys would lose
        "overlay_ids": sorted(literal("runtime/utils/model_overlay.py", "BUILTIN_MODEL_OVERLAY_REGISTRY")),
        "hub_ids": sorted({i for py in sorted((gen / "configs/pipeline_configs").rglob("*.py")) for i in _hub_ids(py)}),
        "detectors": [d for py in sorted((gen / "configs/pipeline_configs").rglob("*.py")) for d in _detectors(py)],
        "dit_layerwise": _dit_layerwise(gen),
        "name_excluded": sorted(i.lower() for i in literal("configs/sensenova_u1.py", "SENSENOVA_U1_MODEL_IDS")),
        "flags": dataclass_fields(tree("runtime/server_args/server_args.py"), "ServerArgs"),
        "telemetry_opt_out": next(iter(re.findall(r"\b(OPT_OUT_TRACKING)\b", telemetry)), ""),
    }


def probe_sglang(lock: dict, key: str, source: Path | None = None) -> dict:
    """Lock entry `key`'s contract file (sglang.json), from its image on public ECR (anonymous), which must serve the
    pinned digest: pulled, and the parts read_sglang reads copied out with docker cp (no process of it runs); with
    `source`, from such a copy already made there. Refused when a table reads empty (SGLang moved a file)."""
    entry, cfg, image = pinned(lock, key)
    if source is None:
        docker("pull", "--platform", "linux/amd64", image)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            copy_tree(image, SGLANG_GEN, Path(tmp) / "multimodal_gen", "linux/amd64")
            copy_tree(image, TELEMETRY, Path(tmp) / "bash_telemetry.sh", "linux/amd64")
            found = read_sglang(Path(tmp))
    else:
        found = read_sglang(source)
    if not all(v for k, v in found.items() if k != "telemetry_opt_out"):
        raise SystemExit(f"{key}: read nothing for {[k for k, v in found.items() if not v]} in {image}")
    return seal(
        {
            "v": 1,
            "version": entry["version"],
            "image": entry["uri"],
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "source": (
                f"{image} (SGLANG_BUILD_COMMIT {cfg['env']['SGLANG_BUILD_COMMIT']}): {SGLANG_GEN}/runtime/pipelines/**, "
                "registry.py, runtime/utils/model_overlay.py, configs/pipeline_configs/*.py (Hub IDs and family "
                "detectors), configs/sensenova_u1.py (the IDs the name steps skip) and runtime/server_args/server_args.py, "
                f"and {TELEMETRY}"
            ),
            **found,
        }
    )


# TEI's lib.rs: each `(Config::<Variant>(..) | ..., <device>) =>` arm of the model match, and the model structs it loads
TEI_ARM = re.compile(
    r"\(\s*((?:Config::\w+\(\w+\)\s*\|\s*)*Config::\w+\(\w+\))\s*,\s*"
    r"(Device::Cpu \| Device::Metal\(_\)|Device::Cuda\(_\)|_)\s*,?\s*\)\s*=>"
)
TEI_DEVICES = {"Device::Cpu | Device::Metal(_)": ("cpu",), "Device::Cuda(_)": ("gpu",), "_": ("cpu", "gpu")}
TEI_LOAD = re.compile(r"\b(\w+Model)::load(?:_\w+)?\(")
# BertConfigWrapper's Jina variants are chosen by a repo name in _name_or_path or auto_map, never by model type
TEI_WRAPPER = re.compile(r"BertConfigWrapper::(\w+)\(")
TEI_DEFAULT_WRAPPER = "Bert"
TEI_USE = re.compile(r"pub use (\w+)::(\{[^}]*\}|\w+);")
TEI_CLASSIFIER_BAILS = re.compile(r"ModelType::Classifier\s*=>\s*\{?\s*candle::bail!")
TEI_FP32_ONLY = "is only supported in fp32 precision"  # an arm that refuses any dtype but float32


def _tei_arms(lib: str):
    """Each lib.rs model-match arm and its body (up to the next arm)."""
    arms = list(TEI_ARM.finditer(lib))
    for i, arm in enumerate(arms):
        yield arm, lib[arm.end() : arms[i + 1].start() if i + 1 < len(arms) else len(lib)]


def tei_fp32_types(lib: str, names: dict[str, str]) -> dict[str, list[str]]:
    """The model types TEI runs only at float32, per device: their lib.rs arm refuses any other dtype. TEI defaults to
    float16 on CUDA, so gpubox renders DTYPE float32 for them there (Task 9's carry to Task 10)."""
    out: dict[str, set[str]] = {"cpu": set(), "gpu": set()}
    for arm, body in _tei_arms(lib):
        if TEI_FP32_ONLY not in body:
            continue
        for variant in re.findall(r"Config::(\w+)\(", arm.group(1)):
            for device in TEI_DEVICES[arm.group(2)]:
                if variant in names:
                    out[device].add(names[variant])
    return {device: sorted(types) for device, types in out.items()}


def _tei_arm_loads(lib: str) -> dict[tuple[str, str], set[str]]:
    """(Config variant, cpu | gpu) -> the model structs its lib.rs arm may load, the default Bert wrapper's only."""
    loads: dict[tuple[str, str], set[str]] = {}
    for arm, body in _tei_arms(lib):
        marks = [(m.start(), m.group(1)) for m in TEI_WRAPPER.finditer(body)]
        structs = set()
        for m in TEI_LOAD.finditer(body):
            wrapper = next((w for at, w in reversed(marks) if at < m.start()), TEI_DEFAULT_WRAPPER)
            if wrapper == TEI_DEFAULT_WRAPPER:
                structs.add(m.group(1))
        for variant in re.findall(r"Config::(\w+)\(", arm.group(1)):
            for device in TEI_DEVICES[arm.group(2)]:
                loads.setdefault((variant, device), set()).update(structs)
    return loads


def _tei_struct_files(mod_rs: str) -> dict[str, str]:
    """Model struct -> its file under backends/candle/src/models (models/mod.rs's `pub use <file>::...`)."""
    return {item: module for module, items in TEI_USE.findall(mod_rs) for item in re.findall(r"\w+", items)}


def tei_model_files(lib: str, mod_rs: str) -> list[str]:
    """The model files lib.rs's arms load: the ones whose Classifier arm tei_classifier_types reads."""
    files = _tei_struct_files(mod_rs)
    return sorted({files[s] for structs in _tei_arm_loads(lib).values() for s in structs if s in files})


def tei_classifier_types(lib: str, mod_rs: str, models: dict[str, str], names: dict[str, str]) -> dict[str, list[str]]:
    """The model types whose classifier head TEI loads, per device (preflight re-review N1): every model file its
    lib.rs arm may load there has a `ModelType::Classifier` arm that doesn't `candle::bail!`. On a GPU an arm loads
    the flash model or the plain one by dtype and attention, so both must load it."""
    files = _tei_struct_files(mod_rs)
    out: dict[str, set[str]] = {"cpu": set(), "gpu": set()}
    for (variant, device), structs in _tei_arm_loads(lib).items():
        sources = [models.get(files.get(s, ""), "") for s in structs]
        if variant in names and sources and all(src and not TEI_CLASSIFIER_BAILS.search(src) for src in sources):
            out[device].add(names[variant])
    return {device: sorted(types) for device, types in out.items()}


def tei_config_names(lib: str) -> tuple[dict[str, str], list[str]]:
    """TEI's `enum Config` in lib.rs: each variant's model type (its serde rename, else kebab-case), and the aliases."""
    enum = re.search(r"enum Config \{(.*?)\n\}", lib, re.S)
    if not enum:
        raise SystemExit("TEI's enum Config wasn't found")
    names, rename = {}, None
    for raw_line in enum.group(1).splitlines():
        line = raw_line.strip()
        r = re.search(r'rename\(deserialize = "([^"]+)"\)|rename = "([^"]+)"|alias = "([^"]+)"', line)
        if r:
            rename = next(g for g in r.groups() if g)
            if "alias" in line:
                names.setdefault("_alias", []).append(rename)
                rename = None
            continue
        v = re.match(r"(\w+)\(", line)
        if v:
            variant = v.group(1)
            kebab = re.sub(r"(?<!^)(?=[A-Z])", "-", variant).lower()
            names[variant] = rename or kebab
            rename = None
    aliases = names.pop("_alias", [])
    return names, aliases


def tei_model_types() -> dict:
    """TEI's `enum Config` (serde renames), the arms that refuse a model type on CPU, and the model types whose
    classifier head loads (from each model file lib.rs loads), at the pinned commit."""
    raw = _get(f"{TEI_RAW}/{TEI_LIB}")
    lib = raw.decode()
    names, aliases = tei_config_names(lib)
    mod_raw = _get(f"{TEI_RAW}/{TEI_MODELS}/mod.rs")
    sources = {f: _get(f"{TEI_RAW}/{TEI_MODELS}/{f}.rs") for f in tei_model_files(lib, mod_raw.decode())}
    models = {f: b.decode() for f, b in sources.items()}
    classifier = tei_classifier_types(lib, mod_raw.decode(), models, names)
    cpu_refused = set(re.findall(r"\(Config::(\w+)\(_\), Device::Cpu \| Device::Metal\(_\)\) => Err", lib))
    every = set(names.values()) | set(aliases)
    cpu = {t for v, t in names.items() if v not in cpu_refused}
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES  # the models group (transformers 5.19)

    return seal(
        {
            "v": 1,
            "version": TEI_TAG.lstrip("v"),
            "tag": TEI_TAG,
            "commit": TEI_COMMIT,
            "source": f"{TEI_RAW}/{TEI_LIB}",
            "source_sha256": sha256(raw),
            "model_types": {"cpu": sorted(cpu | ({"new"} if "gte" in cpu else set())), "gpu": sorted(every)},
            # gte's alias "new" is the same arm (lib.rs's `#[serde(alias = "new")] Gte`)
            "classifier_types": {d: sorted({*t, *(["new"] if "gte" in t else [])}) for d, t in classifier.items()},
            "fp32_types": tei_fp32_types(lib, names),
            "classifier_sources": {
                f"{TEI_MODELS}/{f}.rs": sha256(b) for f, b in sorted({"mod": mod_raw, **sources}.items())
            },
            # TEI's own implementations of model types the Hub library doesn't register: their repos ship the code as
            # auto_map, and TEI runs that family natively (select.tei.TeiSelector serves auto_map repos only of these types)
            "remote_code_types": sorted(every - set(CONFIG_MAPPING_NAMES)),
        }
    )


def tei_cuda_digest() -> dict:
    """The TEI 1.9.4 CUDA DLC in AWS's registry, read-only with GPUBOX_AWS_RO_PROFILE (never written), through the
    AWS config and credentials files the tests use (tests.harness.testenv: GPUBOX_AWS_CONFIG_FILE, else AWS_CONFIG_FILE)."""
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # GPUBOX_AWS_* before tests.spike.sm reads them
    from tests.spike import sm

    s = sm.session(read_only=True)  # the identity-pinned read-only session (account checked against .env)
    ecr = s.client("ecr")
    found = []
    for page in ecr.get_paginator("describe_images").paginate(registryId=TEI_REGISTRY, repositoryName="tei"):
        for d in page["imageDetails"]:
            tags = d.get("imageTags") or []
            if any("tei1.9.4-gpu" in t for t in tags):
                found.append({"digest": d["imageDigest"], "tags": sorted(tags), "pushed": str(d["imagePushedAt"])})
    if not found:
        raise SystemExit(f"no tei1.9.4-gpu tag in {TEI_REGISTRY}/tei")
    return max(found, key=lambda d: d["pushed"])


def write(tei_cuda: bool, source: Path | None = None) -> None:
    lock, evidence = json.loads(LOCK.read_text(encoding="utf-8")), {}
    seen: set[str] = set()
    for key in VLLM_KEYS:
        caps, found = probe_vllm(lock, key, source and source / key)
        (OUT / f"{key}.json").write_text(json.dumps(caps, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        evidence |= found
        std = found[key].get("sagemaker_standards") or {}  # absent on an image with no SageMaker start path
        seen |= set(std.get("env") or {}) | {p + "*" for p in std.get("env_prefixes") or {}}
    if gone := unread(seen, STARTUP_ENV):
        raise SystemExit(f"STARTUP_ENV entries no pinned image reads: {gone}: re-read the start paths and drop them")
    for key in SGLANG_KEYS:
        doc = probe_sglang(lock, key, source and source / key)
        (OUT / f"{key}.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tei_caps = tei_model_types()
    (OUT / "tei.json").write_text(json.dumps(tei_caps, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    evidence["tei"] = {
        "commit": tei_caps["commit"],
        "source_sha256": tei_caps["source_sha256"],
        "model_types": tei_caps["model_types"],
    }
    if EVIDENCE.exists():  # keep what other steps recorded (tei_cuda's CUDA requirement and AMI)
        evidence = {**json.loads(EVIDENCE.read_text(encoding="utf-8")), **evidence}
    if tei_cuda:
        evidence["tei_cuda"] = {**evidence.get("tei_cuda", {}), **tei_cuda_digest()}
        print(json.dumps(evidence["tei_cuda"], indent=2))
    EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stale(name: str, doc: dict, entry: dict, cfg: dict, framework: str = "vllm-server") -> list[str]:
    """What `check` flags in a vendored vLLM or SGLang contract file without re-reading the image (pure): a hand edit
    (its seal), another image than its lock entry's, a public manifest that isn't the pinned digest, and another engine
    version than that image's `framework` label (`cfg`: public_config of the entry's digest)."""
    found = [f"{name} sha256"] if seal(doc) != doc else []
    found += [f"{name} image"] if doc.get("image") != entry["uri"] else []
    found += [f"{name} public manifest"] if cfg["manifest_sha256"] != entry["uri"].split("@", 1)[1] else []
    return found + ([f"{name} version"] if label_version(cfg["labels"], framework) != doc.get("version") else [])


def check(image: bool = False, source: Path | None = None) -> int:
    """Re-derive tei.json from TEI's source at the pinned commit (its source_sha256 and sha256 included), and hold each
    vLLM and SGLang contract file to its seal, its lock entry and that image's label (stale); with `image` (or `source`),
    also re-derive each and r0.json's vLLM parts from the images as `write` would. Exit 1 on drift."""
    drift = []
    tei = json.loads((OUT / "tei.json").read_text(encoding="utf-8"))
    if tei_model_types() != tei:
        drift.append("tei.json")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    r0 = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    for key in VLLM_KEYS:
        name, entry = f"{key}.json", lock["sagemaker"][key]
        doc = json.loads((OUT / name).read_text(encoding="utf-8"))
        drift += stale(name, doc, entry, public_config(mirror(entry), entry["uri"].split("@", 1)[1]))
        if image or source is not None:
            caps, evidence = probe_vllm(lock, key, source and source / key)
            drift += [name] if caps != doc else []
            drift += [f"r0.json {key}"] if {**r0, **evidence} != r0 else []
    for key in SGLANG_KEYS:
        name, entry = f"{key}.json", lock["sagemaker"][key]
        doc = json.loads((OUT / name).read_text(encoding="utf-8"))
        drift += stale(name, doc, entry, public_config(mirror(entry), entry["uri"].split("@", 1)[1]), "sglang")
        if image or source is not None:
            drift += [name] if probe_sglang(lock, key, source and source / key) != doc else []
    print("drift: " + ", ".join(drift) if drift else "no drift")
    return 1 if drift else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    given = Path(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else None
    if cmd == "write":
        write("--tei-cuda" in sys.argv, given)
    elif cmd == "check":
        raise SystemExit(check("--image" in sys.argv, given))
    else:
        raise SystemExit(__doc__)
