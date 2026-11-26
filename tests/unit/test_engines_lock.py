"""engines.lock.json v2 and the capability data extracted from the pinned images (Task 2): what the presets rely on."""

import ast
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from gpubox import engines
from gpubox.contracts import engine_args
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import engine_env

REPO = Path(__file__).resolve().parents[2]
R0 = REPO / "docs/spikes/te/r0.json"

# Routes the AWS route= middleware may reach on the pinned vLLM image, by the condition in vLLM's routers.py that
# registers them (vllm.json's `condition`, read from the source, never from a decorator scan alone). A new POST route,
# or a known one under a new condition, fails here until a human reviews it.
INFERENCE_POST = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/rerank",
    "/v2/rerank",
    "/rerank",
    "/score",
    "/v1/score",
    "/pooling",
    "/classify",
    "/tokenize",
    "/detokenize",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/responses",
    "/v1/messages",
    "/invocations",
    "/v1/responses/{response_id}/cancel",
    "/v1/systemone",  # D1 (vLLM v2.7 plan): the served model through its chat template, as chat completions do
    # 0.33.0's Decisions API (entrypoints/openai/decisions/api_router.py): the served model, like the routes above.
    # Registered with no gate, but its handler is app.state.openai_serving_decisions, which only a model that
    # supports it sets; otherwise the route answers 501 Not Implemented.
    "/v1/decisions",
}
# Registered with no gate for every model that generates (or renders), and not inference: reachable by any direct
# invoker (snippets B and S, Lambda, CI) through route=. /scale_elastic_ep with a valid body drains requests
# (drain_timeout 120 s). The set the human reviews as decision D2 (plan "Human decisions"). Step 4 adds the render,
# derender and token-in/token-out generate paths exactly as vllm.json lists them for the pinned image: every POST route
# whose condition names none of NEVER_ENABLED and that isn't in INFERENCE_POST, grouped here by that condition.
REVIEWED_ALWAYS_ON = {
    # always, or 'generate' in supported_tasks ('embed' for /v2/embed): on for every chat, completion or embedding model
    "/scale_elastic_ep",
    "/is_scaling_elastic_ep",
    "/ping",
    "/generative_scoring",
    "/v1/chat/completions/batch",
    "/v1/messages/count_tokens",
    "/v2/embed",
    # scale-out: registered only with the --enable-scale-out or --tokens-only engine arg (vLLM 0.31.1's
    # register_scale_out_api_routers returns early without them; engine_args.FORBIDDEN refuses both); both abort
    # routes abort in-flight requests by id, and /abort_requests also needs --tokens-only
    "/inference/v1/generate",
    "/inference/v1/abort_requests",
    "/abort_requests",
    "/v1/chat/completions/render",
    "/v1/chat/completions/derender",
    "/v1/completions/render",
    "/v1/completions/derender",
    "/v1/messages/render",
    "/v1/responses/render",
    # registered only with VLLM_ENABLE_COHERE_API set and the cohere SDK installed (render: also scale-out)
    "/cohere/v2/chat",
    "/cohere/v2/chat/render",
}
# Conditions gpubox never turns on: dev mode, runtime LoRA, a profiler, fault tolerance (engine_env.FORBIDDEN_ENV and
# engine_args.FORBIDDEN refuse each).
NEVER_ENABLED = ("VLLM_SERVER_DEV_MODE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING", "profiler", "enable_fault_tolerance")

# Every way the pinned vLLM image's start path (its /usr/local/bin scripts, AWS's hosting and supervisor library) lets
# the env change what runs, by env family, each name (or PREFIX*) with its default as the source gives it (r0.json,
# vllm.sagemaker_standards). Task 10's FORBIDDEN_ENV refuses these families and renders STANDARD_AUTO_INSTALL_REQ=false
# (preflight R53). A new pin that adds or changes a path fails here until a human reviews it.
CHANGES_WHAT_RUNS = {
    "CUSTOM_": {
        "CUSTOM_FASTAPI_INVOCATION_HANDLER": None,
        "CUSTOM_FASTAPI_MIDDLEWARE_PRE_POST_PROCESS": None,
        "CUSTOM_FASTAPI_MIDDLEWARE_THROTTLE": None,
        "CUSTOM_FASTAPI_PING_HANDLER": None,
        "CUSTOM_POST_PROCESS": None,
        "CUSTOM_PRE_PROCESS": None,
        "CUSTOM_SCRIPT_FILENAME": "model.py",
    },
    "HF_MODEL_ID": {"HF_MODEL_ID": None},
    "OPT_OUT_TRACKING": {"OPT_OUT_TRACKING": None},
    "PROCESS_": {"PROCESS_AUTO_RECOVERY": "true"},
    "SAGEMAKER_": {"SAGEMAKER_*": None, "SAGEMAKER_MODEL_PATH": ["/opt/ml/model", "/opt/ml/model/"]},
    # the two credentials are v2.8's: the entrypoint exports them as VLLM_API_KEY and HF_TOKEN, which vLLM and the
    # Hub read, and unsets its own name so no key reaches the command line (engine_env.FORBIDDEN_ENV refuses all four)
    "SM_VLLM_": {"SM_VLLM_*": None, "SM_VLLM_API_KEY": [None, ""], "SM_VLLM_HF_TOKEN": None, "SM_VLLM_MODEL": None},
    "STANDARD_": {"STANDARD_AUTO_INSTALL_REQ": "true", "STANDARD_PIP_ARGS": None},
    "SUPERVISOR_": {"SUPERVISOR_*": None, "SUPERVISOR_CONFIG_PATH": [None, "/tmp/supervisord.conf"]},  # noqa: S108
}
# The env the start path reads that changes only logging, retries or telemetry's test mode.
TUNES_ONLY = {"LOG_LEVEL", "SAGEMAKER_CONTAINER_LOG_LEVEL", "PROCESS_MAX_START_RETRIES", "TEST_MODE"}
# Files in the model dir (SAGEMAKER_MODEL_PATH) the start path runs as code -> whether it does so by default.
MODEL_DIR_CODE = {"model.py": True, "requirements.txt": True, "requirements/": True}


def _named(node: ast.AST) -> set[str]:
    """Every name, attribute and string constant in an expression: exact words, never substrings."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
    return out


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return [c for v in test.values for c in _conjuncts(v)]
    return [test]


def _off_test(node: ast.AST) -> ast.AST | None:
    """The part a test reads as "off": `not X`, `X is None`, `X == False` (and `is False`)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.Is, ast.Eq))
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value in {None, False}
    ):
        return node.left
    return None


def _enables(term: ast.expr) -> bool:
    """A term that holds only when its flag is on: the flag itself, a getattr of it, or `<flag> is not None`."""
    if isinstance(term, ast.Compare):
        return (
            len(term.ops) == 1
            and isinstance(term.ops[0], (ast.IsNot, ast.NotEq))
            and isinstance(term.comparators[0], ast.Constant)
            and term.comparators[0].value in {None, False}
        )
    return isinstance(term, (ast.Name, ast.Attribute, ast.Call))


def never_enabled(condition: str) -> bool:
    """A route gpubox never serves: a top-level `and` term of its condition turns on only with a NEVER_ENABLED flag.
    A flag inside `not` or `or` doesn't count, so such a route stays reachable and up for review."""
    tree = ast.parse(condition, mode="eval").body
    return any(_enables(t) and _named(t) & set(NEVER_ENABLED) for t in _conjuncts(tree))


def negated_flags(condition: str) -> set[str]:
    """NEVER_ENABLED flags a condition reads as off: a route that a never-enabled flag's absence turns on."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(condition, mode="eval")):
        off = _off_test(node)
        if off is not None:
            found |= _named(off) & set(NEVER_ENABLED)
    return found


def test_every_engine_is_digest_pinned_with_family_and_version():
    for key, e in images.lock()["sagemaker"].items():
        assert images.DIGEST_URI.match(e["uri"]), key
        if key == "ray-llm":  # EKS's LLM image (M4b ruling 35): no SageMaker family, so no AMI
            assert (e["family"], e["ami"]) == ("ray-llm", None) and e["family"] not in images.FAMILIES, key
            continue
        assert e["family"] in images.FAMILIES and e["version"], key
        assert (e["accelerator"] == "gpu") == bool(e["ami"]), key


def test_the_vllm_preset_is_the_al2023_image_above_the_ssrf_floor():
    e = images.variant("vllm", "gpu")
    assert e.key == "vllm" and e.tag == "server-sagemaker-cuda-v2.8"
    assert e.uri.endswith("@sha256:d084c1bf01bcb6237527d13b315153c877716a2dd1b25c276ca037b29c074e5e")
    assert e.ami == "al2023-ami-sagemaker-inference-gpu-4-1"
    assert images.version_tuple(e.version) >= images.VLLM_FLOOR
    assert engines.VllmCaps.load().version == e.version and engines.VllmCaps.load().middleware


def test_families_resolve_by_accelerator_and_refuse_what_they_lack():
    from gpubox.errors import GpuboxError

    assert images.variant("tei", "cpu").key == "tei-cpu" and images.variant("tei", "gpu").key == "tei-cuda"
    assert images.variant("ray", "gpu").key == "ray-cuda"
    try:
        images.variant("vllm", "cpu")
    except GpuboxError as e:
        assert e.code == "engine-needs-gpu"
    else:
        raise AssertionError("vllm has no x86 CPU variant")
    assert images.variant("vllm", "cpu-arm64").key == "vllm-cpu"  # AWS's arm64 image, for Graviton (decision C)
    assert images.lock()["sagemaker"]["huggingface-vllm"]["fallback"] is True


def test_the_graviton_image_has_its_own_contract_file():
    """vllm-cpu is vLLM 0.30.0, not the GPU pin's 0.31.1: engines.VllmCaps.load(key) reads engines/<key>.json, once per key."""
    cpu = engines.VllmCaps.load("vllm-cpu")
    assert cpu.version == images.engine("vllm-cpu").version == "0.30.0" != engines.VllmCaps.load().version
    doc = json.loads((REPO / "src/gpubox/engines/vllm-cpu.json").read_text(encoding="utf-8"))
    assert doc["image"] == images.engine("vllm-cpu").uri and cpu.middleware
    # read once, then cached
    assert engines.VllmCaps.load("vllm") == engines.VllmCaps.load() and engines.VllmCaps.load("vllm-cpu") is cpu


def test_tei_model_types_follow_its_backends():
    tei = engines.TeiCaps.load()
    assert tei.version == images.variant("tei", "cpu").version == "1.9.4"
    assert {"bert", "xlm-roberta", "distilbert", "mpnet", "modernbert"} <= tei.model_types("cpu")
    assert {"mistral", "qwen2"} <= tei.model_types("gpu") - tei.model_types("cpu")  # CUDA-only in TEI's candle


def test_vllm_capabilities_hold_what_the_presets_use():
    v = engines.VllmCaps.load()
    assert {"Qwen3ForCausalLM", "Idefics3ForConditionalGeneration"} <= v.generate | v.multimodal
    assert {"max-model-len", "gpu-memory-utilization", "served-model-name", "runner", "hf-overrides"} <= v.flags
    # The last three come from vLLM's frontend args, which live in another file than the engine args and have moved
    # twice. Every flag above was an engine arg, so when 0.33.0 moved the frontend file the probe read it as empty and
    # this test still passed on a contract missing 22 real flags (2026-11-18). One flag from each file is the guard.
    assert {"api-key", "chat-template", "allowed-origins"} <= v.flags
    assert all(re.fullmatch(r"[a-z0-9][a-z0-9-]*", f) for f in v.flags), "a private field read as a flag"
    assert "hermes" in v.tool_parsers


@pytest.mark.parametrize(
    "condition,never",
    [
        ("envs.VLLM_SERVER_DEV_MODE", True),
        ("'generate' in supported_tasks and envs.VLLM_SERVER_DEV_MODE", True),
        ("getattr(args, 'enable_fault_tolerance', False)", True),
        ("profiler_config is not None and profiler_config.profiler is not None", True),
        ("not envs.VLLM_SERVER_DEV_MODE", False),
        ("envs.VLLM_SERVER_DEV_MODE or 'generate' in supported_tasks", False),
        ("profiler_config.profiler is None", False),
        ("envs.VLLM_SERVER_DEV_MODE_EXTRA", False),
        ("'generate' in supported_tasks", False),
        ("always", False),
        ("unregistered", False),
    ],
)
def test_a_route_is_never_enabled_only_when_its_condition_needs_the_flag_on(condition, never):
    assert never_enabled(condition) is never


VLLM_KEYS = ["vllm", "vllm-cpu"]  # each vLLM image's routes are reviewed: consent shows the image's own


@pytest.mark.parametrize("key", VLLM_KEYS)
def test_no_route_is_registered_by_a_never_enabled_flag_being_off(key):
    assert negated_flags("not envs.VLLM_SERVER_DEV_MODE") == {"VLLM_SERVER_DEV_MODE"}
    assert not {
        r["path"]: negated_flags(r["condition"])
        for r in engines.VllmCaps.load(key).routes
        if negated_flags(r["condition"])
    }


@pytest.mark.parametrize("key", VLLM_KEYS)
def test_every_reachable_post_route_is_inference_or_reviewed(key):
    reachable = {
        r["path"]: r["condition"]
        for r in engines.VllmCaps.load(key).routes
        # a path the probe records as source text is reviewed by UNREAD_PATHS below, which holds its methods too
        if r["method"] == "POST" and r["path"].startswith("/") and not never_enabled(r["condition"])
    }
    unexpected = set(reachable) - INFERENCE_POST - REVIEWED_ALWAYS_ON
    assert not unexpected, f"vLLM POST routes reachable through route=: review them with the human: {unexpected}"
    older = set() if key == "vllm" else {"/inference/v1/abort_requests"}  # vllm-cpu's vLLM 0.30.0 predates it
    assert set(reachable) >= REVIEWED_ALWAYS_ON - older, "a reviewed always-on route moved: re-read routers.py"


@pytest.mark.parametrize("key", VLLM_KEYS)
def test_every_route_records_where_it_is_registered(key):
    assert all(r["condition"] for r in engines.VllmCaps.load(key).routes)
    assert any(r["condition"] == "always" for r in engines.VllmCaps.load(key).routes)


# Paths the probe records as source text, not a literal, each reviewed -> (its methods, a flag its condition names):
UNREAD_PATHS = {
    # offline_docs.py's Swagger UI OAuth2 redirect, a static page beside /docs, under the same condition:
    # --enable-offline-docs, which neither engine_args.VLLM nor the allowlist-only env takes, so never enabled
    "app.swagger_ui_oauth2_redirect_url": (("GET",), "enable_offline_docs"),
    # 0.33.0's scale-out stubs (entrypoints/scale_out/factories.py): WITHOUT --enable-scale-out or --tokens-only,
    # which engine_args.FORBIDDEN refuses, vLLM registers every scale-out route pointing at disabled_scale_out,
    # which answers 403 PermissionDenied. So these five exist only to refuse, and gpubox's refusal of the two flags
    # is what puts them in this shape: reachable, and able to do nothing. Their literal forms are the scale-out
    # entries of REVIEWED_ALWAYS_ON, registered for real only when a flag gpubox refuses is set.
    "route.path": (("DELETE", "GET", "PATCH", "POST", "PUT"), "enable_scale_out"),
}


@pytest.mark.parametrize("key", VLLM_KEYS)
def test_every_route_path_is_a_literal_or_reviewed(key):
    unread: dict[str, list[dict]] = {}
    for r in engines.VllmCaps.load(key).routes:
        if not r["path"].startswith("/"):
            unread.setdefault(r["path"], []).append(r)
    expected = {p: v for p, v in UNREAD_PATHS.items() if key == "vllm" or p != "route.path"}  # 0.30.0 predates it
    assert set(unread) == set(expected), "a route path vLLM computes: review it with the human"
    for path, (methods, flag) in expected.items():
        assert sorted(r["method"] for r in unread[path]) == sorted(methods), path
        assert all(flag in r["condition"] for r in unread[path]), path
        assert flag not in engine_args.VLLM and f"SM_VLLM_{flag.upper()}" not in engine_env.ENGINE_ENV_NAMES, path


def test_transcription_and_tei_remote_code_families_are_data():
    assert engines.VllmCaps.load().transcription  # architectures whose class implements SupportsTranscription
    assert engines.TeiCaps.load().remote_code_types <= engines.TeiCaps.load().model_types("gpu")


def test_the_suffix_rule_serves_converted_architectures_as_vllm_does():
    """R56: vLLM serves an architecture its registry doesn't list from one it does, by swapping the suffix
    (registry._normalize_arch over config/model.py's _SUFFIX_TO_DEFAULTS): a sequence-classification head on a
    causal LM, an LLM's base model as an embedder. Read from the vendored rule, in vLLM's priority order."""
    v = engines.VllmCaps.load()
    assert v.suffixes[0] == ("ForCausalLM", "generate", "none") and v.suffixes[-1] == ("Model", "pooling", "embed")
    assert ("ForSequenceClassification", "pooling", "classify") in v.suffixes
    lm = sorted(
        a
        for a in v.generate
        if a.endswith("ForCausalLM") and a.removesuffix("ForCausalLM") + "Model" not in v.architectures
    )[0]
    head = lm.removesuffix("ForCausalLM")
    assert v.resolve(lm) == lm  # listed: itself
    assert v.resolve(head + "ForSequenceClassification", "pooling") == lm  # a classifier built from the causal LM
    assert v.resolve(head + "Model", "pooling") == lm  # its base model, embedded
    assert v.resolve(head + "ForSequenceClassification", "generate") == ""  # a classifier never generates
    assert v.resolve("NoSuchForSequenceClassification", "pooling") == "" and v.resolve("Unsuffixed") == ""
    assert v.generative_base(head + "Model") == lm and v.generative_base(lm) == lm
    assert v.generative_base("XModel") == "" and v.generative_base("Unsuffixed") == ""


def test_architectures_is_every_architecture_the_pinned_image_serves():
    v = engines.VllmCaps.load()
    for part in (v.generate, v.pooling, v.score, v.multimodal, v.transcription):
        assert part and part <= v.architectures  # each registry table read, none empty


def test_the_start_path_records_every_way_the_env_or_model_dir_changes_what_runs():
    s = json.loads(R0.read_text(encoding="utf-8"))["vllm"]["sagemaker_standards"]
    assert s["changes_what_runs"] == CHANGES_WHAT_RUNS
    assert {c["path"]: c["default_on"] for c in s["model_dir_code"]} == MODEL_DIR_CODE
    reviewed = {name for family in CHANGES_WHAT_RUNS.values() for name in family} | TUNES_ONLY
    read = set(s["env"]) | {p + "*" for p in s["env_prefixes"]}
    assert read - {"SAGEMAKER_TRANSFORMS_*"} == reviewed  # SAGEMAKER_TRANSFORMS_* is inside SAGEMAKER_*
    assert all(s["env"][n]["changes_what_runs"] is False for n in TUNES_ONLY)
    assert s["preloads"] == "/opt/ml/model/model.py" and s["preloaded_at_bootstrap"] is True
    # the one read the probe can't name (it takes the name from a table of CUSTOM_* constants, all in CHANGES_WHAT_RUNS)
    assert s["unresolved_reads"] == [
        "model_hosting_container_standards/common/fastapi/middleware/source/environment_loader.py:load_middleware"
    ]


def test_endpoint_plugins_are_marked_not_inventoried():
    plugins = json.loads(R0.read_text(encoding="utf-8"))["vllm"]["endpoint_plugins"]
    assert plugins["inventoried"] is False and "spike V" in plugins["note"]


def test_the_length_rules_are_vendored_with_the_pin():
    """vllm.json's max_len (probe_engines.max_len_rules, from config/model.py _get_and_verify_max_len): sizing derives
    the model maximum by them, so plan never sizes above what vLLM derives."""
    caps = engines.VllmCaps.load()
    assert caps.max_len_default == 2048 and {"yarn", "longrope", "llama3"} <= caps.rope_unscaled_types
    assert caps.rope_prescaled_model_types and all(isinstance(m, str) and m for m in caps.rope_prescaled_model_types)


# The seals as reviewed (preflight review M10): a file resealed after a hand edit still hashes its own payload, so the
# test also holds it to the seal a review recorded here. A probe run that changes a file changes its line in review.
SEALS = {
    "vllm.json": "e8163b0353feedc899335b5f60ec339e5c0e429d3fff48e8df8d115b642ddf4b",  # Task 9: suffixes, max_len
    "tei.json": "4a2e2b86e2856ec6b7a3c678d90068ddaf554f0606a133e65e5fc0538981b356",  # Task 10: fp32_types
    "vllm-cpu.json": "0ffe80f3f6828a374470c1e1ef224043bf3f5aa8615ab74db7887f278b96a1b1",  # instance-catalog Task 11
    "sglang.json": "e6dedc67be1e37890b3a589676c540470130806c63bf1181559139bc8c392b58",  # SGLang diffusion Task 4: + dit_layerwise
}


@pytest.mark.parametrize("name", ["vllm.json", "tei.json", "vllm-cpu.json", "sglang.json"])
def test_each_vendored_file_hashes_its_own_payload(name):
    """The sha256 covers the whole file but itself (canonical JSON), so a hand edit shows; sha256_covers says so; and
    it is the seal recorded in SEALS."""
    doc = json.loads((REPO / "src/gpubox/engines" / name).read_text(encoding="utf-8"))
    payload = {k: v for k, v in doc.items() if k != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == doc["sha256"]
    assert "sort_keys" in doc["sha256_covers"] and "without" in doc["sha256_covers"]
    assert doc["sha256"] == SEALS[name], f"{name} was resealed: review the change, then record its seal in SEALS"


def test_the_vendored_sources_are_pinned():
    tei = json.loads((REPO / "src/gpubox/engines/tei.json").read_text(encoding="utf-8"))
    assert re.search(r"/text-embeddings-inference/[0-9a-f]{40}/backends/candle/src/lib\.rs$", tei["source"])
    assert len(tei["source_sha256"]) == 64 and tei["tag"] == "v1.9.4"
    for name in ("vllm.json", "vllm-cpu.json"):
        vllm = json.loads((REPO / "src/gpubox/engines" / name).read_text(encoding="utf-8"))
        assert vllm["python"] == (REPO / ".python-version").read_text(encoding="utf-8").strip(), name  # ast.unparse's


def test_each_rays_freeze_names_that_entrys_image_digest():
    ray = [images.engine(k) for k, e in images.lock()["sagemaker"].items() if e["family"] == "ray"]
    assert {e.key for e in ray} >= {"ray-cpu", "ray-cuda"}
    for e in ray:
        header = (REPO / "src/gpubox" / e.freeze).read_text(encoding="utf-8").splitlines()[0]
        assert e.uri.rsplit("@", 1)[-1] in header, f"{e.key}: the image digest moved without a new freeze"
        assert e.python and e.platform


def test_rays_thirdparty_versions_are_recorded_per_ray_version():
    ray = [images.engine(k) for k, e in images.lock()["sagemaker"].items() if e["family"] == "ray"]
    assert {e.key for e in ray} >= {"ray-cpu", "ray-cuda"}
    by_version: dict[str, tuple[str, ...]] = {}
    for e in ray:
        assert e.thirdparty
        assert list(e.thirdparty) == sorted(e.thirdparty)
        assert all(re.fullmatch(r"[a-z0-9-]+==[0-9][0-9A-Za-z.+!-]*", t) for t in e.thirdparty)
        assert by_version.setdefault(e.version, e.thirdparty) == e.thirdparty  # one Ray wheel, one thirdparty_files


def test_every_pinned_image_has_the_same_digest_in_every_region():
    """W3: a region's URI is the same repository and digest from that region's registry (lock `regions`); only the
    URI changes, and us-east-1's is the lock's own."""
    keys = images.lock()["sagemaker"]
    for region, registries in images.lock()["regions"].items():
        for key in keys:
            e = images.engine(key)
            if registries[e.uri.split(".", 1)[0]] is None:  # AWS publishes no such image there: refused, never guessed
                with pytest.raises(GpuboxError, match=f"image-not-in-region: AWS publishes no .* in {region}"):
                    images.in_region(e, region)
                continue
            there = images.in_region(e, region)
            assert images.DIGEST_URI.match(there.uri) and f".dkr.ecr.{region}.amazonaws.com/" in there.uri, there.uri
            assert there.uri.split("/", 1)[1] == e.uri.split("/", 1)[1] and replace(there, uri=e.uri) == e
    assert all(images.in_region(images.engine(k), "us-east-1") == images.engine(k) for k in keys)
    assert images.in_region(images.engine("tei-cpu"), "us-west-2").uri.startswith("246618743249.dkr.ecr.us-west-2.")
    assert images.in_region(images.engine("ray-cpu"), "us-west-2").uri.startswith("763104351884.dkr.ecr.us-west-2.")
    assert images.in_region(images.engine("ray-cpu"), "af-south-1").uri.startswith("626614931356.dkr.ecr.af-south-1.")
    with pytest.raises(GpuboxError, match="image-not-in-region"):  # a region AWS's list doesn't name
        images.in_region(images.engine("ray-cpu"), "cn-north-1")
    assert set(images.lock()["checked"]) <= set(images.lock()["regions"])
    assert set(images.uris().values()) == set(keys)  # every key, in each region that serves it


def test_a_checked_region_serves_the_pinned_image_without_a_read():
    """Plan reads a digest back only outside the lock's `checked` regions (no session is touched here: None would
    fail); a region AWS publishes no such image in is refused before any read."""
    for region in images.lock()["checked"]:
        assert images.served(None, images.engine("tei-cpu"), region) == images.in_region(
            images.engine("tei-cpu"), region
        )
    with pytest.raises(GpuboxError, match="image-not-in-region: AWS publishes no tei-cpu image"):
        images.served(None, images.engine("tei-cpu"), "ap-southeast-5")  # AWS's list: no TEI registry there
