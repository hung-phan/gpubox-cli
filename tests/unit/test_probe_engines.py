"""scripts/probe_engines.py's source readers, on small synthetic sources rather than the image: the route walker that
labels each vLLM route with the `if` tests registering it, the start path's env inventory, and the CLI flag reader."""

import importlib.util
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("probe_engines", REPO / "scripts" / "probe_engines.py")
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)

ROUTERS = "vllm/entrypoints/launchers/api_server/routers.py"
HEAD = "from fastapi import APIRouter\nfrom vllm import envs\n\nrouter = APIRouter()\n"


def conditions(tmp_path: Path, files: dict[str, str]) -> dict[tuple[str, str], list[str]]:
    """(METHOD, path) -> the conditions the walker gives it, for a synthetic vllm package under tmp_path."""
    for rel, src in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(src), encoding="utf-8")
    out: dict[tuple[str, str], list[str]] = {}
    for r in probe.Registrations(tmp_path).routes(tmp_path / "vllm/entrypoints"):
        out.setdefault((r["method"], r["path"]), []).append(r["condition"])
    return {k: sorted(v) for k, v in out.items()}


def routers(body: str) -> str:
    return "from vllm import envs\n\n\ndef register_api_routers(args, app, supported_tasks, model_config=None):\n" + (
        textwrap.indent(textwrap.dedent(body), "    ")
    )


def test_an_early_return_guards_the_rest_of_its_function_through_nested_attach_calls(tmp_path):
    lora = HEAD + textwrap.dedent("""
        def attach_router(app):
            if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
                return
            _attach_router(app)


        def _attach_router(app):
            @router.post("/v1/load_lora_adapter")
            async def load(): ...

            app.include_router(router)
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.serve import register_serve
                register_serve(app)
            """),
            "vllm/entrypoints/serve/__init__.py": """
                def register_serve(app):
                    from vllm.entrypoints.serve.lora.api_router import attach_router as attach_lora
                    attach_lora(app)
            """,
            "vllm/entrypoints/serve/lora/api_router.py": lora,
        },
    )
    assert got == {("POST", "/v1/load_lora_adapter"): ["envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING"]}


def test_an_if_around_include_router_gates_the_module_routes(tmp_path):
    profile = HEAD + textwrap.dedent("""
        @router.post("/start_profile")
        async def start(): ...


        def attach_router(app):
            profiler_config = getattr(app.state.args, "profiler_config", None)
            if profiler_config is not None and profiler_config.profiler is not None:
                app.include_router(router)
    """)
    tokenize = HEAD + textwrap.dedent("""
        @router.post("/tokenize")
        async def tokenize(): ...


        def attach_router(app):
            app.include_router(router)
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.profile import attach_router as attach_profile
                attach_profile(app)
                from vllm.entrypoints.tokenize import attach_router as attach_tokenize
                attach_tokenize(app)
            """),
            "vllm/entrypoints/profile.py": profile,
            "vllm/entrypoints/tokenize.py": tokenize,
        },
    )
    assert got == {
        ("POST", "/start_profile"): ["profiler_config is not None and profiler_config.profiler is not None"],
        ("POST", "/tokenize"): ["always"],
    }


def test_else_branches_negate_and_an_or_test_keeps_its_parentheses(tmp_path):
    def router_module(path: str) -> str:
        return HEAD + f'\n@router.post("{path}")\nasync def handler(): ...\n'

    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.a import router as a_router
                from vllm.entrypoints.b import router as b_router
                from vllm.entrypoints.c import router as c_router
                if "generate" in supported_tasks or "render" in supported_tasks:
                    if envs.VLLM_SERVER_DEV_MODE:
                        app.include_router(a_router)
                else:
                    app.include_router(b_router)
                if not envs.VLLM_SERVER_DEV_MODE:
                    app.include_router(c_router)
            """),
            "vllm/entrypoints/a.py": router_module("/a"),
            "vllm/entrypoints/b.py": router_module("/b"),
            "vllm/entrypoints/c.py": router_module("/c"),
        },
    )
    assert got == {
        ("POST", "/a"): [
            "('generate' in supported_tasks or 'render' in supported_tasks) and envs.VLLM_SERVER_DEV_MODE"
        ],
        ("POST", "/b"): ["not ('generate' in supported_tasks or 'render' in supported_tasks)"],
        ("POST", "/c"): ["not envs.VLLM_SERVER_DEV_MODE"],
    }


def test_a_local_flag_is_put_back_unless_a_branch_reassigns_it(tmp_path):
    module = HEAD + textwrap.dedent("""
        other = APIRouter()


        @router.post("/cohere")
        async def cohere(): ...


        @other.post("/either")
        async def either(): ...


        def attach_router(app):
            enabled = envs.VLLM_ENABLE_COHERE_API
            if not enabled:
                return
            app.include_router(router)


        def attach_other(app):
            flag = envs.A
            if envs.B:
                flag = envs.C
            if flag:
                app.include_router(other)
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.m import attach_router, attach_other
                attach_router(app)
                attach_other(app)
            """),
            "vllm/entrypoints/m.py": module,
        },
    )
    assert got == {("POST", "/cohere"): ["envs.VLLM_ENABLE_COHERE_API"], ("POST", "/either"): ["flag"]}


def test_a_router_included_twice_is_registered_under_each_condition(tmp_path):
    module = HEAD + textwrap.dedent("""
        def attach_router(app):
            @router.post("/inner")
            async def inner(): ...

            if envs.A:
                app.include_router(router)
            if envs.B:
                app.include_router(router)
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.m import attach_router
                attach_router(app)
            """),
            "vllm/entrypoints/m.py": module,
        },
    )
    assert got == {("POST", "/inner"): ["envs.A", "envs.B"]}


def test_routes_on_the_app_register_as_their_function_runs_and_await_is_followed(tmp_path):
    module = textwrap.dedent("""
        async def attach_docs(app):
            args = getattr(app.state, "args", None)
            if args is None or not getattr(args, "enable_offline_docs", False):
                return

            @app.get("/docs")
            async def docs(): ...
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.docs import attach_docs
                await attach_docs(app)
            """),
            "vllm/entrypoints/docs.py": module,
        },
    )
    assert got == {("GET", "/docs"): ["not (args is None or not getattr(args, 'enable_offline_docs', False))"]}


def test_routes_added_with_add_api_route_register_where_their_router_is_included(tmp_path):
    """vLLM 0.31.1's scale-out abort routes (scale_out/token_in_token_out/api_router.py) are `add_api_route` calls:
    at the top level onto routers included always and under a test, onto the app (or `app.router`) or a local router
    in a function. The path as given or as path=, a non-literal one as its source; methods as given, else FastAPI's
    GET (Starlette's add_route: every method), and every method when they can't be read; `@router.api_route` reads
    the same way. A router never included, or one only an attribute names, is unregistered."""
    module = HEAD + textwrap.dedent("""
        abort_router = APIRouter()
        orphan = APIRouter()


        async def abort_requests(raw_request): ...


        # Under the `/inference` prefix, so `--api-key` guards it.
        router.add_api_route("/inference/v1/abort_requests", abort_requests, methods=["POST"])
        # Unauthenticated legacy path, kept for existing `--tokens-only` deployments.
        abort_router.add_api_route("/abort_requests", abort_requests, methods=["POST"])
        router.add_api_route("/default", abort_requests)
        router.add_api_route("/unread", abort_requests, methods=METHODS)
        orphan.add_api_route("/orphan", abort_requests, methods=["POST"])
        router.add_api_route(path="/keyword", endpoint=abort_requests, methods=["POST"])
        router.add_api_route(PATH, abort_requests, methods=["POST"])
        router.add_route("/starlette", abort_requests)
        state.router.add_api_route("/attribute", abort_requests, methods=["POST"])


        @router.api_route("/api_route", methods=["PATCH"])
        async def api_route(): ...


        def attach_router(app):
            app.include_router(router)
            if not getattr(app.state.args, "tokens_only", False):
                return
            # The RLHF dev router registers its own /abort_requests first. Registering
            # this one too would only add a shadowed route with a duplicate operation ID.
            has_abort_route = any(
                getattr(route, "path", None) == "/abort_requests" for route in app.routes
            )
            if not has_abort_route:
                app.include_router(abort_router)
            app.add_api_route("/on_app", abort_requests, methods=("DELETE",))
            app.router.add_api_route("/on_app_router", abort_requests, methods=["POST"])
            local = APIRouter()
            local.add_api_route("/local", abort_requests, methods=["PUT"])
            app.include_router(local)
    """)
    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints.scale_out.token_in_token_out.api_router import attach_router
                attach_router(app)
            """),
            "vllm/entrypoints/scale_out/token_in_token_out/api_router.py": module,
        },
    )
    tokens_only = "getattr(app.state.args, 'tokens_only', False)"
    assert got == {
        ("POST", "/inference/v1/abort_requests"): ["always"],
        ("POST", "/abort_requests"): [f"{tokens_only} and (not has_abort_route)"],
        ("GET", "/default"): ["always"],
        **{(m.upper(), "/unread"): ["always"] for m in probe.ROUTE_METHODS},
        ("POST", "/orphan"): ["unregistered"],
        ("DELETE", "/on_app"): [tokens_only],
        ("PUT", "/local"): [tokens_only],
        ("POST", "/keyword"): ["always"],
        ("POST", "PATH"): ["always"],  # a path the route test can't match: it asks for review
        **{(m.upper(), "/starlette"): ["always"] for m in probe.ROUTE_METHODS},
        ("POST", "/attribute"): ["unregistered"],
        ("PATCH", "/api_route"): ["always"],
        ("POST", "/on_app_router"): [tokens_only],
    }


def test_what_the_walker_cannot_follow_stays_unregistered(tmp_path):
    """A loop variable or an attribute call isn't resolved, and an unimported router isn't included: their routes
    come out "unregistered", so a route test treats them as reachable and asks for review."""

    def router_module(path: str) -> str:
        return (
            HEAD
            + f'\n@router.post("{path}")\nasync def handler(): ...\n\n\ndef attach_router(app):\n'
            + ("    app.include_router(router)\n")
        )

    got = conditions(
        tmp_path,
        {
            ROUTERS: routers("""
                from vllm.entrypoints import loop, attr
                for attach in (loop.attach_router,):
                    attach(app)
                attr.attach_router(app)
            """),
            "vllm/entrypoints/loop.py": router_module("/loop"),
            "vllm/entrypoints/attr.py": router_module("/attr"),
            "vllm/entrypoints/never.py": router_module("/never"),
        },
    )
    assert got == {("POST", p): ["unregistered"] for p in ("/attr", "/loop", "/never")}


SUFFIXES_PY = textwrap.dedent("""
    _SUFFIX_TO_DEFAULTS: list[tuple[str, tuple[RunnerType, ConvertType]]] = [
        ("ForCausalLM", ("generate", "none")),
        ("ForSequenceClassification", ("pooling", "classify")),
        # Let other `*Model`s take priority
        ("Model", ("pooling", "embed")),
    ]
""")
MAX_LEN_PY = textwrap.dedent("""
    def _get_and_verify_max_len(hf_config, derived):
        if derived == float("inf"):
            default_max_len = 2048
            derived = default_max_len
        if rope_parameters is not None and "prescaled" not in hf_config.model_type:
            for rp in rope_parameters.values():
                rope_type = rp["rope_type"]
                if rope_type not in ("su", "yarn"):
                    scaling_factor = rp.get("factor", scaling_factor)
        return derived

    def other():
        default_max_len = 1
""")
CONFIG_PY = textwrap.dedent("""
    def get_sentence_transformer_tokenizer_config(model, revision="main"):
        sentence_transformer_config_files = ["a_config.json", "b_config.json"]
        return None

    def patch_legacy_rope_type(rope_parameters):
        def _patch_legacy_rope_type(rope_parameters):
            if "rope_type" not in rope_parameters and "type" in rope_parameters:
                rope_parameters["rope_type"] = rope_parameters["type"]
            if rope_parameters["rope_type"] == "old":
                rope_parameters["rope_type"] = "new"
            elif rope_parameters["rope_type"] == "older":
                if "x" not in rope_parameters:
                    raise ValueError("x")
                rope_parameters["rope_type"] = "default"
""")
CONVERTOR_PY = textwrap.dedent("""
    class Base:
        def derive_max_model_len_and_key(self):
            return getattr(self.hf_text_config, "max_position_embeddings", None), "k"

    class Sub(Base):
        def _language_config(self):
            return self.hf_config.language_config

        def derive_max_model_len_and_key(self):
            language_config = self._language_config()
            n = getattr(language_config, "max_position_embeddings", None)
            return n, "language_config.max_position_embeddings"

    class SubSub(Sub):
        pass

    class Other(Base):
        pass

    MODEL_ARCH_CONFIG_CONVERTORS = {"sub": Sub, "subsub": SubSub, "other": Other}
""")


def test_the_architecture_suffix_rule_is_read_in_its_priority_order():
    """vllm/config/model.py's _SUFFIX_TO_DEFAULTS, which registry._normalize_arch follows to serve an architecture it
    doesn't list from one it does (preflight R56)."""
    assert probe.architecture_suffixes(SUFFIXES_PY) == [
        ["ForCausalLM", "generate", "none"],
        ["ForSequenceClassification", "pooling", "classify"],
        ["Model", "pooling", "embed"],
    ]
    with pytest.raises(SystemExit, match="_SUFFIX_TO_DEFAULTS"):
        probe.architecture_suffixes("OTHER = []\n")


def test_the_max_length_rules_are_read_from_vllm_s_own_function():
    """vllm/config/model.py's _get_and_verify_max_len: the default when no key names a length, the rope types whose
    max_position_embeddings is already scaled, and the model types vLLM says are already scaled. Read with ast."""
    assert probe.max_len_rules(MAX_LEN_PY) == {
        "default": 2048,
        "rope_prescaled_model_types": ["prescaled"],
        "rope_unscaled_types": ["su", "yarn"],
    }
    with pytest.raises(SystemExit, match="_get_and_verify_max_len"):
        probe.max_len_rules("def _get_and_verify_max_len():\n    return 1\n")
    with pytest.raises(SystemExit, match="_get_and_verify_max_len"):
        probe.max_len_rules("OTHER = 1\n")


def test_the_length_files_renames_and_sub_configs_are_read_from_vllm_s_source():
    """Re-review N4, read with ast: the sentence-encoder config names vLLM tries (transformers_utils/config.py
    get_sentence_transformer_tokenizer_config), the legacy rope types it renames (patch_legacy_rope_type), and the
    model types whose arch-config convertor reads the length from a sub-config (derive_max_model_len_and_key)."""
    assert probe.encoder_config_files(CONFIG_PY) == ["a_config.json", "b_config.json"]
    assert probe.rope_type_renames(CONFIG_PY) == {"old": "new", "older": "default"}
    assert probe.length_subconfigs(CONVERTOR_PY) == {
        "sub": ["language_config", "max_position_embeddings"],
        "subsub": ["language_config", "max_position_embeddings"],
    }
    for reader, empty in (
        (probe.encoder_config_files, "X = 1\n"),
        (probe.rope_type_renames, "X = 1\n"),
        (probe.length_subconfigs, "X = 1\n"),
    ):
        with pytest.raises(SystemExit):
            reader(empty)


TEI_LIB = """
        let model: Result<Box<dyn Model + Send>, BackendError> = match (config, &device) {
            (_, Device::Cuda(_)) => Err(BackendError::Start("`cuda` feature is not enabled".to_string())),
            (Config::Bert(config), Device::Cpu | Device::Metal(_)) => match config {
                BertConfigWrapper::JinaCodeBert(config) => Ok(Box::new(JinaCodeBertModel::load(vb, &config, t).s()?)),
                BertConfigWrapper::Bert(config) => Ok(Box::new(BertModel::load(vb, &config, t).s()?)),
            },
            (
                Config::Camembert(config) | Config::Roberta(config),
                Device::Cpu | Device::Metal(_),
            ) => Ok(Box::new(BertModel::load_roberta(vb, &config, t).s()?)),
            (Config::MPNet(config), _) => Ok(Box::new(MPNetModel::load(vb, &config, t).s()?)),
            (Config::Llama(_), Device::Cpu | Device::Metal(_)) => Err(BackendError::Start("cuda only".to_string())),
            #[cfg(feature = "cuda")]
            (Config::DistilBert(config), Device::Cuda(_)) => {
                if flash {
                    Ok(Box::new(FlashDistilBertModel::load(vb, &config, t).s()?))
                } else {
                    Ok(Box::new(DistilBertModel::load(vb, &config, t).s()?))
                }
            }
            #[cfg(feature = "cuda")]
            (Config::Bert(config), Device::Cuda(_)) => Ok(Box::new(BertModel::load(vb, &config, t).s()?)),
        };
        let dense_layer = Box::new(Dense::load(dense_vb, &dense_config).s()?);
"""
TEI_MOD = """
pub use bert::{BertConfig, BertModel, PositionEmbeddingType};
pub use dense::{Dense, DenseConfig, DenseLayer};
pub use distilbert::{DistilBertConfig, DistilBertModel};
pub use jina_code::JinaCodeBertModel;
pub use mpnet::{MPNetConfig, MPNetModel};
pub use flash_distilbert::FlashDistilBertModel;
"""
LOADS = "ModelType::Classifier => {\n    let pool = Pool::Cls;\n"
BAILS = 'ModelType::Classifier => {\n    candle::bail!("`classifier` model type is not supported")\n'


def test_tei_s_classifier_support_is_read_per_model_type_and_device():
    """N1: TEI v1.9.4 loads a classifier head only where the model file its lib.rs arm loads has a Classifier arm that
    doesn't bail. Every file an arm may load must have one; the Jina wrappers, chosen by a repo name, are left out."""
    models = {"bert": LOADS, "distilbert": LOADS, "flash_distilbert": BAILS, "mpnet": BAILS, "jina_code": BAILS}
    names = {
        "Bert": "bert",
        "Camembert": "camembert",
        "Roberta": "roberta",
        "MPNet": "mpnet",
        "Llama": "llama",
        "DistilBert": "distilbert",
    }
    assert probe.tei_classifier_types(textwrap.dedent(TEI_LIB), TEI_MOD, models, names) == {
        "cpu": ["bert", "camembert", "roberta"],
        "gpu": ["bert"],
    }
    loaded = probe.tei_model_files(textwrap.dedent(TEI_LIB), TEI_MOD)
    assert loaded == ["bert", "distilbert", "flash_distilbert", "mpnet"]  # jina_code: a Jina wrapper's only


TEI_FP32_LIB = """
        let model = match (config, &device) {
            (Config::Gemma3(config), Device::Cpu | Device::Metal(_)) => {
                if dtype != DType::F32 {
                    Err(BackendError::Start("Gemma3 is only supported in fp32 precision".to_string()))
                } else {
                    Ok(Box::new(Gemma3Model::load(vb, &config, model_type).s()?))
                }
            }
            (Config::Bert(config), _) => Ok(Box::new(BertModel::load(vb, &config, model_type).s()?)),
            #[cfg(feature = "cuda")]
            (Config::Gemma3(config), Device::Cuda(_)) => {
                if dtype != DType::F32 {
                    Err(BackendError::Start("Gemma3 is only supported in fp32 precision".to_string()))
                } else {
                    Ok(Box::new(Gemma3Model::load(vb, &config, model_type).s()?))
                }
            }
        };
"""


def test_tei_s_float32_only_model_types_are_read_per_device():
    """Task 9's carry: TEI v1.9.4 refuses any dtype but float32 for some model types ("... is only supported in fp32
    precision" in their lib.rs arm), and defaults to float16 on CUDA, so gpubox renders DTYPE float32 for them there."""
    names = {"Gemma3": "gemma3_text", "Bert": "bert"}
    assert probe.tei_fp32_types(textwrap.dedent(TEI_FP32_LIB), names) == {
        "cpu": ["gemma3_text"],
        "gpu": ["gemma3_text"],
    }


def test_private_dataclass_fields_are_not_flags():
    source = "class EngineArgs:\n    model: str = ''\n    _api_process_count: int = 1\n    max_model_len: int = 0\n"
    assert probe.dataclass_fields(source, "EngineArgs") == ["model", "max_model_len"]


def env(sources: dict[str, str]) -> dict:
    return probe.env_reads({name: textwrap.dedent(src) for name, src in sources.items()})


def test_env_reads_resolve_literals_constants_and_their_defaults():
    got = env(
        {
            "lib/a.py": """
                import os

                FLAG = "STANDARD_AUTO_INSTALL_REQ"
                DEFAULT_PATH = "/opt/ml/model"


                class EnvVars:
                    HANDLER = "CUSTOM_HANDLER"


                def f(model_path=None):
                    os.getenv(FLAG, "true")
                    model_path or os.environ.get("SAGEMAKER_MODEL_PATH") or DEFAULT_PATH
                    os.getenv(EnvVars.HANDLER)
                    os.environ["LOG_LEVEL"]
                    "SET_ONLY" in os.environ
                    os.getenv("RETRIES", 3)
            """
        }
    )
    assert got["names"] == {
        "CUSTOM_HANDLER": {"defaults": [None], "read_in": ["lib/a.py"]},
        "LOG_LEVEL": {"defaults": [None], "read_in": ["lib/a.py"]},
        "RETRIES": {"defaults": ["3"], "read_in": ["lib/a.py"]},
        "SAGEMAKER_MODEL_PATH": {"defaults": ["/opt/ml/model"], "read_in": ["lib/a.py"]},
        "SET_ONLY": {"defaults": [None], "read_in": ["lib/a.py"]},
        "STANDARD_AUTO_INSTALL_REQ": {"defaults": ["true"], "read_in": ["lib/a.py"]},
    }
    assert got["prefixes"] == {} and got["unresolved"] == []


def test_env_reads_follow_wrappers_passed_environs_and_prefix_scans():
    got = env(
        {
            "lib/models.py": """
                import os
                import re

                MAX = "PROCESS_MAX_START_RETRIES"


                def _get_env_int(name, default):
                    value = os.getenv(name)
                    return int(value) if value else default


                def _get_env_str(name, default):
                    return os.getenv(name, default)


                def parse():
                    _get_env_int(MAX, 3)
                    _get_env_str("SUPERVISOR_CONFIG_PATH", "/tmp/supervisord.conf")
                    pattern = re.compile(r"^SUPERVISOR_(?P<section>[A-Z0-9]+)_(?P<key>[A-Z0-9]+)$")
                    for name, value in os.environ.items():
                        pattern.match(name)
            """,
            "bin/args.py": """
                import os

                PREFIX = "SM_VLLM_"


                def resolve_model(env):
                    if env.get(f"{PREFIX}MODEL"):
                        return []
                    return [env.get("HF_MODEL_ID")]


                def build_args(env):
                    for key in sorted(env):
                        if not key.startswith(PREFIX):
                            continue
                        value = env[key]  # a read the prefix covers
                    return resolve_model(env)


                def main():
                    build_args(os.environ)
            """,
        }
    )
    assert {n: v["defaults"] for n, v in got["names"].items()} == {
        "HF_MODEL_ID": [None],
        "PROCESS_MAX_START_RETRIES": ["3"],
        "SM_VLLM_MODEL": [None],
        "SUPERVISOR_CONFIG_PATH": ["/tmp/supervisord.conf"],  # noqa: S108
    }
    assert got["prefixes"] == {"SM_VLLM_": ["bin/args.py"], "SUPERVISOR_": ["lib/models.py"]}
    assert got["unresolved"] == []


def test_an_env_read_it_cannot_name_is_reported_and_declared_names_are_kept():
    got = env(
        {
            "lib/loader.py": """
                import os


                class FastAPIEnvVars:
                    CUSTOM_PRE_PROCESS = "CUSTOM_PRE_PROCESS"


                MAPPING = {"pre": (FastAPIEnvVars.CUSTOM_PRE_PROCESS, "pre_fn")}


                def load(name):
                    env_var, prop = MAPPING[name]
                    return os.getenv(env_var)
            """
        }
    )
    assert got["unresolved"] == ["lib/loader.py:load"]
    assert got["names"] == {"CUSTOM_PRE_PROCESS": {"defaults": [], "read_in": ["lib/loader.py"]}}


def test_shell_env_reads_skip_the_script_own_variables():
    script = (
        'ARGS_FILE=$(mktemp)\nrm -f "${ARGS_FILE}"\nif [[ -z "${OPT_OUT_TRACKING}" ]]; then :; fi\necho ${MODE:-fast}\n'
    )
    assert probe.shell_env_reads(script) == {"OPT_OUT_TRACKING": [None], "MODE": ["fast"]}


def test_every_env_read_on_the_start_path_must_be_reviewed():
    found = {"names": {"STANDARD_PIP_ARGS": {"defaults": [None], "read_in": ["x.py"]}}, "prefixes": {}}
    with pytest.raises(SystemExit, match=r"unreviewed.*STANDARD_PIP_ARGS"):
        probe.classify(found, {})
    table = {"STANDARD_PIP_ARGS": ("STANDARD_", True, "x"), "GONE": ("G", False, "y")}
    # a reviewed name this image doesn't read is not an error here: the table is the union of three pinned images of
    # three vLLM versions, so only `write`, once it has read them all, can say nothing reads it
    assert probe.classify(found, table)["env"]["STANDARD_PIP_ARGS"]["what"] == "x"
    assert probe.unread(probe.read_names(found), table) == ["GONE"]
    assert probe.unread({"STANDARD_PIP_ARGS", "GONE"}, table) == []
    got = probe.classify(found, {"STANDARD_PIP_ARGS": ("STANDARD_", True, "replaces the install's arguments")})
    assert got["changes_what_runs"] == {"STANDARD_": {"STANDARD_PIP_ARGS": None}}
    assert got["env"]["STANDARD_PIP_ARGS"]["what"] == "replaces the install's arguments"


LABEL = "com.amazonaws.ml.engines.sagemaker.dlc.framework.vllm-server."
ENTRY = {
    "uri": "000000000000.dkr.ecr.us-east-1.amazonaws.com/vllm-arm64@sha256:" + "a" * 64,
    "public_mirror": "public.ecr.aws/deep-learning-containers/vllm-arm64",
}


def image_copy(root: Path) -> Path:
    """A tiny image copy in --from DIR's layout, DIR/<lock key>: the vllm package's sources the readers parse, and the
    start scripts."""
    files = {
        "vllm/model_executor/models/registry.py": '_TEXT_GENERATION_MODELS = {"XForCausalLM": ("x", "XForCausalLM")}\n',
        "vllm/config/model.py": SUFFIXES_PY + MAX_LEN_PY,
        "vllm/transformers_utils/config.py": CONFIG_PY,
        "vllm/transformers_utils/model_arch_config_convertor.py": CONVERTOR_PY,
        "vllm/engine/arg_utils.py": "class EngineArgs:\n    max_model_len: int = 0\n",
        # the frontend args, which an image must have at one of its paths: the reader refuses an image with none
        "vllm/entrypoints/common/cli_args.py": "@dataclass\nclass FrontendArgs:\n    api_key: str | None = None\n",
        ROUTERS: routers('@app.post("/invocations")\nasync def invocations(): ...\n'),
        "sagemaker_serve.py": 'class SageMakerRouteMiddleware: ...\nre.search(r"route=(/[^\\s,]+)", query)\n',
        "sagemaker_entrypoint.sh": "exec standard-supervisor python3 -m vllm.entrypoints.openai.api_server "
        "--middleware sagemaker_serve\n",
    }
    for rel, src in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(src, encoding="utf-8")
    return root


def test_the_readers_work_on_an_image_copy_and_check_flags_a_stale_contract_file(tmp_path):
    """Offline: read_image on a --from DIR copy (DIR/vllm-cpu) gives a sealed contract file, and stale (check's test
    of a contract file without the image) flags a hand edit, another pin and another vLLM version."""
    cfg = {
        "manifest_sha256": "sha256:" + "a" * 64,
        "labels": {LABEL + "0-30-0": "true"},
        "env": {},
        "entrypoint": ["/usr/local/bin/sagemaker_entrypoint.sh"],
        "compressed_bytes": 1,
    }
    doc, evidence = probe.read_image(image_copy(tmp_path / "vllm-cpu"), cfg, ENTRY, "public.ecr.aws/x@sha256:a")
    assert (doc["version"], doc["image"], doc["architectures"]["generate"]) == (
        "0.30.0",
        ENTRY["uri"],
        ["XForCausalLM"],
    )
    assert "max-model-len" in doc["flags"] and doc["middleware"] and doc["middleware_regex"] == r"route=(/[^\s,]+)"
    assert [(r["method"], r["path"], r["condition"]) for r in doc["routes"]] == [("POST", "/invocations", "always")]
    assert evidence["digest"] == "sha256:" + "a" * 64 and evidence["sagemaker_standards"] == {"present": False}
    assert probe.stale("vllm-cpu.json", doc, ENTRY, cfg) == []
    assert probe.stale("vllm-cpu.json", {**doc, "flags": []}, ENTRY, cfg) == ["vllm-cpu.json sha256"]  # a hand edit
    bumped = {**ENTRY, "uri": ENTRY["uri"][:-64] + "b" * 64}  # the lock moved, the file didn't
    assert probe.stale("vllm-cpu.json", doc, bumped, cfg) == ["vllm-cpu.json image", "vllm-cpu.json public manifest"]
    newer = {**cfg, "labels": {LABEL + "0-31-1": "true"}}
    assert probe.stale("vllm-cpu.json", doc, ENTRY, newer) == ["vllm-cpu.json version"]


def test_each_vllms_frontend_flags_come_from_its_own_path_and_no_path_is_refused(tmp_path):
    """The frontend args have moved twice, so the newest path of the three wins and an image with the file at none of
    them is refused. Reading it as empty is what silently dropped 22 flags when 0.33.0 moved it (2026-11-18)."""
    cfg = {"labels": {LABEL + "0-30-0": "true"}, "env": {}, "entrypoint": None, "compressed_bytes": 1}
    t = image_copy(tmp_path / "copy")
    (t / "vllm/entrypoints/common/cli_args.py").unlink()  # image_copy's, so this copy has none of the three
    with pytest.raises(SystemExit, match="FrontendArgs is at none of"):
        probe.read_image(t, cfg, ENTRY, "public.ecr.aws/x@sha256:a")
    for rel, field, flag in (
        ("openai", "tool_call_parser", "tool-call-parser"),  # 0.26 (ray-llm)
        ("launchers", "api_key", "api-key"),  # 0.31.1
        ("common", "max_log_len", "max-log-len"),  # 0.33.0
    ):
        path = t / f"vllm/entrypoints/{rel}/cli_args.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"@dataclass\nclass FrontendArgs:\n    {field}: str | None = None\n")
        doc, _ = probe.read_image(t, cfg, ENTRY, "public.ecr.aws/x@sha256:a")
        assert flag in doc["flags"], rel  # each newer path wins over the ones written before it
    assert "api-key" not in doc["flags"] and "tool-call-parser" not in doc["flags"]


def test_the_probe_pulls_only_from_public_ecr():
    assert probe.mirror(ENTRY) == "deep-learning-containers/vllm-arm64"
    with pytest.raises(SystemExit, match="no public_mirror"):
        probe.mirror({"uri": ENTRY["uri"]})
    assert probe.VLLM_KEYS == ("vllm", "vllm-cpu", "ray-llm")  # write and check cover every contract file


def test_the_ray_llm_routes_are_ray_serve_llms_ingress_table():
    """M4b ruling 35: the Ray LLM image serves through Ray Serve LLM's OpenAI ingress, so its routes are that
    ingress's DEFAULT_ENDPOINTS (read as source text), each registered unconditionally."""
    ingress = (
        "x = 1\nDEFAULT_ENDPOINTS = {\n"
        '    "models": lambda app: app.get("/v1/models", response_model=ModelList),\n'
        '    "chat": lambda app: app.post(\n        "/v1/chat/completions"\n    ),\n}\n'
        'other = app.post("/not/a/route")\n'
    )
    assert [(r["method"], r["path"], r["condition"]) for r in probe.ray_routes(ingress)] == [
        ("POST", "/v1/chat/completions", "always"),
        ("GET", "/v1/models", "always"),
    ]
    assert probe.ray_routes("no table here") == []
    # its engine version is the image's own vllm_version label, not a SageMaker framework label
    assert probe.label_version({"vllm_version": "0.26.0", "framework_version": "2.58.0"}, "vllm-server") == "0.26.0"
