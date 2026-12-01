"""Contracts and their error envelopes (study 4.1 and 6.2), pure."""

import json

import pytest

from gpubox.serve_runtime.contract import Contract, RouteSpec, accepts
from gpubox.serve_runtime.errors import ContractError, envelope, family_of

CHAT = RouteSpec("/v1/chat/completions", "openai", "openai.chat", ("application/json",), stream=True)
EMBED = RouteSpec("/embed", "tei", "tei.embed", ("application/json",), limits={"max_client_batch_size": 32})
OPENAI_EMBED = RouteSpec("/v1/embeddings", "openai", "openai.embeddings", ("application/json",), proxy_only=True)


def test_a_contract_round_trips_and_finds_routes_exactly():
    c = Contract("chat", "vllm", (CHAT,), models=("dep-1a2b3c", "org/m"))
    again = Contract.from_dict(c.to_dict())
    assert again == c and again.primary == CHAT and again.paths() == ["/v1/chat/completions"]
    assert c.route("/v1/chat/completions") == CHAT
    assert c.route("/v1/chat/completions/") is None and c.route("/V1/chat/completions") is None


def test_a_contract_survives_json_and_a_file(tmp_path):
    """The plan doc and app/contract.json carry it as JSON: tuples become lists and come back as tuples."""
    c = Contract("embeddings", "tei", (EMBED, OPENAI_EMBED), models=("dep-1a2b3c",))
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c.to_dict()), encoding="utf-8")
    again = Contract.load(path)
    proxied = again.route("/v1/embeddings")
    assert again == c and proxied is not None and proxied.proxy_only and not again.primary.proxy_only
    assert json.loads(path.read_text(encoding="utf-8"))["routes"][0]["media"] == ["application/json"]


def test_an_older_contract_without_the_newer_fields_still_loads():
    old = {
        "task": "custom",
        "engine": "ray",
        "routes": [{"path": "/predict", "family": "raw", "shape": "raw", "media": ["*"]}],
    }
    c = Contract.from_dict(old)
    assert c.models == () and c.v == 1 and c.primary.accept == "application/json" and not c.primary.proxy_only


@pytest.mark.parametrize(
    "media,ctype,ok",
    [
        (("application/json",), "application/json; charset=utf-8", True),
        (("application/json",), "text/plain", False),
        (("image/png", "image/jpeg"), "IMAGE/PNG", True),
        (("*",), "application/x-anything", True),
        (("multipart/form-data",), "multipart/form-data; boundary=x", True),
        (("application/json",), "", True),  # no type: the [invoke] default, JSON
        (("application/json",), "application/vnd.api+json", True),  # a +json type is JSON
        (("image/png",), "application/vnd.api+json", False),
    ],
)
def test_accepts_compares_the_media_type_only(media, ctype, ok):
    assert accepts(RouteSpec("/x", "raw", "raw", media), ctype) is ok


def test_a_json_route_takes_exactly_the_bodies_the_proxy_checks_as_json():
    """Final review PU-3: one rule for which bodies are JSON. A JSON route takes a +json type only under application/,
    as gpubox.invoke.is_json (the proxy's pre-AWS checks) reads them, so no body skips those checks by its type."""
    from gpubox.invoke import is_json

    spec = RouteSpec("/x", "raw", "raw", ("application/json",))
    for ctype in (
        "application/json",
        "application/vnd.x+json",
        "text/plain+json",
        "image/x+json",
        "application/xjson",
        "application/+json",
        "APPLICATION/A.B-C+JSON; charset=utf-8",
    ):
        assert accepts(spec, ctype) is is_json(ctype), ctype
    assert not accepts(spec, "text/plain+json")


def test_envelopes_follow_the_route_family():
    assert envelope("openai", 404, "unknown-route", "no such route") == {
        "error": {"message": "no such route", "type": "invalid_request_error", "param": None, "code": "unknown-route"}
    }
    assert envelope("openai", 503, "loading", "still loading")["error"]["type"] == "server_error"
    assert envelope("rerank", 401, "bad-key", "no")["error"]["type"] == "authentication_error"
    assert envelope("tei", 413, "body-too-large", "too big") == {"error": "too big", "error_type": "body-too-large"}
    assert family_of("/v1/embeddings") == "openai" and family_of("/v2/rerank") == "rerank"
    assert family_of("/v1/rerank") == "rerank" and family_of("/pipeline/fill-mask") == "tei"
    assert family_of("/predict") == "tei"
    e = ContractError(400, "invalid-request", "bad", param="/inputs")
    assert e.body("openai")["error"]["param"] == "/inputs" and e.body("hf") == {
        "error": "bad",
        "error_type": "invalid-request",
    }
    assert str(e) == "bad" and e.headers == {}


def test_a_request_id_rides_in_either_family_and_an_error_keeps_its_headers():
    assert envelope("openai", 502, "engine-error", "x", request_id="r-1")["error"]["request_id"] == "r-1"
    assert envelope("tei", 502, "engine-error", "x", request_id="r-1")["request_id"] == "r-1"
    assert "request_id" not in envelope("tei", 502, "engine-error", "x")
    # RT-8: the runtime answers no "loading" (it loads in the replica's constructor), so it has no Retry-After table
    e = ContractError(504, "timeout", "waited", headers={"retry-after": "1"})
    assert e.headers == {"retry-after": "1"} and e.status == 504 and e.code == "timeout"


def test_the_runtime_imports_only_what_a_ray_app_has(tmp_path):
    """serve_runtime is copied into Ray apps as app/gpubox_serve/ (its __init__): relative imports, the standard
    library, jsonschema (with referencing, its own dependency) and starlette, and for media and the model thread
    numpy, Pillow, soundfile, scipy and torch, never gpubox itself. Each is in both pinned Ray images (their freezes in
    the lock). The copy imports in a fresh interpreter that can load only the standard library and the first three
    (with what they require): the media libraries and torch load on use only (N1), so an own-code app without them
    still imports the runtime, and no app pays for torch's import when a module loads."""
    import subprocess
    import sys
    from importlib.metadata import distribution, packages_distributions

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    from gpubox.engines import images
    from gpubox.ship import vendor
    from gpubox.templates.render import RUNTIME_DIR, runtime_tree

    always = {"jsonschema": "jsonschema", "referencing": "referencing", "starlette": "starlette"}
    on_use = {
        "numpy": "numpy",
        "PIL": "pillow",
        "soundfile": "soundfile",
        "scipy": "scipy",
        "torch": "torch",
        "opentelemetry": "opentelemetry-api",
    }
    for image in ("cpu", "cuda"):  # the pinned image's freeze, so a bump checks the new image
        frozen = vendor.engine_freeze(images.engine(f"ray-{image}")).text.splitlines()
        assert {*always.values(), *on_use.values()} <= {line.split("==", 1)[0].lower() for line in frozen}, image

    dists, todo = set(), list(always.values())
    while todo:  # always's distributions and what they require (no extras: an optional import may fail)
        name = canonicalize_name(todo.pop())
        if name not in dists:
            dists.add(name)
            reqs = [Requirement(r) for r in distribution(name).requires or ()]
            todo += [r.name for r in reqs if r.marker is None or r.marker.evaluate({"extra": ""})]
    allowed = {top for top, of in packages_distributions().items() if dists & {canonicalize_name(d) for d in of}}
    for rel, data in runtime_tree().items():  # the copy as init writes it, away from gpubox
        (tmp_path / RUNTIME_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / RUNTIME_DIR / rel).write_bytes(data)
    modules = sorted(p.stem for p in (tmp_path / RUNTIME_DIR).glob("*.py"))
    probe = f"""
import importlib, sys
class Only:  # a finder ahead of the rest: any other top-level module isn't there, as in a Ray image without it
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top not in sys.stdlib_module_names and top not in {sorted(allowed | {RUNTIME_DIR})!r}:
            raise ModuleNotFoundError(f"no module named {{name!r}}", name=name)
sys.meta_path.insert(0, Only())
sys.path.insert(0, {str(tmp_path)!r})
for m in {modules!r}:
    importlib.import_module({RUNTIME_DIR!r} + "." + m)
"""
    run = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
