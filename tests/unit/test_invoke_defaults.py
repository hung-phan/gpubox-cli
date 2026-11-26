"""How to call an app, for `gpubox invoke`, the deployment page, its script panel and the deploy's smoke request: from
`[invoke]` in gpubox.toml, with an app's own playground.json filling what `[invoke]` leaves out (deployment spec 2.7
and 6.4). Nothing here depends on a model: an app without either gets the generic defaults."""

import base64
import json
import os

import pytest

from gpubox.card import lines as card_text, view as card_view
from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY
from gpubox.invoke.defaults import GENERIC, GENERIC_SMOKE, Defaults, for_app, smoke_request
from tests.harness.helpers import ASCII_CONTROLS, PLANTS, SLOW_VIEW, printable, sample_doc

DEP = "my-app-0a1b2c"
TOML = f"""v = 1
deployment = "{DEP}"
app = "my-app"
model = "org/name"
revision = "main"
task = "text-generation"
target = "sagemaker"
"""
INVOKE = """
[invoke]
content_type = "application/json"
accept = "application/json"
custom_attributes = "route=/predict"
example = "examples/request.json"
"""
VIEW = {
    "v": 1,
    "route": "/predict",
    "input_schema": {"type": "object", "required": ["text"]},
    "output": {"type": "json"},
    "examples": [{"text": "Ada"}],
}


def app(tmp_path, toml=TOML, *, view=None, example: bytes | None = b'{"inputs": "Hello"}'):
    (tmp_path / "gpubox.toml").write_text(toml)
    if view is not None:
        (tmp_path / "playground.json").write_text(json.dumps(view))
    if example is not None:
        (tmp_path / "examples").mkdir(exist_ok=True)
        (tmp_path / "examples" / "request.json").write_bytes(example)
    return tmp_path


def test_without_an_app_dir_the_defaults_are_generic(tmp_path):
    assert for_app(None) == for_app(tmp_path / "gone") == GENERIC
    assert Defaults(content_type="application/json") == GENERIC
    assert (GENERIC.accept, GENERIC.custom_attributes, GENERIC.example, GENERIC.input_schema, GENERIC.task) == (
        None,
        None,
        None,
        None,
        "",
    )


def test_invoke_gives_every_default(tmp_path):
    d = for_app(app(tmp_path, TOML + INVOKE))
    assert d == Defaults(
        content_type="application/json",
        accept="application/json",
        custom_attributes="route=/predict",
        example=b'{"inputs": "Hello"}',
        task="text-generation",
    )


def test_an_apps_own_playground_json_fills_what_invoke_leaves_out(tmp_path):
    d = for_app(app(tmp_path, view=VIEW, example=None))
    assert (d.custom_attributes, d.example, d.input_schema, d.output) == (
        "route=/predict",
        b'{"text": "Ada"}',
        VIEW["input_schema"],
        "json",
    )
    both = TOML + '\n[invoke]\ncustom_attributes = ""\nexample = "examples/request.json"\n'
    d = for_app(app(tmp_path, both, view=VIEW))
    assert (d.custom_attributes, d.example) == ("", b'{"inputs": "Hello"}')  # [invoke] wins; "" sends none
    assert d.input_schema == VIEW["input_schema"]  # only playground.json has a schema


def test_an_app_dir_without_gpubox_toml_still_reads_its_view(tmp_path):
    (tmp_path / "playground.json").write_text(json.dumps(VIEW))
    assert for_app(tmp_path).custom_attributes == "route=/predict"


@pytest.mark.parametrize(
    "view",
    [{"v": 1, "route": "predict"}, {"v": 2}, {"v": 1, "examples": {"a": 1}}, {"v": 1, "input_schema": [1]}],
)
def test_a_malformed_view_is_bad_config(tmp_path, view):
    with pytest.raises(GpuboxError) as e:
        for_app(app(tmp_path, view=view))
    assert e.value.code == "bad-config" and "playground.json" in e.value.cause


def test_an_example_must_be_a_regular_file_of_the_app_under_the_cap(tmp_path):
    d = app(tmp_path, TOML + INVOKE, example=None)
    with pytest.raises(GpuboxError, match="isn't a file") as e:
        for_app(d)
    assert e.value.code == "bad-config"
    (d / "examples").mkdir()
    secret = tmp_path.parent / f"{tmp_path.name}-secret"
    secret.write_text("aws_secret_access_key = x")
    (d / "examples" / "request.json").symlink_to(secret)
    with pytest.raises(GpuboxError, match="symlink"):
        for_app(d)
    (d / "examples" / "request.json").unlink()
    os.link(secret, d / "examples" / "request.json")
    with pytest.raises(GpuboxError, match="hard link"):
        for_app(d)
    (d / "examples" / "request.json").unlink()
    (d / "examples").rmdir()
    (d / "examples").symlink_to(tmp_path.parent)  # a linked directory on the way
    with pytest.raises(GpuboxError, match="symlink"):
        for_app(d)
    (d / "examples").unlink()
    (d / "examples").mkdir()
    with (d / "examples" / "request.json").open("wb") as fh:  # sparse: refused from its size, never written or read
        fh.truncate(MAX_BODY + 1)
    with pytest.raises(GpuboxError, match=str(MAX_BODY)):
        for_app(d)


def test_the_smoke_request_is_the_default_call():
    d = Defaults(
        content_type="application/json", accept="application/json", custom_attributes="route=/predict", example=b"{}"
    )
    assert smoke_request(d) == {
        "content_type": "application/json",
        "accept": "application/json",
        "custom_attributes": "route=/predict",
        "body_base64": base64.b64encode(b"{}").decode(),
    }
    assert {"content_type": "application/json", "body_base64": base64.b64encode(b"{}").decode()} == GENERIC_SMOKE
    png = smoke_request(Defaults(content_type="image/png", custom_attributes=""))
    assert png == {"content_type": "image/png", "body_base64": ""}  # no example, not JSON: an empty body, no attrs


def test_a_lenient_read_falls_back_and_says_why_and_a_strict_one_refuses(tmp_path):
    """M5: invoke and the page call what is deployed, so a gpubox.toml mid-edit (or an example it names that is gone)
    doesn't block them: they use the app's playground.json, else the generic defaults, with a warning. Plan's read
    stays strict: its smoke request is hashed."""
    d = app(tmp_path, view=VIEW)
    (d / "gpubox.toml").write_text("v = [broken\n")
    with pytest.raises(GpuboxError) as e:
        for_app(d)
    assert e.value.code == "bad-config"
    got = for_app(d, lenient=True)
    assert (got.custom_attributes, got.example, got.input_schema, got.task) == (
        "route=/predict",
        b'{"text": "Ada"}',
        VIEW["input_schema"],
        "",
    )
    assert str(d / "gpubox.toml") in (got.warning or "") and "[invoke] defaults aren't used" in (got.warning or "")
    (tmp_path / "gone").mkdir()
    (tmp_path / "fine").mkdir()
    gone = app(tmp_path / "gone", TOML + INVOKE)
    (gone / "examples" / "request.json").unlink()
    with pytest.raises(GpuboxError):
        for_app(gone)
    got = for_app(gone, lenient=True)
    assert (got.content_type, got.custom_attributes, got.example) == ("application/json", "route=/predict", None)
    assert "isn't a file" in (got.warning or "") and "default request body" in (got.warning or "")
    assert for_app(app(tmp_path / "fine", TOML + INVOKE), lenient=True).warning is None


def _ids(chars) -> list[str]:
    return [f"0x{ord(c):02x}" for c in chars]


@pytest.mark.parametrize("plant", [*PLANTS.values(), *ASCII_CONTROLS], ids=[*PLANTS, *_ids(ASCII_CONTROLS)])
def test_a_route_outside_printable_ascii_is_refused_before_any_plan(tmp_path, plant):
    """C1: the project writes playground.json, and its route becomes the smoke request's CustomAttributes, which the
    consent card prints. Only printable ASCII passes the route grammar (every ASCII control, DEL included, is refused),
    strictly and leniently alike, and the refusal shows the path and the value escaped."""
    d = app(tmp_path, view={"v": 1, "route": f"/predict{plant}", "examples": [{"text": "Ada"}]}, example=None)
    for lenient in (False, True):
        with pytest.raises(GpuboxError) as e:
            for_app(d, lenient=lenient)
        assert (e.value.code, e.value.cls) == ("bad-config", "preflight") and "playground.json" in e.value.cause
        assert printable(e.value.cause, newlines=False) and printable(e.value.fix, newlines=False), e.value.cause


def test_a_route_over_the_header_cap_is_refused_before_any_plan(tmp_path):
    """C1: the smoke's headers are checked as gpubox invoke checks them (check_headers) before any plan holds them:
    `route=<route>` must fit InvokeEndpoint's 1024 characters. The route grammar is stricter (merge of main into
    task-endpoints): a route is at most PATH_MAX (256) characters, so a longer one is refused at playground.json before
    the header check, its refusal naming the cap and repeating only the route's start; the header check still refuses
    what gets past the files' own checks."""
    from gpubox.invoke.defaults import _check_headers
    from gpubox.serve_runtime.routes import PATH_MAX, SHOWN_MAX

    d = app(tmp_path, view={"v": 1, "route": "/" + "r" * 1100}, example=None)
    with pytest.raises(GpuboxError) as e:
        for_app(d)
    assert e.value.code == "bad-config" and "playground.json" in e.value.cause and str(PATH_MAX) in e.value.cause
    assert "r" * (SHOWN_MAX - 1) in e.value.cause and "r" * SHOWN_MAX not in e.value.cause  # "/" and 63 r's shown
    assert for_app(app(tmp_path, view={"v": 1, "route": "/" + "r" * (PATH_MAX - 1)}, example=None)).custom_attributes
    with pytest.raises(GpuboxError) as e:
        for_app(app(tmp_path, view={"v": 1, "route": "/" + "r" * PATH_MAX}, example=None))
    assert e.value.code == "bad-config" and "playground.json" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        _check_headers(tmp_path / "playground.json", "application/json", "route=/" + "r" * 1100, None)
    assert e.value.code == "bad-config" and "playground.json" in e.value.cause and "1024" in e.value.cause


def _toml(**invoke: str) -> str:
    return TOML + "\n[invoke]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in invoke.items())


@pytest.mark.parametrize("plant", PLANTS.values(), ids=PLANTS)
def test_whatever_the_project_plants_the_smoke_line_and_the_card_print_only_printable_ascii(tmp_path, plant):
    """C1: a plant in any [invoke] field, any playground.json field or an example's name either stops the plan
    (bad-config, its cause and fix escaped) or never reaches the card: the smoke line and the card gpubox approve
    prints are printable ASCII only."""
    example = f"examples/req{plant}.json"
    cases = {
        "route": (TOML, {"v": 1, "route": f"/predict{plant}"}, None),
        "content_type": (_toml(content_type=f"application/json{plant}"), None, None),
        "accept": (_toml(accept=f"application/json{plant}"), None, None),
        "custom_attributes": (_toml(custom_attributes=f"route=/predict{plant}"), None, None),
        "example name": (_toml(example=example), None, example),
        "a missing example": (_toml(example=example), None, None),
        "template and view": (TOML, {"v": 1, "template": plant, "view": plant, "route": "/predict"}, None),
        "examples": (TOML, {"v": 1, "examples": [{f"te{plant}xt": f"A{plant}da"}, plant]}, None),
        "input_schema": (TOML, {"v": 1, "input_schema": {"title": plant, "properties": {plant: {}}}}, None),
        "output": (TOML, {"v": 1, "output": {"type": plant}}, None),
    }
    for n, (where, (toml, view, example_file)) in enumerate(cases.items()):
        (tmp_path / str(n)).mkdir()
        d = app(tmp_path / str(n), toml, view=view, example=None)
        if example_file:
            (d / "examples").mkdir()
            (d / example_file).write_bytes(b'{"text": "Ada"}')
        try:
            smoke = smoke_request(for_app(d))
        except GpuboxError as e:
            assert e.code == "bad-config", where
            assert printable(e.cause, newlines=False) and printable(e.fix, newlines=False), (where, e.cause)
            continue
        line = card_text.smoke_line({"command": "deploy", "smoke": smoke})
        assert line is not None and printable(line, newlines=False), (where, line)
        doc = sample_doc(smoke=smoke)
        lines, recap = card_view.card_lines(doc, None)
        assert all(printable(x, newlines=False) for x in [*lines, recap]), where


def test_a_project_written_input_schema_is_never_run_at_plan_time(tmp_path):
    """I1: the project writes playground.json's input_schema and its examples. The smoke needs only the example's
    bytes, so plan time (gpubox plan and deploy, the approval's re-render, the deployment page's defaults) never
    evaluates the project's schema: not a backtracking pattern or patternProperties (the example here fails both, so
    being accepted shows neither ran), and not the metaschema check either, whose uniqueItems is quadratic in a
    project-written `type` list (here a list that check refuses)."""
    bad_type: dict = {"v": 1, "input_schema": {"type": [{"n": 1}, {"n": 1}]}, "examples": [{}]}
    views: list[dict] = [SLOW_VIEW, bad_type]
    for n, view in enumerate(views):
        (tmp_path / str(n)).mkdir()
        d = app(tmp_path / str(n), view=view, example=None)
        for lenient in (False, True):
            got = for_app(d, lenient=lenient)
            assert got.input_schema == view["input_schema"] and got.example == json.dumps(view["examples"][0]).encode()


def test_a_route_with_a_space_is_refused_before_any_plan(tmp_path):
    """Main-sec review M2: a route is a path, and a path has no space, so a run of spaces (which can lay out lines
    that read as the card's own when the terminal wraps) is refused by the route grammar (routes.normalize, which
    holds main's ^/[!-~]*\\Z)."""
    for route in ("/predict x", "/" + " " * 80 + "resources:"):
        with pytest.raises(GpuboxError) as e:
            for_app(app(tmp_path, view={"v": 1, "route": route}, example=None))
        assert e.value.code == "bad-config" and "playground.json" in e.value.cause
    assert for_app(app(tmp_path, view={"v": 1, "route": "/v1/a-b_c~d"}, example=None)).custom_attributes
