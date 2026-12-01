"""The route= grammar (task-endpoints study 2.3): one reader for gpubox's proxy, gpubox invoke, the snippets and the
Ray contract runtime, and one writer that puts route= first and joins with ',' as AWS's vLLM image reads it."""

from urllib.parse import quote

import pytest

from gpubox.serve_runtime.routes import (
    PATH_MAX,
    SHOWN_MAX,
    RouteError,
    normalize,
    route_of,
    uses_semicolons,
    with_route,
)
from tests.harness.helpers import ASCII_CONTROLS, PLANTS, printable


@pytest.mark.parametrize(
    "attrs,route",
    [
        ("", None),
        (None, None),
        ("route=/predict", "/predict"),
        ("route=/predict,trace=x", "/predict"),  # the ',' AWS's images split on
        ("route=/a;x=1", "/a"),  # gpubox's ';' until 2026-10-13
        ("a=1; route=/v1/embeddings", "/v1/embeddings"),
        ("a=1,route=/v1/rerank", "/v1/rerank"),
        (" route=/x", "/x"),
        ("xroute=/a", None),  # anchored on a separator
        ("route=predict", None),  # a route is a path
        ("route=", None),
        ("route = /v1/x", None),  # keyed on "route" exactly, so the runtime sees the primary
        ("trace=1", None),
    ],
)
def test_route_of_reads_both_separators_and_anchors(attrs, route):
    assert route_of(attrs) == route


@pytest.mark.parametrize(
    "path,exact",
    [
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/v1%2Fchat%2Fcompletions", "/v1/chat/completions"),  # decoded once
        ("/pipeline/token-classification", "/pipeline/token-classification"),
        ("/predict/", "/predict/"),  # kept: the allowlist's exact match refuses it later
        ("/%252e%252e/x", "/%2e%2e/x"),  # decoded once only: no '..' appears, and no route matches it
    ],
)
def test_normalize_decodes_once_and_keeps_the_exact_path(path, exact):
    assert normalize(path) == exact


@pytest.mark.parametrize(
    "path",
    [
        "predict",
        "/a/../b",
        "/./a",
        "/%2e%2e/x",
        "//v1/models",
        "/a?b=1",
        "/a#b",
        "/a,b",
        "/a;b",
        "/a b",
        "/a\\b",
        "/café",
    ],
)
def test_normalize_refuses_paths_that_could_mean_another_path(path):
    with pytest.raises(RouteError) as e:
        normalize(path)
    assert e.value.code == "bad-route"


@pytest.mark.parametrize(
    "plant",
    [*PLANTS.values(), *ASCII_CONTROLS, " "],
    ids=[*PLANTS, *(f"0x{ord(c):02x}" for c in (*ASCII_CONTROLS, " "))],
)
def test_normalize_holds_the_printable_ascii_rule_as_written_and_decoded(plant):
    """Main's route rule (main-sec review M2, merge review C1: printable ASCII, no space, no control character, C1
    control or bidi override) is the grammar's, so playground.json, [invoke] and every writer share it: refused as
    written and percent-encoded alike, and the refusal is itself printable ASCII, the plant escaped."""
    for path in (f"/predict{plant}", f"/predict{quote(plant)}"):
        with pytest.raises(RouteError) as e:
            normalize(path)
        assert e.value.code == "bad-route" and printable(e.value.detail, newlines=False), path
        assert plant == " " or plant not in e.value.detail  # escaped (a space is printable: it stays)
        with pytest.raises(RouteError):
            with_route(path)


def test_normalize_needs_a_leading_slash_as_written_and_says_its_cap():
    """`%2Fa` decodes to a path but isn't written as one (main's ^/ pattern refused it); a long route's refusal names
    PATH_MAX and repeats only its first SHOWN_MAX characters."""
    with pytest.raises(RouteError):
        normalize("%2Fpredict")
    assert normalize("/" + "r" * (PATH_MAX - 1)) == "/" + "r" * (PATH_MAX - 1)
    with pytest.raises(RouteError) as e:
        normalize("/" + "r" * 1100)
    assert str(PATH_MAX) in e.value.detail and "(1101 characters)" in e.value.detail
    assert "r" * (SHOWN_MAX - 1) in e.value.detail and "r" * SHOWN_MAX not in e.value.detail


def test_with_route_writes_route_first_and_commas():
    assert with_route("/v1/chat/completions") == "route=/v1/chat/completions"
    assert with_route("/predict", "trace=1; route=/old") == "route=/predict,trace=1"
    assert with_route("/predict", "a=1,b=2") == "route=/predict,a=1,b=2"
    assert route_of(with_route("/v1/rerank", "a=1")) == "/v1/rerank"


def test_with_route_refuses_long_or_non_ascii_attributes():
    from gpubox.serve_runtime.routes import ATTRS_MAX

    with pytest.raises(RouteError) as e:
        with_route("/predict", "x=" + "y" * 1100)
    assert e.value.code == "bad-attributes"
    # T-4: exactly ATTRS_MAX characters pass; one more is refused ("route=/predict," is 15 of them)
    lead = "route=/predict,x="
    assert len(with_route("/predict", "x=" + "y" * (ATTRS_MAX - len(lead)))) == ATTRS_MAX
    with pytest.raises(RouteError) as e:
        with_route("/predict", "x=" + "y" * (ATTRS_MAX - len(lead) + 1))
    assert e.value.code == "bad-attributes"
    with pytest.raises(RouteError):
        with_route("/predict", "x=é")


@pytest.mark.parametrize(
    ("attrs", "why"),
    [
        ("xroute=/metrics", "gpubox reads no route"),
        ("xroute=/metrics,route=/v1/chat/completions", "more than one"),
        ("route=/a,route=/b", "more than one"),
        ("a=b|route=/metrics", "gpubox reads no route"),
        ("route=/v1/x;trace=1", "/v1/x;trace=1"),
    ],
)
def test_attributes_the_two_route_readers_would_read_apart_are_named(attrs, why):
    """I2: AWS's vLLM image reads `route=(/[^\\s,]+)` anywhere; gpubox reads route= at a token, up to ',' or ';'. Where
    the two would differ, or route= comes twice, ambiguous() says why; agreeing strings (or none) give None."""
    from gpubox.serve_runtime.routes import ambiguous

    reason = ambiguous(attrs)
    assert reason is not None and why in reason, (attrs, reason)


@pytest.mark.parametrize("attrs", [None, "", "trace=1", "route=/predict", "trace=1, route=/v1/x", "route=/a,b=c"])
def test_attributes_both_readers_agree_on_are_not_ambiguous(attrs):
    from gpubox.serve_runtime.routes import ambiguous

    assert ambiguous(attrs) is None


def test_uses_semicolons_spots_the_old_separator_only():
    assert uses_semicolons("route=/predict;trace=1")
    assert not uses_semicolons("route=/predict,trace=1")
    assert not uses_semicolons(None)


def test_no_app_keeps_a_copy_of_the_route_pattern():
    """The GLiNER2 fixture was the one app with its own ROUTE_RE copy (it couldn't import gpubox). It now runs on the
    runtime like the skeleton (Task 7), so both route through gpubox_serve.routes, the shared grammar by
    construction."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for app in (
        root / "tests/fixtures/apps/gliner2/deployment.py",
        root / "src/gpubox/templates/apps/skeleton/deployment.py",
    ):
        src = app.read_text()
        assert "ROUTE_RE" not in src and "Runtime.from_app(" in src, app


@pytest.mark.parametrize(
    "attrs,route",
    [
        ("", "/predict"),
        ("route=/predict", "/predict"),
        ("a=1; route=/v1/embeddings", "/v1/embeddings"),
        ("x", "/predict"),
        ("route=/v1/embeddings,trace=1", "/v1/embeddings"),
        ("xroute=/a", "/predict"),
    ],
)
def test_the_skeletons_route_comes_from_custom_attributes(tmp_path, attrs, route):
    """Task 1's grammar on the skeleton, now the runtime's (moved here with the skeleton onto the runtime): route= in
    CustomAttributes picks the route, and without one the primary, /predict, answers."""
    import json

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from gpubox.contracts import catalog
    from gpubox.serve_runtime.ingress import Runtime

    contract = catalog.load().contract("custom", "ray", deployment="dep-1a2b3c", extra_routes=("/v1/embeddings",))
    (tmp_path / "contract.json").write_text(json.dumps(contract.to_dict()))
    rt = Runtime.from_app(tmp_path, load=lambda _w: None, predict=lambda _m, call: {"route": call.route.path})
    client = TestClient(Starlette(routes=[Route("/{p:path}", rt.handle, methods=["POST"])]))
    r = client.post("/invocations", json={}, headers={"x-amzn-sagemaker-custom-attributes": attrs})
    rt.close()
    assert r.json() == {"route": route}
