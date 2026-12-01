"""The deployed read model (targets/deployed.py): what is deployed, read from plan.json and the ledger in a private
HOME, never from gpubox.toml. No AWS call."""

import json

import pytest

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.targets.deployed import DeployedRecord, LedgerView
from tests.harness.helpers import deployed, ledger

DEP = "gliner2-base-v1-5e7d1a"


def test_a_bad_stored_route_makes_the_deployed_smoke_the_generic_one(gpubox_home, tmp_path):
    app = tmp_path / "hero"
    app.mkdir()
    (app / "playground.json").write_text(json.dumps({"v": 1, "route": "/a,b"}))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    assert DeployedRecord(DEP).smoke() == GENERIC_SMOKE


def _contract(task: str, engine: str, **kw) -> dict:
    from gpubox.contracts import catalog

    return catalog.load().contract(task, engine, deployment=DEP, **kw).to_dict()


def _redeployed(contract: dict) -> None:
    """plan.json as a later deploy with `contract` leaves it (helpers.deployed writes the ledger once)."""
    state.atomic_write_json(
        state.plan_path(DEP), {**json.loads(state.plan_path(DEP).read_text()), "contract": contract}
    )


def test_the_deployed_contract_is_the_last_approved_plans_or_a_custom_ray_app(gpubox_home):
    """What is deployed decides, never gpubox.toml: plan.json's contract; a deploy from before plans carried one is a
    custom Ray app answering /predict and its smoke's route (a smoke route gpubox can't send adds nothing)."""

    deployed(DEP)  # HERO_SMOKE: route=/predict
    old = DeployedRecord(DEP).contract()
    assert (old.task, old.engine, old.paths()) == ("custom", "ray", ["/predict"])
    plan = json.loads(state.plan_path(DEP).read_text())
    for attrs, paths in (("route=/v1/x,trace=1", ["/predict", "/v1/x"]), ("route=/a/../b", ["/predict"]), ("", None)):
        state.atomic_write_json(state.plan_path(DEP), {**plan, "smoke": {**plan["smoke"], "custom_attributes": attrs}})
        assert DeployedRecord(DEP).contract().paths() == (paths or ["/predict"]), attrs
    chat = _contract("chat", "vllm", models=(DEP,))
    _redeployed(chat)
    assert DeployedRecord(DEP).contract().to_dict() == chat


def test_check_route_returns_the_route_the_call_goes_to_from_one_read_of_the_contract(gpubox_home):
    """Task 17 review N2: the route a call goes to, the one route= names or else the primary, from the contract it was
    given (read once by the caller) or read here; never a fallback that could stand for another route."""

    deployed(DEP, contract=_contract("chat", "vllm", models=(DEP,)))
    assert DeployedRecord(DEP).route("trace=1").path == "/v1/chat/completions"
    assert DeployedRecord(DEP).route("route=/v1%2Fcompletions,trace=1").path == "/v1/completions"
    chat = DeployedRecord(DEP).contract()
    _redeployed(_contract("embeddings", "tei"))
    # the contract it was given
    assert DeployedRecord(DEP).route("route=/v1/completions", chat).path == "/v1/completions"
    assert DeployedRecord(DEP).route(None).path == "/embed"  # TEI's one route, which takes no route=
    with pytest.raises(GpuboxError) as e:
        DeployedRecord(DEP).route("route=/v1/completions")
    assert e.value.code == "unknown-route"


def test_a_route_outside_the_deployed_contract_is_refused_before_any_aws_call(gpubox_home):
    """Review Focus 5: gpubox invoke and the UI's invoke route send a route= only when what is deployed has it: an
    edited [invoke], --route or the page's attributes can't reach another path (vLLM's own /metrics, say: R60). TEI
    takes no route= at all, and a proxy-only route (D1) is served by /r/ only."""

    deployed(DEP, contract=_contract("chat", "vllm", models=(DEP,)))
    DeployedRecord(DEP).route(None)
    DeployedRecord(DEP).route("trace=1")  # no route=: the engine's own default
    DeployedRecord(DEP).route("route=/v1/chat/completions,trace=1")
    DeployedRecord(DEP).route("route=/v1%2Fcompletions")  # percent-decoded once, as the proxy compares
    for attrs in ("route=/metrics", "route=/v1/embeddings", "route=/v1/chat/completions/"):
        with pytest.raises(GpuboxError) as e:
            DeployedRecord(DEP).route(attrs)
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("invoke", "unknown-route", 15), attrs
        assert "/v1/chat/completions, /v1/completions" in e.value.cause and "--route" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        DeployedRecord(DEP).route("route=/a/../b")
    assert e.value.code == "bad-request"
    for attrs in (  # I2: AWS's vLLM image reads route= anywhere (unanchored, up to a ','); gpubox reads it at a token
        "xroute=/metrics",
        "xroute=/metrics,route=/v1/chat/completions",
        "route=/a,route=/b",
        "a=b|route=/metrics",
        "route=/v1/chat/completions;x=1",  # AWS's reader would take the ';' and what follows as the path
    ):
        with pytest.raises(GpuboxError) as e:
            DeployedRecord(DEP).route(attrs)
        assert (e.value.cls, e.value.code) == ("invoke", "bad-request"), attrs
        assert "route=" in e.value.cause and "','" in e.value.fix, attrs
    DeployedRecord(DEP).route("trace=1, route=/v1/chat/completions")  # one route=, at a token: both readers agree
    _redeployed(_contract("embeddings", "tei"))
    DeployedRecord(DEP).route("")
    for attrs in ("route=/embed", "route=/v1/embeddings"):
        with pytest.raises(GpuboxError) as e:
            DeployedRecord(DEP).route(attrs)
        assert e.value.code == "unknown-route" and "TEI takes no route=" in e.value.cause
    ray = _contract("custom", "ray", extra_routes=("/v1/x",))
    _redeployed({**ray, "routes": [*ray["routes"], {**ray["routes"][0], "path": "/p", "proxy_only": True}]})
    DeployedRecord(DEP).route("route=/v1/x")
    with pytest.raises(GpuboxError) as e:  # a proxy-only route is never sent as it is
        DeployedRecord(DEP).route("route=/p")
    assert e.value.code == "unknown-route" and e.value.cause.endswith("its routes: /predict, /v1/x")


def test_a_deployment_with_no_ledger_header_or_taken_down_is_not_deployed(gpubox_home):
    """ledger() refuses a ledger with no header; refuse_if_deleted refuses one `down` took away (invoke's check)."""
    with pytest.raises(GpuboxError) as e:
        DeployedRecord(DEP).ledger()
    assert (e.value.code, e.value.cause) == ("not-deployed", f"{DEP} has nothing in the cloud")
    DeployedRecord(DEP).refuse_if_deleted()  # nothing indexed: not refused here
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deleted"})
    with pytest.raises(GpuboxError) as e:
        DeployedRecord(DEP).refuse_if_deleted()
    assert (e.value.code, e.value.fix) == ("not-deployed", "deploy it again (gpubox deploy)")


def test_the_ledger_view_reads_settings_by_presence_with_the_old_defaults(tmp_path):
    """A setting the ledger never recorded reads as its default (a ledger from before it); a slot's own bounds count
    only as a recorded [min, max] list, and a null one is the main model's."""
    led = ledger(tmp_path)
    view = LedgerView(led.replay())
    assert (view.per_instance, view.bounds(), view.bounds(1), view.has_own_bounds(1), view.own_floors()) == (
        1,
        (0, 1),
        (0, 1),
        False,
        [],
    )
    for key, value in (("per_instance", 2), ("min_copies", 1), ("max_copies", 3), ("bounds:m1", [2, 4])):
        led.append("setting", key=key, value=value)
    led.append("setting", key="bounds:m2", value=None)
    view = LedgerView(led.replay())
    assert (view.per_instance, view.bounds(), view.bounds(1), view.bounds(2)) == (2, (1, 3), (2, 4), (1, 3))
    assert (view.has_own_bounds(1), view.has_own_bounds(2), view.own_floors()) == (True, False, [2])
