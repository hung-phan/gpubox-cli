"""The dashboard's reads (GET /api/deployments, /api/d/<id>/status, /events, /logs): gpubox ls, status, events and
logs as the page shows them, escaped and scrubbed (spec 6), behind the Guard. No AWS: the stand-in target, and the
offline tier, where a real read refuses as no-credentials."""

import re
from pathlib import Path

import pytest

from gpubox import consent, state, targets, views
from gpubox.errors import GpuboxError
from gpubox.escape import printable
from gpubox.events import Emitter, render
from gpubox.targets.aws_session import scrub
from gpubox.ui import server as ui_server
from gpubox.ui.context import ASSET_TYPES
from gpubox.ui.deployment_routes import EVENTS_SHOWN, LOG_LINE_CHARS, LOG_LINES, log_tail
from gpubox.ui.web import csp
from tests.harness.helpers import DEP, deployed
from tests.harness.stand_in import SAMPLE_PRICE, StatusTarget
from tests.harness.ui_client import client
from tests.integration.local import test_ui

server = test_ui.server  # the fixture: a gpubox ui server for one test
ACCOUNT = "123456789012"
ARN = f"arn:aws:iam::{ACCOUNT}:role/operator"
OTHER = "evil-model-a1b2c3"
APP = Path(ui_server.__file__).parent / "static" / "app"
ASSETS = sorted(p.name for p in (APP / "assets").iterdir())


def _deployed() -> None:
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    deployed(DEP)


def _code(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


def test_the_list_is_gpubox_ls_with_its_rate_and_no_account(server):
    _deployed()
    state.put_deployment(
        OTHER,
        {"target": "sagemaker", "state": "initialized", "model": "a\u202e<img src=x>", "app_dir": "/home/me/secret"},
    )
    test_ui.pending()
    r = client(server).get("/api/deployments")
    assert r.status_code == 200
    rows = {d["id"]: d for d in r.json()["deployments"]}
    mine = rows[DEP]
    assert mine["awaiting_approval"][0]["command"] == "deploy"
    assert (mine["instance_type"], mine["price_per_hour"]) == ("ml.c6i.xlarge", SAMPLE_PRICE)
    assert (mine["state"], mine["region"]) == ("serving", "us-east-1")
    assert rows[OTHER]["model"] == "a\\u{202E}<img src=x>"
    assert (rows[OTHER]["awaiting_approval"], rows[OTHER]["instance_type"]) == ([], None)
    assert ACCOUNT not in r.text and "app_dir" not in r.text and "secret" not in r.text


def test_the_list_says_what_each_target_offers_by_the_registry_not_by_name(server):
    """EKS has the playground, logs and every lifecycle command; a cluster neither, and its delete is its own; a target
    nobody built (an edited index) offers nothing, and a status says how its target bills."""
    for dep, target in (("e-a1b2c3", "eks"), ("c-a1b2c3", "cluster"), ("b-a1b2c3", "bedrock"), ("x-a1b2c3", "nope")):
        state.put_deployment(dep, {"target": target, "state": "serving", "app_dir": ""})
    rows = {d["id"]: d for d in client(server).get("/api/deployments").json()["deployments"]}
    assert (rows["e-a1b2c3"]["playground"], rows["e-a1b2c3"]["logs"]) == (True, True)
    assert "gpubox start -d e-a1b2c3" in rows["e-a1b2c3"]["commands"]
    assert (rows["c-a1b2c3"]["playground"], rows["c-a1b2c3"]["logs"]) == (False, False)
    assert rows["c-a1b2c3"]["commands"] == ["gpubox status -d c-a1b2c3", "gpubox cluster delete -d c-a1b2c3"]
    assert (rows["b-a1b2c3"]["playground"], rows["b-a1b2c3"]["logs"]) == (True, False)
    assert (rows["x-a1b2c3"]["playground"], rows["x-a1b2c3"]["logs"], rows["x-a1b2c3"]["commands"]) == (
        False,
        False,
        [],
    )


def test_the_list_counts_the_damaged_plan_records(server):
    """A record whose command isn't its plan's: no waiting plan on its row, and one damaged record, which the home
    links to /approve (where it can be refused)."""
    h = test_ui.pending()["plan_hash"]
    path = consent.PendingPlan(DEP, h).path
    state.atomic_write_json(path, {**consent.PendingPlan(DEP, h).load(), "command": "down"})
    doc = client(server).get("/api/deployments").json()
    assert (doc["damaged"], doc["deployments"][0]["awaiting_approval"]) == (1, [])


def test_a_damaged_plan_lists_its_row_with_no_rate(server):
    _deployed()
    state.plan_path(DEP).write_text("{not json", encoding="utf-8")
    r = client(server).get("/api/deployments")
    row = r.json()["deployments"][0]
    assert (r.status_code, row["instance_type"], row["price_per_hour"]) == (200, None, None)


def test_status_is_gpubox_status_scrubbed_with_its_cost_so_far(server):
    doc = {
        "target": "sagemaker",
        "state": "serving",
        "region": "us-east-1",
        "account": ACCOUNT,
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": SAMPLE_PRICE,
        "copies": {"current": 1, "desired": 1},
        "instances": {"current": 1, "desired": 1},
        "fix": f"\x1b[31mdenied for {ARN} in {ACCOUNT}",
    }
    targets.register(StatusTarget(doc))
    _deployed()
    r = client(server).get(f"/api/d/{DEP}/status")
    assert r.status_code == 200
    got = r.json()
    lines = got["lines"]
    assert lines == [scrub(printable(line)) for line in views.status_lines({"deployment": DEP, **doc})]
    assert lines[0] == f"{DEP}: serving, 1 of 1 copies, 1 instances (ml.c6i.xlarge at $0.204/h)"
    assert "<arn>" in lines[1] and "<account>" in lines[1] and "\x1b" not in "".join(lines)
    assert "account" not in got and ACCOUNT not in r.text
    assert (got["deployment"], got["copies"], got["price_per_hour"]) == (DEP, doc["copies"], SAMPLE_PRICE)
    assert 0 < got["cost"]["usd"] <= 0.01 and got["cost"]["final"] is False
    assert got["billing"] == "instances"


def test_a_removed_deployments_cost_is_its_receipt(server):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deleted", "app_dir": ""})
    state.atomic_write_json(state.receipt_path(DEP), {"usd_upper_bound": 0.42, "endpoint_hours": 2.5})
    r = client(server).get(f"/api/d/{DEP}/status")
    assert r.status_code == 200
    assert r.json()["cost"] == {"usd": 0.42, "endpoint_hours": 2.5, "final": True}
    # the page keeps money in its own `cost` field, so the line carries only what that field doesn't say
    assert r.json()["lines"] == [f"{DEP}: deleted. 0 removed, 0 left"]


def test_a_removed_bedrock_deployments_cost_is_its_receipts_token_price(server):
    """Bedrock's receipt prices its tokens in `usd`, with no upper bound; a deleted deployment makes no AWS call."""
    test_ui.record_bedrock()
    state.update_deployment(test_ui.BEDROCK_DEP, state="deleted")
    state.atomic_write_json(state.receipt_path(test_ui.BEDROCK_DEP), {"usd": 0.03, "usd_upper_bound": None})
    r = client(server).get(f"/api/d/{test_ui.BEDROCK_DEP}/status")
    assert (r.status_code, r.json()["cost"]) == (200, {"usd": 0.03, "endpoint_hours": None, "final": True})


def test_a_deleted_clusters_cost_is_its_receipts_own_parts_price(server):
    """Audit 2026-11-17: a gpubox-made cluster's delete receipt prices its own parts in `usd_fixed`
    (cluster.target.fixed_cost), which the page shows as gpubox cluster delete prints it, never "not priced"."""
    from datetime import datetime, timezone

    from gpubox.targets.cluster.target import fixed_cost

    start = datetime(2026, 11, 17, tzinfo=timezone.utc)
    rec = fixed_cost({"ts": start.isoformat()}, {"usd": 1.5}, start.timestamp() + 7200)
    assert rec == {"hours": 2.0, "usd_fixed": 3.0}
    t = StatusTarget(
        {
            "target": "cluster",
            "state": "deleted",
            "usd_per_hour": 1.5,
            "stack": "s",
            "eks": "ACTIVE",
            "tunnel": "down",
            "receipt": rec,
        }
    )
    t.name = "cluster"
    targets.register(t)
    try:
        state.put_deployment(DEP, {"target": "cluster", "state": "deleted", "app_dir": ""})
        got = client(server).get(f"/api/d/{DEP}/status").json()
    finally:
        targets.unregister("cluster")
    # `basis` goes with it: the page must word the cluster's own parts as its own parts, not "at most" (lib.costLine),
    # because the nodes billed on top of this number
    assert got["cost"] == {"usd": 3.0, "endpoint_hours": None, "final": True, "basis": "own-parts"}, got


def test_a_bedrock_deployment_has_no_cost_so_far(server):
    """Bedrock bills per token, which only down's receipt reads."""
    bedrock = StatusTarget({"target": "bedrock", "state": "serving"})
    bedrock.name = "bedrock"
    targets.register(bedrock)
    try:
        test_ui.record_bedrock()
        got = client(server).get(f"/api/d/{test_ui.BEDROCK_DEP}/status").json()
    finally:
        targets.unregister("bedrock")
    assert (got["cost"], got["lines"]) == (None, [f"{test_ui.BEDROCK_DEP}: serving"])


@pytest.mark.parametrize(
    ("target", "cost", "estimate"),
    [
        ("eks", None, False),  # its nodes are the cluster's: no rate, no cost so far
        ("eks-training", None, True),  # its rate is the plan's estimate; its cost isn't counted
        ("cluster", {"usd": 0.0, "endpoint_hours": None, "basis": "own-parts", "final": False}, False),
    ],
)
def test_each_target_counts_its_own_cost_so_far(server, target, cost, estimate):
    """The cost so far is what the target's offers count (targets.offers), not a branch on its name."""
    from gpubox.ledger import Ledger

    t = StatusTarget(
        {"target": target, "state": "ready", "usd_per_hour": 0.3975, "stack": "s", "eks": "ACTIVE", "tunnel": "up"}
    )
    t.name = target
    targets.register(t)
    try:
        state.put_deployment(DEP, {"target": target, "state": "ready", "app_dir": ""})
        if target == "cluster":  # its create's header: when its own parts began to bill
            Ledger(state.ledger_path(DEP)).append(
                "header", deployment=DEP, target=target, command="deploy", plan_hash="0" * 64, account="1", region="r"
            )
        state.atomic_write_json(state.plan_path(DEP), {"price_per_hour": {"usd": 0.3975}})
        got = client(server).get(f"/api/d/{DEP}/status").json()
    finally:
        targets.unregister(target)
    assert (got["cost"], got["estimate"]) == (cost, estimate), got


def test_status_of_a_deployed_sagemaker_deployment_offline_is_no_credentials(server):
    _deployed()
    assert _code(client(server).get(f"/api/d/{DEP}/status")) == (403, "no-credentials")


def test_events_are_gpubox_events_lines_escaped_and_scrubbed(server):
    _deployed()
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    for _ in range(54):
        em.emit("plan", "started", {"command": "deploy"})
    cause = f"<img src=x onerror=alert(1)>\x1b[2J {ACCOUNT} {ARN}"
    last = em.emit("model-load", "failed", {}, error=GpuboxError("model-load", "load-failed", cause, "fix the app"))
    r = client(server).get(f"/api/d/{DEP}/events")
    got = r.json()
    assert (r.status_code, len(got["lines"]), got["more"]) == (200, EVENTS_SHOWN, 5)
    assert got["lines"][-1] == scrub(render(last))
    assert "<img src=x onerror=alert(1)>\\u{001B}[2J <account> <arn>" in got["lines"][-1]
    assert "\x1b" not in "".join(got["lines"]) and ACCOUNT not in r.text


def test_a_log_tail_keeps_the_newest_lines_as_gpubox_logs_prints_them():
    entries = [{"ts": f"t{i:03d}", "source": "model", "message": f"line {i}"} for i in range(205)]
    entries[204]["message"] = f"\x1b[31mdenied for {ARN}"
    entries[203]["message"] = "x" * 262_144  # CloudWatch's largest event
    lines, more = log_tail(iter(entries))
    assert lines[-2] == ("t203  model    " + "x" * LOG_LINE_CHARS)[:LOG_LINE_CHARS] + "..."
    assert (len(lines), more) == (LOG_LINES, True)
    assert lines[0] == "t005  model    line 5"
    assert lines[-1] == "t204  model    \\u{001B}[31mdenied for <arn>"
    assert log_tail(iter(entries[:3])) == (
        ["t000  model    line 0", "t001  model    line 1", "t002  model    line 2"],
        False,
    )
    assert log_tail(iter([])) == ([], False)


def test_logs_refuse_before_any_read(server):
    test_ui.record_bedrock()
    c = client(server)
    assert _code(c.get(f"/api/d/{test_ui.BEDROCK_DEP}/logs")) == (403, "not-for-bedrock")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    assert _code(c.get(f"/api/d/{DEP}/logs")) == (404, "not-deployed")
    deployed(DEP)
    assert _code(c.get(f"/api/d/{DEP}/logs")) == (403, "no-credentials")


@pytest.mark.parametrize("route", ["/api/deployments", "/api/d/{}/status", "/api/d/{}/events", "/api/d/{}/logs"])
def test_the_new_routes_need_the_session(server, route):
    path = route.format(DEP)
    assert _code(client(server, login=False).get(path)) == (401, "no-session")
    assert _code(client(server).get(path, headers={"host": f"evil.example:{server.launch.port}"})) == (403, "bad-host")
    if "{}" in route:  # nothing is indexed: an unknown ID, refused before any file under it is read
        assert _code(client(server).get(path)) == (404, "unknown-deployment")
        assert _code(client(server).get(route.format("not..an-id"))) == (404, "unknown-deployment")
        assert not (state.root() / "deployments" / DEP).exists()


def test_the_app_and_its_assets_need_the_session(server):
    """The app's page and assets, and the pages it links to, pass the Guard as every route does; the page carries its
    own nonce, an asset its type from ASSET_TYPES, and an asset is read from memory, never from a request's path."""
    _deployed()
    pages = ["/", "/approve", "/mark.png", f"/d/{DEP}", f"/d/{DEP}/playground"]
    for path in pages + [f"/assets/{name}" for name in ASSETS]:
        assert _code(client(server, login=False).get(path)) == (401, "no-session"), path
        foreign = client(server).get(path, headers={"host": f"evil.example:{server.launch.port}"})
        assert _code(foreign) == (403, "bad-host"), path
    c = client(server)
    for path in ("/", f"/d/{DEP}"):
        r = c.get(path)
        nonce = re.findall(r"script-src 'nonce-([^']+)'", r.headers["content-security-policy"])[0]
        assert r.status_code == 200 and r.headers["content-security-policy"] == csp(nonce)
        placeholders = (APP / "index.html").read_text(encoding="utf-8").count('nonce="{{nonce}}"')
        # meta, JS, CSS and the icon link
        assert placeholders == r.text.count(f'nonce="{nonce}"') == 4 and "{{nonce}}" not in r.text
    for name in ASSETS:
        r = c.get(f"/assets/{name}")
        assert r.status_code == 200 and r.content == (APP / "assets" / name).read_bytes()
        assert r.headers["content-type"].split(";")[0] == ASSET_TYPES[Path(name).suffix]
        assert r.headers["x-content-type-options"] == "nosniff"
    # the mark: one file both pages show and set as their icon, instead of the same bytes inline in each
    r = c.get("/mark.png")
    assert r.status_code == 200 and r.content == (APP.parent / "mark.png").read_bytes()
    assert r.headers["content-type"].split(";")[0] == "image/png"
    assert '"/mark.png"' in c.get("/").text and '"/mark.png"' in c.get("/approve").text
    for path in ("/assets/../server.py", "/assets/%2e%2e%2fserver.py", "/assets/SOURCE"):
        assert c.get(path).status_code == 404, path
    assert _code(c.get("/assets/%2e%2e")) == _code(c.get("/assets/index.js")) == (404, "not-found")
    assert _code(c.get("/d/other-app-000000")) == _code(c.get("/d/other-app-000000/playground"))
    assert _code(c.get("/d/other-app-000000")) == (404, "unknown-deployment")
