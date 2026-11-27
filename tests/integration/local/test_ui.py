import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from gpubox import consent, state, targets, terminal
from gpubox.card import lines as card_text, view as card_view
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.events import now_ts, read_events
from gpubox.targets.sagemaker import card as sm_card
from gpubox.ui.consent_routes import APPLIES
from gpubox.ui.context import CSRF_COOKIE, TOKEN_COOKIE
from gpubox.ui.server import CSRF_HEADER, UiServer
from tests.harness.helpers import DEP, NO_AWS, sample_doc
from tests.harness.stand_in import LocalCloud, PlannedTarget, RecordsTarget, file_plan
from tests.harness.ui_client import client, post

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def server(gpubox_home):
    """A gpubox ui server for one test. Its apply threads are joined before the test's HOME is put back: one that
    outlived its test would write its events wherever HOME points next (controller, 2026-10-13). The stand-in target
    the test planned with (pending) goes with it."""
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()
    for worker in list(APPLIES):
        worker.join(60)
    targets.unregister("sagemaker")
    assert not [w for w in APPLIES if w.is_alive()], "an apply thread outlived its test"


def pending(now=None, *, instance_type=None, command="deploy", **fields) -> dict:
    """A plan filed as the gate files it (stand_in.file_plan), from the stand-in target the test registered (a
    PlannedTarget: LocalTarget and the others here are), else from a PlannedTarget registered here (the server fixture
    unregisters it). gpubox ui renders every pending plan again, so a plan must render to itself (P6 salvage section
    3). `fields`: what the target plans (sample_doc's keywords). Returns the plan."""
    t = targets.get("sagemaker")
    if not isinstance(t, PlannedTarget):
        t = PlannedTarget()
        targets.register(t)
    t.fields.update(fields)
    return file_plan(command=command, instance_type=instance_type, now=now)["plan"]


def test_binds_loopback_only(server):
    assert server.sock.getsockname()[0] == "127.0.0.1"


BEDROCK_DEP = "vendor-model-a1b2c3"
BEDROCK_MODEL = "vendor.model-a-v1:0"
FAKE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
CHAT_BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}


def record_bedrock(dep: str = BEDROCK_DEP) -> None:
    """A finished Bedrock deploy as it leaves gpubox's state: the index, the ledger's created profile and the plan's
    contract. No AWS."""
    from gpubox.invoke import bedrock
    from gpubox.ledger import Ledger

    state.put_deployment(
        dep, {"target": "bedrock", "state": "serving", "account": "123456789012", "region": "us-east-1", "app_dir": ""}
    )
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="bedrock", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("intent", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep))
    led.append("created", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep), arn=FAKE_ARN)
    state.atomic_write_json(
        state.plan_path(dep), {"command": "deploy", "contract": bedrock.contract_for(BEDROCK_MODEL).to_dict()}
    )


def test_the_page_invokes_a_bedrock_deployment_through_converse_and_checks_first(server, monkeypatch, tmp_path):
    """B5: a body Converse can't carry is 400 before any session (P1); a good one meets the session step (no
    credentials here), never a SageMaker error."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    record_bedrock()
    c, path = client(server), f"/api/d/{BEDROCK_DEP}/invoke"
    tools = post(c, server, path, {**CHAT_BODY, "tools": []})
    assert (tools.status_code, tools.json()["error"]["code"]) == (400, "bad-request")
    ok = post(c, server, path, CHAT_BODY)
    assert (ok.status_code, ok.json()["error"]["code"]) == (403, "no-credentials")


def test_the_page_refuses_a_route_outside_the_deployed_contract(server, tmp_path):
    """Review Focus 5, the page's half: the editor's CustomAttributes naming a route the deployed contract doesn't
    have is unknown-route (404) before any AWS call; a deployed route goes on to the session (no credentials here)."""
    from gpubox.contracts import catalog
    from gpubox.ui.playground import ATTRS_HEADER
    from tests.harness.helpers import deployed

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    c, path = client(server), f"/api/d/{DEP}/invoke"
    r = post(c, server, path, {}, **{ATTRS_HEADER: "route=/v1/embeddings"})
    assert (r.status_code, r.json()["error"]["code"]) == (404, "unknown-route")
    assert r.json()["error"]["cause"].endswith("its routes: /v1/chat/completions, /v1/completions")
    ok = post(c, server, path, {}, **{ATTRS_HEADER: "route=/v1/chat/completions"})
    assert (ok.status_code, ok.json()["error"]["code"]) == (403, "no-credentials")
    for attrs in ("xroute=/metrics", "route=/a,route=/b"):  # I2: read apart by AWS's vLLM reader and gpubox's
        r = post(c, server, path, {}, **{ATTRS_HEADER: attrs})
        assert (r.status_code, r.json()["error"]["code"]) == (400, "bad-request"), attrs


def test_the_pages_call_goes_to_a_models_deployments_main_model(gpubox_home, tmp_path):
    """Part D, audit 2026-11-17: a [models] deployment's endpoint and inference components are its slots'
    (gpubox-<id>-m<slot>), so the page's call goes to the main model's slot (0), as gpubox invoke and the snippets do;
    a single-model deployment has no slot, and keeps the deployment's own names."""
    from gpubox.targets.sagemaker.render import ResourceNames
    from gpubox.targets.sagemaker.wake import Wake
    from gpubox.ui.playground import invoke_target
    from gpubox.ui.proxy import call_endpoint
    from tests.harness.helpers import deployed

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(DEP)
    assert invoke_target(DEP)[0].slot is None
    plan = json.loads(state.plan_path(DEP).read_text(encoding="utf-8"))
    emb = {"name": "emb", "slot": 1, "ic": ResourceNames.of(DEP, 1).ic}
    state.atomic_write_json(state.plan_path(DEP), {**plan, "models": [emb]})
    slot = invoke_target(DEP)[0].slot
    assert slot == 0
    main = ResourceNames.of(DEP, 0)
    assert main.endpoint != ResourceNames.of(DEP).endpoint  # the single-model names are in no account here
    ep = call_endpoint(DEP, "vllm", Wake(), slot=slot)
    assert (ep.endpoint, ep.ic) == (main.endpoint, main.ic)


def test_no_cookie_and_a_bad_token_are_401(server):
    c = client(server, login=False)
    assert c.get("/api/consent").status_code == 401
    assert c.get("/?token=wrong").status_code == 401


def test_token_exchange_sets_strict_cookies(server):
    """A 200 page that sets the cookies and moves on to / with a same-origin meta refresh: the second hop is
    same-origin, so the SameSite=Strict cookie goes with it (a 303 would stay in the cross-site chain)."""
    r = client(server, login=False).get(f"/?token={server.launch.token}")
    assert r.status_code == 200 and "location" not in r.headers
    assert '<meta http-equiv="refresh" content="0;url=/">' in r.text and server.launch.token not in r.text
    cookies = r.headers.get_list("set-cookie")
    token = next(x for x in cookies if x.startswith(f"{TOKEN_COOKIE}_{server.launch.port}="))
    assert "httponly" in token.lower() and "samesite=strict" in token.lower()
    assert any(x.startswith(f"{CSRF_COOKIE}_{server.launch.port}=") for x in cookies)


def test_a_page_reads_its_csrf_cookie_under_this_servers_port_not_the_browsers(server):
    """human 2026-11-17: `gpubox approve` in an agent's browser panel answered 403 csrf. The panel forwards in on its own
    ephemeral port, so the page's `location.port` was the forward's while the cookie carries this server's, and the
    POST went out with no token. The server fills its own port in (web.page), so the name always matches the cookie
    it set. The browser sends the cookie either way: a cookie is scoped to the host, not the port."""
    port = server.launch.port
    for path in ("/", f"/d/{DEP}/playground"):
        text = client(server).get(path).text
        if "gpubox_csrf_" not in text:  # the dashboard posts nothing, so it reads no CSRF cookie
            continue
        assert f"gpubox_csrf_{port}=" in text, path
        assert "location.port" not in text, path  # the browser's port is the forward's, never this server's
        assert "{{port}}" not in text and "{{nonce}}" not in text, path
    # and the cookie the server set carries the same name, so the page finds it
    r = client(server, login=False).get(f"/?token={server.launch.token}")
    assert any(x.startswith(f"{CSRF_COOKIE}_{port}=") for x in r.headers.get_list("set-cookie"))


def test_two_launches_on_one_host_keep_their_sessions(server):
    """Audit ui.1: cookies aren't kept apart by port, so a second gpubox ui (`--port 0` while 8000 is busy) signed
    into from the same browser must not overwrite the first one's session: one cookie jar for 127.0.0.1 holds both."""
    other = UiServer(0).start_in_thread()
    try:
        jar = httpx.Client(timeout=10)
        for srv in (server, other):
            assert jar.get(f"http://127.0.0.1:{srv.launch.port}/?token={srv.launch.token}").status_code == 200
        for srv in (server, other):
            assert jar.get(f"http://127.0.0.1:{srv.launch.port}/api/consent").status_code == 200, srv.launch.port
    finally:
        other.stop()


def test_a_refusal_waiting_on_the_pending_lock_holds_up_no_other_request(server):
    """Audit ui.4: a refusal takes the pending-dir lock, which `gpubox approve` or `gpubox plan` in another process
    may hold; it waits off the event loop, so the server answers every other request meanwhile."""
    doc = pending()
    h = doc["plan_hash"]
    body = {"approve": False, "nonce": consent.PendingPlan(DEP, h).load()["nonce"]}
    c, refusing = client(server), client(server)
    got: list[httpx.Response] = []
    with state.dir_lock(state.pending_dir(DEP)):  # as another process holds it
        t = threading.Thread(target=lambda: got.append(post(refusing, server, f"/api/consent/{DEP}/{h}", body)))
        t.start()
        time.sleep(0.5)  # the refusal is waiting on the lock
        assert c.get("/", timeout=3).status_code == 200 and t.is_alive()
    t.join(10)
    assert got[0].json()["status"] == "refused"


def test_the_tab_gpubox_ui_opens_logs_in_from_its_cross_site_redirect_page(server):
    """Final review item 6: gpubox ui opens a file:// page whose meta refresh carries the token, and browsers send
    that navigation as Sec-Fetch-Site: cross-site. A top-level navigation (Sec-Fetch-Mode: navigate) to / with a token
    passes the cross-site check; the token still decides, and nothing else does."""
    c = client(server, login=False)
    nav = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}
    r = c.get(f"/?token={server.launch.token}", headers=nav)
    assert r.status_code == 200 and any(x.startswith(TOKEN_COOKIE) for x in r.headers.get_list("set-cookie"))
    after = c.get("/", headers={"sec-fetch-site": "same-origin", "sec-fetch-mode": "navigate"})
    assert after.status_code == 200 and "<title>gpubox</title>" in after.text
    fresh = client(server, login=False)
    assert fresh.get("/?token=wrong", headers=nav).status_code == 401  # a wrong token is still 401
    not_nav = {**nav, "sec-fetch-mode": "cors"}  # a cross-site fetch() with the token: refused before the token
    assert fresh.get(f"/?token={server.launch.token}", headers=not_nav).status_code == 403
    assert fresh.get("/api/consent", headers=nav).status_code == 403  # only the exchange is let through
    assert fresh.get("/", headers=nav).status_code == 403  # and only with a token


def test_rebinding_host_refused(server):
    r = client(server).get("/api/consent", headers={"host": f"evil.example:{server.launch.port}"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "bad-host"


def test_cross_origin_post_refused(server):
    doc = pending()
    c, path = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
    refuse = {"approve": False}  # reaching consent code would delete the plan
    assert post(c, server, path, refuse, origin="http://evil.example").json()["error"]["code"] == "bad-origin"
    no_origin = c.post(path, json=refuse, headers={CSRF_HEADER: server.launch.csrf})
    assert no_origin.json()["error"]["code"] == "origin-required"
    assert post(c, server, path, refuse, **{CSRF_HEADER: "wrong"}).json()["error"]["code"] == "csrf"
    assert post(c, server, path, refuse, **{"sec-fetch-site": "cross-site"}).json()["error"]["code"] == "cross-site"
    assert (
        post(c, server, path, refuse, host=f"evil.example:{server.launch.port}").json()["error"]["code"] == "bad-host"
    )
    assert consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()  # nothing reached the consent code


def test_page_has_a_csp_nonce_and_no_remote_assets(server):
    r = client(server).get("/approve")
    assert r.status_code == 200
    found = re.search(r"script-src 'nonce-([^']+)'", r.headers["content-security-policy"])
    assert found is not None
    nonce = found[1]
    assert f'<script nonce="{nonce}">' in r.text and "http://" not in r.text and "https://" not in r.text
    assert r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"
    assert f'<p id="header" class="header">{card_view.HEADER_LINE}</p>' in r.text  # P6 T2: above the card


def test_consent_list_shows_where_and_what_and_names_only_in_the_card(server):
    """Spec 6 kept names off the page; design 5.5 shows every resource by its full name, in the card only: the
    item's own keys still name none."""
    doc = pending()
    items = client(server).get("/api/consent").json()["pending"]
    assert len(items) == 1
    item = items[0]
    assert (item["deployment"], item["plan_hash"], item["account"], item["region"], item["approvable"]) == (
        DEP,
        doc["plan_hash"],
        "123456789012",
        "us-east-1",
        True,
    )
    assert item["resources"] == [{"kind": "endpoint", "action": "create"}] and "requests" not in item
    name = f"gpubox-{DEP}"
    assert name not in json.dumps({k: v for k, v in item.items() if k != "card"})
    assert any(name in line for s in item["card"]["sections"] for line in s["items"])


def test_a_deploys_card_diffs_its_code_after_a_stop_and_a_start(server):
    """Task 17 review M-6: deploy -> stop -> start leaves a start in plan.json, which names no bundle; the last
    deploy's bundle request, kept apart (apply.record_deployed), still says what runs, so the next deploy's card on
    the page and in the terminal (card_view.card_lines) diffs its code by each file's sha256."""
    from gpubox.targets.sagemaker import apply

    def bundle(hashes: dict) -> dict:
        req = {"Sha256": content(hashes), "Files": sorted(hashes), "FileSha256": hashes}
        return {"kind": "bundle", "name": f"s3://b/bundles/{req['Sha256']}.tar.gz", "action": "create", "request": req}

    def content(hashes: dict) -> str:
        return "".join(hashes.values()).ljust(64, "0")

    apply.record_deployed(sample_doc(requests=[bundle({"app/a.py": "1", "app/b.py": "2"})]))
    state.atomic_write_json(state.plan_path(DEP), sample_doc(command="start"))  # plan.json: the start since
    doc = pending(requests=[bundle({"app/a.py": "1", "app/b.py": "3"})])
    (item,) = client(server).get("/api/consent").json()["pending"]
    page = [x for s in item["card"]["sections"] for x in (s["line"], *s["items"])]
    against = "against gpubox's record on this machine, the deployed bundle: +0 ~1 -0"  # P6 T2's label
    assert "    ~ app/b.py" in page and any(x.endswith(against) for x in page), page
    lines, _ = card_view.card_lines(doc, state.last_plan(DEP), state.last_deploy(DEP))
    assert lines == [card_view.HEADER_LINE, *page]


def test_the_listing_leaves_the_raw_requests_to_the_toggle(server):
    """Task 17 review M-7: the 5 s poll serves no raw requests (they repeat every file name and hash once more, and
    the page never reads them there); "Show raw requests" fetches them for the one plan, escaped as the view escapes
    them. A plan that isn't there is 404."""

    doc = pending()
    c = client(server)
    (item,) = c.get("/api/consent").json()["pending"]
    assert "raw_text" not in json.dumps(item)
    r = c.get(f"/api/consent/{DEP}/{doc['plan_hash']}/raw")
    assert r.status_code == 200, r.text
    # P6 T2: the requests of the plan gpubox ui rendered (what it applies), never the record's own copy of them
    assert r.json() == {"v": 1, "plan_hash": doc["plan_hash"], "raw_text": card_view.raw_text(doc)}
    for h in ("f" * 64, "not-a-hash"):
        gone = c.get(f"/api/consent/{DEP}/{h}/raw")
        assert (gone.status_code, gone.json()["error"]["code"]) == (404, "no-pending-plan"), h
    # not a record: damaged (fix 1, M2)
    consent.PendingPlan(DEP, "e" * 64).path.write_text("{not json", encoding="utf-8")
    bad = c.get(f"/api/consent/{DEP}/{'e' * 64}/raw")
    assert (bad.status_code, bad.json()["error"]["code"]) == (409, "damaged-record"), bad.text


def test_a_plan_that_ended_is_listed_no_more_and_has_no_raw_requests(server):
    """A superseded plan (main's rule: a newer plan of the same command replaces it) is listed no more: the poll lists
    the newer plan alone, and the old one's raw requests are 409 superseded, never a bug."""
    old = pending()
    new = pending(instance_type="ml.g6.xlarge")  # supersedes old
    c = client(server)
    (item,) = c.get("/api/consent").json()["pending"]
    assert item["plan_hash"] == new["plan_hash"]
    r = c.get(f"/api/consent/{DEP}/{old['plan_hash']}/raw")
    assert (r.status_code, r.json()["error"]["code"]) == (409, "superseded"), r.text


def test_damaged_records_are_listed_apart_and_the_rest_still_shows(server):
    """Task 17 review M-11, P6 salvage T2: one bad file never blanks the page. A record whose identity fields fail a
    check (consent.PendingPlan.check_record: an expiry that isn't a time, a deployment that isn't its folder) or that isn't a
    record at all goes under `damaged`, by its folder and file name and why, and nothing else of it is read. A record
    whose own plan an agent edited lists with Approve off and the plan-changed line; one whose render fails (gpubox's
    record of the deployment isn't JSON) with its fix (a bug's traceback ID) and a Retry. Every sound plan still
    lists, with its card. A listing renders one plan more at most (fix 1, M5), oldest first, so a few polls render
    them all."""
    good = pending()
    other, third, fourth, fifth, sixth = "other-0a1b2c", "third-0a1b2c", "fourth-0a1b2c", "fifth-0a1b2c", "sixth-0a1b2c"
    rewritten = file_plan(dep=other)
    unviewable = file_plan(dep=sixth)  # it renders, but gpubox's record of its last deploy isn't JSON: no card
    state.deployed_path(sixth).write_text("{not json", encoding="utf-8")
    edited = {**rewritten, "plan": {**rewritten["plan"], "instance_type": "ml.g6.xlarge"}}
    state.atomic_write_json(consent.PendingPlan(other, rewritten["plan_hash"]).path, edited)
    file_plan(dep=third)
    state.plan_path(third).write_text("{not json", encoding="utf-8")
    late = file_plan(dep=fourth)
    state.atomic_write_json(consent.PendingPlan(fourth, late["plan_hash"]).path, {**late, "expires_at": "not a time"})
    moved = file_plan(dep=fifth)
    state.atomic_write_json(consent.PendingPlan(fifth, moved["plan_hash"]).path, {**moved, "deployment": other})
    consent.PendingPlan(fifth, "e" * 64).path.write_text("{not json", encoding="utf-8")
    c = client(server)
    for _ in range(4):  # DEP, third and sixth each need a render: one a listing
        r = c.get("/api/consent")
        assert r.status_code == 200, r.text
    body = r.json()
    items = {i["deployment"]: i for i in body["pending"]}
    assert sorted(items) == sorted([DEP, other, third]) and items[DEP]["plan_hash"] == good["plan_hash"]
    assert items[DEP]["approvable"] and items[DEP]["card"] and items[DEP]["problem"] is None
    for dep in (other, third):
        assert not items[dep]["approvable"] and items[dep]["card"] is None, items[dep]
    assert (items[other]["problem"]["code"], items[other]["problem"]["retry"]) == ("plan-changed", False)
    assert items[other]["problem"]["fix"] == "ask your agent to plan again"
    assert items[other]["problem"]["cause"].endswith("no longer has the hash it was filed under")
    assert (items[third]["problem"]["code"], items[third]["problem"]["retry"]) == ("internal-error", True)
    assert "traceback ID" in items[third]["problem"]["fix"]
    (bug,) = [d for d in body["damaged"] if d["error"]["code"] != "damaged-record"]
    assert (bug["deployment"], bug["plan_hash"]) == (sixth, unviewable["plan_hash"])
    assert bug["error"]["code"] == "internal-error"
    assert "traceback ID" in bug["error"]["fix"]
    damaged = sorted((d["deployment"], d["plan_hash"], d["error"]["cause"]) for d in body["damaged"] if d is not bug)
    assert damaged == sorted(
        [
            (fifth, "e" * 64, consent.damaged_cause("it can't be read as a pending record")),
            (fifth, moved["plan_hash"], consent.damaged_cause("its deployment isn't the folder it is filed in")),
            (fourth, late["plan_hash"], "the pending record is damaged: its times aren't gpubox's timestamps"),
        ]
    )
    assert {d["error"]["fix"] for d in body["damaged"] if d is not bug} == {consent.DAMAGED_FIX}
    assert {(d["plan_hash"], d["refusable"]) for d in body["damaged"]} == {
        ("e" * 64, True),
        (moved["plan_hash"], True),
        (late["plan_hash"], True),
        (unviewable["plan_hash"], False),  # a sound record whose card can't be built: refused with its nonce
    }
    # Fix 1, M2: an approval or a Retry of a damaged record, or of a file that isn't a record, is 409 damaged-record
    junk, bad = f"/api/consent/{fifth}/{'e' * 64}", f"/api/consent/{fourth}/{late['plan_hash']}"
    for path, body in (
        (f"{junk}/retry", {}),
        (junk, {"approve": True, "nonce": "n"}),
        (bad, {"approve": True, "nonce": late["nonce"]}),
        (f"{bad}/retry", {}),
    ):
        r = post(c, server, path, body)
        assert (r.status_code, r.json()["error"]["code"]) == (409, "damaged-record"), (path, body)
    assert consent.PendingPlan(fourth, late["plan_hash"]).path.exists() and read_events(state.events_path(fourth)) == []
    # Fix 3, M-a: the person refuses one by its folder and file name (no nonce: none of it is believed); it goes
    for path, dep, h in ((junk, fifth, "e" * 64), (bad, fourth, late["plan_hash"])):
        r = post(c, server, path, {"approve": False, "nonce": ""})
        assert (r.status_code, r.json()["status"]) == (200, "refused"), r.text
        assert not consent.PendingPlan(dep, h).path.exists()
        (event,) = read_events(state.events_path(dep))
        assert (event["error"]["code"], event["detail"]) == ("refused", {"plan_hash": h, "via": "ui"})
    left = {d["plan_hash"] for d in c.get("/api/consent").json()["damaged"]}
    assert left == {moved["plan_hash"], unviewable["plan_hash"]}


# P6 salvage T2, section 3: gpubox ui renders each pending plan itself, once per (deployment, hash), and shows that
# render only: nothing of the record beyond its identity fields.


def _listing_of_a_fresh_ui() -> bytes:
    """GET /api/consent's body from a gpubox ui started for it (its own render cache, empty), then stopped."""
    srv = UiServer(0).start_in_thread()
    try:
        r = client(srv).get("/api/consent")
        assert r.status_code == 200, r.text
        return r.content
    finally:
        srv.stop()


def test_a_hand_edited_record_changes_nothing_the_page_shows(gpubox_home):
    """The brief's first T2 test, for the page: with the record's warnings removed, its idle_tail shrunk, its
    plan.resources rewritten or a `source` added, the page's item is byte-identical to the unedited run's."""
    from tests.integration.local.test_approve import HAND_EDITS, TAIL, WARNING

    targets.register(PlannedTarget(warnings=[WARNING], idle_tail=TAIL))
    try:
        rec = file_plan()
        path = consent.PendingPlan(DEP, rec["plan_hash"]).path
        unedited = _listing_of_a_fresh_ui()
        (item,) = json.loads(unedited)["pending"]
        assert item["approvable"] and item["warnings"] == [WARNING] and item["idle_tail"] == TAIL
        page = [x for s in item["card"]["sections"] for x in (s["line"], *s["items"])]
        assert f"  {card_text.warning_line(WARNING)}" in page and f"  {sm_card.idle_line(rec['plan'])}" in page
        for name, edit in HAND_EDITS.items():
            edited = json.loads(json.dumps(rec))
            edit(edited)
            state.atomic_write_json(path, edited)
            assert _listing_of_a_fresh_ui() == unedited, name
    finally:
        targets.unregister("sagemaker")


def test_the_page_renders_each_plan_once_however_often_it_polls(server):
    """The render cache: ten polls render each pending plan once (the stand-in counts its renders), so the 5 s poll
    calls neither AWS nor the Hub, and a decision uses the render the page showed. An entry goes when its plan ends:
    the same plan filed again is rendered afresh, once."""
    t = _registered(PlannedTarget())
    doc, other = pending(), file_plan(dep="other-0a1b2c")["plan"]
    before, c = t.renders, client(server)  # the two filings rendered once each, as the gate plans
    for _ in range(10):
        items = c.get("/api/consent").json()["pending"]
    assert [(i["plan_hash"], i["approvable"]) for i in items] == [(d["plan_hash"], True) for d in (doc, other)]
    assert t.renders - before == 2
    url = f"/api/consent/{DEP}/{doc['plan_hash']}"
    assert post(c, server, url, {"approve": False}).json()["status"] == "refused"  # the plan ends, and its render
    assert t.renders - before == 2
    again = pending()
    assert again["plan_hash"] == doc["plan_hash"]
    before = t.renders
    for _ in range(10):
        assert len(c.get("/api/consent").json()["pending"]) == 2
    assert t.renders - before == 1


def test_a_plan_whose_fresh_render_differs_keeps_approve_off(server):
    """Section 3: when the page's own render isn't the plan the agent filed (here the stand-in plans another price
    now), the item has no card and Approve off, with the plan-changed line ("ask your agent to plan again"), naming
    the field that differs (fix 1, M7), and an approval is 409 plan-changed: nothing claimed, the lock free. Fix 1,
    I2: the page's first finding writes the plan's one `consent failed plan-changed` event (via ui, fix "plan
    again"), so the agent's wait ends; polls, the approval and a Retry write none more, and N1: a Retry doesn't
    render a plan-changed plan again (only a failed render)."""
    t = _registered(PlannedTarget())
    doc = pending()
    t.fields["price_per_hour"] = {"usd": 9.99, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    c, url = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
    for _ in range(3):
        (item,) = c.get("/api/consent").json()["pending"]
    assert (item["approvable"], item["card"], item["account"], item["region"]) == (False, None, None, None)
    problem = item["problem"]
    assert (problem["code"], problem["fix"], problem["retry"]) == ("plan-changed", consent.PLAN_CHANGED_FIX, False)
    assert consent.PLAN_CHANGED_FIX == "ask your agent to plan again"
    cause = (
        f"the deploy plan your agent filed (plan {doc['plan_hash'][:12]}) isn't the plan gpubox renders for it now: "
        "its price_per_hour differs"
    )
    assert problem["cause"] == cause
    r = post(c, server, url, {"approve": True})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "plan-changed")
    before = t.renders
    r = post(c, server, f"{url}/retry", {})
    assert (r.status_code, r.json()["status"], t.renders) == (200, "failed", before)
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"
    (event,) = read_events(state.events_path(DEP))
    assert (event["phase"], event["status"], event["detail"]) == (
        "consent",
        "failed",
        {"plan_hash": doc["plan_hash"], "via": "ui"},
    )
    assert (event["error"]["code"], event["error"]["cause"], event["error"]["fix"]) == (
        "plan-changed",
        cause,
        "plan again",
    )
    consent.ApplyLock(DEP).acquire().release()


class FlakyTarget(PlannedTarget):
    """A stand-in whose render fails while `down` is set, as a real one does without credentials or with the Hub down
    (a GpuboxError with its fix), and works again once the test clears it."""

    def __init__(self):
        super().__init__()
        self.down = False

    def plan(self, ctx):
        if self.down:
            self.renders += 1
            raise GpuboxError("preflight", "no-credentials", "no AWS credentials were found", "run aws sso login")
        return super().plan(ctx)


def test_a_failed_render_shows_its_fix_and_retry_renders_it_again(server):
    """Section 3: a failed render is kept (the poll doesn't retry it on its own) and shows its fix with Retry, Approve
    off; an approval answers the render's error. Retry (POST .../retry) renders a failed plan again; a render that
    worked isn't redone."""
    t = _registered(FlakyTarget())
    doc = pending()
    t.down = True
    c, url = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
    for _ in range(3):
        (item,) = c.get("/api/consent").json()["pending"]
    assert t.renders == 2  # the filing's render, then one that failed
    problem = item["problem"]
    assert (problem["code"], problem["cause"], problem["fix"], problem["retry"]) == (
        "no-credentials",
        "no AWS credentials were found",
        "run aws sso login",
        True,
    )
    assert (item["approvable"], item["card"]) == (False, None)
    r = post(c, server, url, {"approve": True})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "no-credentials")
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"
    consent.ApplyLock(DEP).acquire().release()
    raw = c.get(f"{url}/raw")  # no render, no raw requests: never the record's own
    assert (raw.status_code, raw.json()["error"]["code"]) == (400, "no-credentials")
    r = post(c, server, f"{url}/retry", {})
    assert (r.status_code, r.json()["status"], t.renders) == (200, "failed", 3)
    t.down = False
    r = post(c, server, f"{url}/retry", {})
    assert (r.status_code, r.json()["status"], t.renders) == (200, "rendered", 4)
    (item,) = c.get("/api/consent").json()["pending"]
    assert item["approvable"] and item["card"] and item["problem"] is None and t.renders == 4
    assert post(c, server, f"{url}/retry", {}).json()["status"] == "rendered" and t.renders == 4
    assert _deny_code(post(c, server, f"/api/consent/{DEP}/{'f' * 64}/retry", {})) == (404, "no-pending-plan")
    assert _deny_code(post(c, server, f"/api/consent/{DEP}/not-a-hash/retry", {})) == (404, "no-pending-plan")
    assert post(c, server, url, {"approve": False}).status_code == 200
    late = pending(now=datetime.now(timezone.utc) - timedelta(minutes=31))
    assert _deny_code(post(c, server, f"/api/consent/{DEP}/{late['plan_hash']}/retry", {})) == (409, "expired")


def _deny_code(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


class SlowTarget(PlannedTarget):
    """A stand-in whose render waits, once `gate` is set, until the test opens it: a render that takes a while, as
    one that reads AWS and the Hub does."""

    def __init__(self):
        super().__init__()
        self.gate: threading.Event | None = None
        self.entered = threading.Event()

    def plan(self, ctx):
        if self.gate is not None:
            self.entered.set()
            assert self.gate.wait(20), "the test never opened the gate"
        return super().plan(ctx)


def test_two_requests_at_once_render_a_plan_once(server):
    """Two listings at once (two tabs) never render one plan twice, and the second never waits on the first's render
    (fix 1, M5): it answers at once, the plan listed unrendered. A request that needs the render (the raw requests,
    a decision) waits for the one in progress and gets it."""
    t = _registered(SlowTarget())
    doc = pending()
    t.gate, before, got, raw = threading.Event(), t.renders, [], []

    def poll() -> None:
        got.append(client(server).get("/api/consent").json()["pending"])

    first = threading.Thread(target=poll)
    first.start()
    assert t.entered.wait(20)
    poll()  # the second listing, while the first one renders
    url = f"/api/consent/{DEP}/{doc['plan_hash']}/raw"
    waiter = threading.Thread(target=lambda: raw.append(client(server).get(url)))
    waiter.start()
    time.sleep(0.5)  # the raw request is waiting for the first listing's render by now
    t.gate.set()
    for p in (first, waiter):
        p.join(30)
    assert t.renders - before == 1
    assert [[(i["rendered"], i["approvable"]) for i in items] for items in got] == [[(False, False)], [(True, True)]]
    assert raw[0].status_code == 200 and "raw_text" in raw[0].json()


def test_a_post_without_sec_fetch_site_is_refused(server):
    c = client(server)
    r = c.post(
        "/api/consent/x-0a1b2c/" + "a" * 64,
        json={"approve": False, "nonce": "x"},
        headers={"origin": f"http://127.0.0.1:{server.launch.port}", CSRF_HEADER: server.launch.csrf},
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "sec-fetch-site-required"
    fix = r.json()["error"]["fix"]
    # Task 17 review M-9: any local process holding the token can set the header; the boundary is the token
    assert "current browser" in fix and "the gpubox page sends it; other pages can't" in fix and "scripts" not in fix


def test_the_damaged_listing_is_capped(server):
    """Fix 4, N-1 and Nit 1: forty damaged records (an agent's loop of bad files) list the first DAMAGED_SHOWN, each
    with its Refuse, and count the rest in `damaged_more`, beside the real plan, which lists and renders as ever."""
    rec = pending()
    folder = state.pending_dir(DEP)
    for i in range(40):
        state.atomic_write_json(folder / f"{i + 1:064x}.json", {**rec, "deployment": "other-0a1b2c"})
    body = client(server).get("/api/consent").json()
    assert len(body["damaged"]) == consent.DAMAGED_SHOWN < 40 and body["damaged_more"] == 40 - consent.DAMAGED_SHOWN
    assert all(d["refusable"] for d in body["damaged"])
    (item,) = body["pending"]
    assert item["plan_hash"] == rec["plan_hash"] and item["approvable"], item


def test_the_consent_item_schema_is_pinned(server):
    """Finding 10/42: one test pins the item every consumer reads (the T2 e2e tests, the page): its keys, and a card
    of sections and a recap. P6 salvage: no source, binding, boundary or selectors."""
    from gpubox.ui.consent_routes import CONSENT_ITEM_KEYS

    pending()
    body = client(server).get("/api/consent").json()
    (item,) = body["pending"]
    assert set(body) == {"v", "pending", "damaged", "damaged_more"} and body["damaged_more"] == 0
    assert set(item) >= CONSENT_ITEM_KEYS, CONSENT_ITEM_KEYS - set(item)
    assert "problem" in CONSENT_ITEM_KEYS and item["problem"] is None  # P6 T2: a failed render's fix, else None
    assert not set(item) & {"view", "source", "boundary", "matches", "agent_plan_hash", "replaces", "selectors"}
    assert set(item["card"]) == {"sections", "recap"}
    assert item["account"] == "123456789012" and item["region"] == "us-east-1"


def test_a_proxy_post_still_works_with_the_header(server):
    """The new Guard rule covers the invoke proxy too: tests/integration/local/test_ui_proxy.py's _headers() sends
    the header, and without it a proxy POST is refused before it reaches the deployment."""
    from tests.integration.local.test_ui_proxy import _headers

    assert _headers(server).get("sec-fetch-site") == "same-origin"
    bare = {k: v for k, v in _headers(server).items() if k != "sec-fetch-site"}
    r = client(server).post(f"/api/d/{DEP}/invoke", content=b"{}", headers=bare)
    assert r.status_code == 403 and r.json()["error"]["code"] == "sec-fetch-site-required"


def test_gpubox_ui_never_takes_a_forwarded_peer_or_scheme(gpubox_home, monkeypatch):
    """te Task 8 review I1: uvicorn trusts X-Forwarded-For and X-Forwarded-Proto from FORWARDED_ALLOW_IPS (by default
    the loopbacks, which every local process shares), so request.client could be rewritten by any of them. gpubox ui
    serves with proxy_headers off and no forwarded-allow address, whatever the environment says (the namespace test
    in test_ui_exposed sends the spoofed headers to an exposed bind)."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    srv = UiServer(0)
    try:
        cfg = srv.server.config
        assert (cfg.proxy_headers, cfg.forwarded_allow_ips) == (False, [])
        cfg.load()
        assert not isinstance(cfg.loaded_app, ProxyHeadersMiddleware)
    finally:
        for s in srv.socks:
            s.close()


def test_stale_changed_and_expired_plans_are_refused(server):
    old = pending(now=datetime.now(timezone.utc) - timedelta(minutes=31))
    c = client(server)
    r = post(c, server, f"/api/consent/{DEP}/{old['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "expired"
    first = pending(instance_type="ml.g6.xlarge")
    cur = pending()  # supersedes `first`
    r = post(c, server, f"/api/consent/{DEP}/{first['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "superseded"
    path = consent.PendingPlan(DEP, cur["plan_hash"]).path
    rec = json.loads(path.read_text())
    rec["plan"]["instance_type"] = "ml.g6.xlarge"
    path.write_text(json.dumps(rec))
    r = post(c, server, f"/api/consent/{DEP}/{cur['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "plan-changed"


def test_refusing_in_the_ui(server):
    doc = pending()
    r = post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": False})
    assert r.status_code == 200 and r.json()["status"] == "refused"
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    assert read_events(state.events_path(DEP))[-1]["error"]["code"] == "refused"


def test_bad_bodies_and_paths(server):
    c = client(server)
    assert post(c, server, f"/api/consent/{DEP}/{'a' * 64}", {"approve": "yes"}).status_code == 400
    assert post(c, server, f"/api/consent/{DEP}/not-a-hash", {"approve": True}).status_code == 404
    gone = post(c, server, f"/api/consent/{DEP}/{'a' * 64}", {"approve": True, "nonce": "0" * 32})
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "no-pending-plan"


def test_a_decision_without_the_nonce_is_a_bad_request(server):
    """Design 5.4 step 7: every approval (and refusal) carries the nonce the page was given."""
    doc = pending()
    c = client(server)
    page = {"origin": f"http://127.0.0.1:{server.launch.port}", CSRF_HEADER: server.launch.csrf}
    page["sec-fetch-site"] = "same-origin"
    for body in ({"approve": True}, {"approve": False}, {"approve": True, "nonce": 7}):
        r = c.post(f"/api/consent/{DEP}/{doc['plan_hash']}", json=body, headers=page)
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad-request", body
        assert r.json()["error"]["cause"] == 'the body must be {"approve": true|false, "nonce": "..."}'
    r = c.post(f"/api/consent/{DEP}/{doc['plan_hash']}", content=b'{"approve": true', headers=page)  # not JSON
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad-request"
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"


def test_a_stale_tab_can_neither_approve_nor_refuse(server):
    doc = pending()
    c, path = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
    for approve in (True, False):
        r = post(c, server, path, {"approve": approve, "nonce": "0" * 32})
        assert r.status_code == 409 and r.json()["error"]["code"] == "stale-nonce", approve
    assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "pending"
    consent.ApplyLock(DEP).acquire().release()  # released after the stale claim


def test_the_consent_list_carries_the_nonce(server):
    """Each item has what the page approves with: the record's nonce (design 5.4 step 7)."""
    doc = pending()
    (item,) = client(server).get("/api/consent").json()["pending"]
    assert item["nonce"] == consent.PendingPlan(DEP, doc["plan_hash"]).load()["nonce"]


def test_cli_ui_without_a_tty_refuses_and_prints_no_token(gpubox_home):
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "ui", "--port", "0"],
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "HOME": str(gpubox_home), "BROWSER": "true"},
        capture_output=True,
        timeout=30,
    )
    assert p.returncode == 10 and b"no-tty" in p.stderr
    assert b"token=" not in p.stdout + p.stderr


def test_cli_ui_without_a_tty_says_what_it_checks(gpubox_home):
    """Minor 8: the refusal names the check (a TTY), not who may start it."""
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "ui", "--port", "0", "--json"],
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "HOME": str(gpubox_home), "BROWSER": "true"},
        capture_output=True,
        timeout=30,
    )
    err = json.loads(p.stdout)["error"]
    assert (err["class"], err["code"]) == ("preflight", "no-tty")
    assert err["cause"] == "gpubox ui needs an interactive terminal (stdin is not a TTY)"


def test_cli_ui_listens_on_port_8000_by_default():
    """Human, 2026-10-13: "for gpubox, use default port 8000". Read from the parsed option and the help, never by
    binding 8000, which a parallel run or the machine may hold; --port 0 still picks a free port."""
    from typer.main import get_command
    from typer.testing import CliRunner

    from gpubox.cli import app

    ui = get_command(app).commands["ui"]  # pyrefly: ignore[missing-attribute]  the root is a click Group
    assert next(p for p in ui.params if p.name == "port").default == 8000
    r = CliRunner().invoke(app, ["ui", "--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
    assert r.exit_code == 0, r.output
    assert "[default: 8000]" in r.output and "0 picks a free one" in r.output and "127.0.0.1" in r.output


def test_cli_ui_on_a_busy_port_is_a_classified_error_not_a_bug(gpubox_home):
    """Minor 7: the port is taken, so gpubox ui exits preflight/port-in-use (10), not as an internal error (1). With
    8000 the default, the fix names --port: another port, or 0 for a free one."""
    busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    master, slave = os.openpty()  # the TTY check comes first
    try:
        p = subprocess.run(
            [sys.executable, "-m", "gpubox", "ui", "--port", str(port), "--json"],
            cwd=REPO,
            stdin=slave,
            stdout=subprocess.PIPE,
            stderr=slave,
            env={**os.environ, "HOME": str(gpubox_home), "BROWSER": "true"},
            timeout=30,
        )
    finally:
        os.close(slave)
        os.close(master)
        busy.close()
    err = json.loads(p.stdout)["error"]
    assert p.returncode == 10, p.stdout
    assert (err["class"], err["code"]) == ("preflight", "port-in-use")
    assert err["cause"] == f"port {port} is in use"
    assert err["fix"] == "pass --port <n> for another port, or --port 0 for a free one"


def test_cli_ui_on_a_tty_serves_and_keeps_the_token_out_of_argv(gpubox_home, tmp_path):
    argv_file, browser = tmp_path / "argv.txt", tmp_path / "browser.sh"
    browser.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {argv_file}\n')
    browser.chmod(0o700)
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", "--port", "0"],
        cwd=REPO,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "HOME": str(gpubox_home), "BROWSER": str(browser)},
        close_fds=True,
    )
    os.close(slave)
    try:
        buf, link, deadline = b"", None, time.time() + 30
        while link is None and time.time() < deadline:
            if select.select([master], [], [], 0.2)[0]:
                buf += os.read(master, 4096)
                # the whole line: a pty read can end mid-token, and a cut token is a 401, not this launch's link
                link = re.search(rb"(http://127\.0\.0\.1:\d+)/\?token=([A-Za-z0-9_-]+)\r?\n", buf)
        assert link, buf.decode(errors="replace")
        with httpx.Client(base_url=link[1].decode(), timeout=10) as c:
            assert c.get(f"/?token={link[2].decode()}").status_code == 200
            assert c.get("/api/consent").json()["pending"] == []
        while not argv_file.exists() and time.time() < deadline:
            time.sleep(0.1)
        opened = argv_file.read_text()
        assert "token=" not in opened and opened.startswith("file://")
        redirect = Path(opened.strip()[len("file://") :])
        assert (redirect.stat().st_mode & 0o777) == 0o600 and link[2].decode() in redirect.read_text(encoding="utf-8")
        assert redirect.parent.resolve() == (gpubox_home / ".gpubox").resolve()  # main's: in the private state root
    finally:
        p.send_signal(signal.SIGINT)
        assert p.wait(15) == 0
        os.close(master)


class LocalTarget(PlannedTarget):
    """A real implementation of the Target protocol that touches no cloud (it fakes no AWS, Hub or k8s response): it
    plans offline (PlannedTarget), so gpubox ui renders its plans again, and it exercises the UI's apply path."""

    def __init__(self, fail: Exception | None = None):
        super().__init__()
        self.started, self.release, self.fail = threading.Event(), threading.Event(), fail

    def apply(self, plan, approval, emit):
        emit.emit("create-endpoint", "started", {})
        self.started.set()
        self.release.wait(20)
        if self.fail:
            raise self.fail
        emit.emit("ready", "succeeded", {})
        return {}

    def teardown(self, plan, approval, emit):
        return {}


def _registered(target):
    targets.register(target)
    return target


def _wait_gone(path, s=15):
    deadline = time.time() + s
    while path.exists() and time.time() < deadline:
        time.sleep(0.1)
    return not path.exists()


def _lock_released(dep, s=10) -> bool:
    """Whether the apply lock can be taken within `s` seconds: the apply thread writes its `failed` event and consumes
    the plan before its `finally` releases the lock, so a test that saw either polls the acquire instead of trying once.
    Any error but `applying` (the lock held) is raised as it is."""
    deadline = time.monotonic() + s
    while True:
        try:
            consent.ApplyLock(dep).acquire().release()
            return True
        except GpuboxError as e:
            if e.code != "applying":
                raise
            if time.monotonic() > deadline:
                return False
        time.sleep(0.05)


def test_ui_apply_claims_the_plan_and_refuse_is_refused(server):
    t = _registered(LocalTarget())
    try:
        doc = pending()
        c, path = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
        assert post(c, server, path, {"approve": True}).status_code == 202
        assert t.started.wait(10)
        item = c.get("/api/consent").json()["pending"][0]
        assert item["status"] == "applying" and not item["approvable"] and item["card"] is None
        r = post(c, server, path, {"approve": False})
        assert r.status_code == 409 and r.json()["error"]["code"] == "applying"
        t.release.set()
        assert _wait_gone(consent.PendingPlan(DEP, doc["plan_hash"]).path)
        evs = [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))]
        assert (
            ("consent", "succeeded") in evs and evs[-1] == ("ready", "succeeded") and ("consent", "failed") not in evs
        )
    finally:
        targets.unregister("sagemaker")


class SeeingTarget(LocalTarget):
    """LocalTarget that keeps the Approval its apply was handed."""

    def apply(self, plan, approval, emit):
        self.approval = approval
        return super().apply(plan, approval, emit)


def test_a_ui_apply_uses_the_plan_up_and_a_second_decision_is_404(server):
    """Design 5.4 steps 11 and 12: once the apply ends the plan is used up (its record goes), so the same decision
    again finds no pending plan: 404, nothing claimed (P6 salvage: no replay log)."""
    t = _registered(SeeingTarget())
    t.release.set()
    try:
        doc = pending()
        rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
        c, url, path = (
            client(server),
            f"/api/consent/{DEP}/{doc['plan_hash']}",
            consent.PendingPlan(DEP, doc["plan_hash"]).path,
        )
        assert post(c, server, url, {"approve": True}).status_code == 202
        assert _wait_gone(path)
        assert (t.approval.via, t.approval.plan_hash) == ("ui", doc["plan_hash"])
        for w in list(APPLIES):  # the apply's thread releases the lock as it ends
            w.join(10)
        for approve in (True, False):
            r = post(c, server, url, {"approve": approve, "nonce": rec["nonce"]})
            assert (r.status_code, r.json()["error"]["code"]) == (404, "no-pending-plan"), approve
        consent.ApplyLock(DEP).acquire().release()  # never taken for the second decision
    finally:
        targets.unregister("sagemaker")


def _aside(dep: str) -> Path:
    pdir = state.dep_dir(dep) / "pending"
    return pdir.with_name("pending.aside")


class LockingTarget(LocalTarget):
    """LocalTarget whose apply moves the plan's pending folder aside and leaves a file in its place, for real, so
    using the plan up (deleting its record under the pending-dir lock) fails once the apply is done, as a disk fault
    or another process would make it."""

    def apply(self, plan, approval, emit):
        pdir = state.pending_dir(plan["deployment"])
        pdir.rename(_aside(plan["deployment"]))
        pdir.write_text("not a folder\n")
        return super().apply(plan, approval, emit)


def test_the_apply_lock_goes_even_when_using_the_plan_up_fails(server, capfd):
    """Task 11 re-review: run_claimed's finally releases the apply lock (and forgets the thread) even if consume
    raises. Here the record can't be reached for real (a file stands where its folder was): the lock is free after,
    the traceback goes to gpubox ui's stderr under a traceback ID, and the record stays claimed, so it is never
    applied again."""
    t = _registered(LockingTarget())
    t.release.set()
    try:
        doc = pending()
        try:
            r = post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
            assert r.status_code == 202
            for w in list(APPLIES):
                w.join(15)
        finally:
            pdir = state.dep_dir(DEP) / "pending"
            if _aside(DEP).exists():
                pdir.unlink()
                _aside(DEP).rename(pdir)
        assert not [w for w in APPLIES if w.is_alive()] and not APPLIES
        consent.ApplyLock(DEP).acquire().release()  # released
        assert "gpubox ui: internal error" in capfd.readouterr().err
        assert consent.PendingPlan(DEP, doc["plan_hash"]).load()["status"] == "applying"  # claimed: never applied again
    finally:
        targets.unregister("sagemaker")


@pytest.mark.parametrize(
    "fail,cls",
    [
        (GpuboxError("capacity", "InsufficientCapacity", "no capacity", "try later"), "capacity"),
        (RuntimeError("a bug"), "internal"),
    ],
)
def test_ui_apply_failure_is_terminal_and_consumes_the_plan(server, fail, cls):
    t = _registered(LocalTarget(fail=fail))
    t.release.set()
    try:
        doc = pending()
        assert (
            post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True}).status_code == 202
        )
        assert _wait_gone(consent.PendingPlan(DEP, doc["plan_hash"]).path)
        deadline = time.time() + 10
        while time.time() < deadline and read_events(state.events_path(DEP))[-1]["status"] != "failed":
            time.sleep(0.1)
        last = read_events(state.events_path(DEP))[-1]
        assert (last["phase"], last["status"], last["error"]["class"]) == ("ready", "failed", cls)
        assert _lock_released(DEP)  # the lock was released (after the event: the thread's finally comes last)
    finally:
        targets.unregister("sagemaker")


class LoopingTarget(LocalTarget):
    """Like LocalTarget, but its apply waits inside a real SageMaker phase (Phases.run) until something ends it."""

    def apply(self, plan, approval, emit):
        from gpubox.phases import Phases

        with Phases(emit).run("model-load"):
            self.started.set()
            while True:
                time.sleep(0.05)


def test_a_ui_apply_thread_ends_with_one_terminal_event_when_the_ui_hangs_up(server):
    """Final review item 4: on SIGHUP or SIGTERM gpubox ui interrupts its running apply threads (the same
    terminal.interrupt_threads its handler calls), so each ends as a CLI apply does: its phase's one failed event, the
    pending plan consumed and the lock released, and an agent's follow ends."""
    t = _registered(LoopingTarget())
    try:
        doc = pending()
        assert (
            post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True}).status_code == 202
        )
        assert t.started.wait(10)
        running = [w for w in list(APPLIES) if w.is_alive()]
        assert len(running) == 1 and terminal.interrupt_threads(running) == 1
        running[0].join(15)
        assert not running[0].is_alive()
        failed = [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("model-load", "interrupted")], failed
        assert _wait_gone(consent.PendingPlan(DEP, doc["plan_hash"]).path)
        consent.ApplyLock(DEP).acquire().release()
    finally:
        targets.unregister("sagemaker")


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_gpubox_ui_stops_cleanly_on_a_hangup(gpubox_home, tmp_path, sig):
    """gpubox ui under SIGHUP (its terminal closed) or SIGTERM stops as on Ctrl-C: it exits 0 and removes its 0600
    redirect page (the default SIGHUP action would leave the page, with its token, behind)."""
    browser = tmp_path / "browser.sh"
    browser.write_text("#!/bin/sh\nexit 0\n")
    browser.chmod(0o700)
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", "--port", "0"],
        cwd=REPO,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "HOME": str(gpubox_home), "BROWSER": str(browser)},
        close_fds=True,
    )
    os.close(slave)
    try:
        buf, deadline = b"", time.time() + 30
        while b"?token=" not in buf and time.time() < deadline:
            if select.select([master], [], [], 0.2)[0]:
                buf += os.read(master, 4096)
        port = re.search(rb"127\.0\.0\.1:(\d+)/", buf)
        assert port, buf.decode(errors="replace")
        page = gpubox_home / ".gpubox" / f"ui-{port[1].decode()}.html"
        while not page.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert page.exists()
        p.send_signal(sig)
        assert p.wait(15) == 0
        assert not page.exists()
    finally:
        if p.poll() is None:
            p.kill()
        os.close(master)


def test_the_page_follows_the_deployed_contract(server, tmp_path):
    from gpubox.contracts import catalog
    from tests.harness.helpers import deployed

    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path), "account": "123456789012"}
    )
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict())
    c = client(server)
    d = c.get(f"/api/d/{DEP}/playground").json()
    assert d["engine"] == "vllm" and d["takes_route"] is True
    assert [r["path"] for r in d["routes"]] == ["/v1/chat/completions", "/v1/completions"]
    assert d["routes"][0]["stream"] is True and d["routes"][0]["example"] == "chat.json"
    ex = c.get(f"/api/d/{DEP}/examples/chat.json")
    assert ex.status_code == 200 and json.loads(ex.content)["messages"]
    assert c.get(f"/api/d/{DEP}/examples/../../etc/passwd").status_code == 404
    assert c.get(f"/api/d/{DEP}/examples/image.png").status_code == 404  # not one of this contract's examples
    csp = c.get(f"/d/{DEP}/playground").headers["content-security-policy"]
    assert "img-src 'self' data: blob:" in csp and "media-src blob:" in csp


def test_the_page_gets_its_cap_and_route_aliases_and_the_consent_page_no_media_sources(server, tmp_path):
    """Task 17 fix round 1: the playground names the request cap the page holds a file to (M1) and each route's
    aliases (N1: Ray's /predict), an encoded traversal never reaches an example (N4: httpx collapses a plain ../ before
    it is sent), and only the deployment page's CSP takes blob: images and audio (N5)."""
    from gpubox.contracts import catalog
    from gpubox.invoke import MAX_BODY
    from tests.harness.helpers import deployed

    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path), "account": "123456789012"}
    )
    deployed(DEP, contract=catalog.load().contract("text-to-speech", "ray", deployment=DEP).to_dict())
    c = client(server)
    d = c.get(f"/api/d/{DEP}/playground").json()
    assert d["max_body"] == MAX_BODY == 6_291_456
    assert [(r["path"], r["aliases"]) for r in d["routes"]] == [
        ("/v1/audio/speech", ["/predict"]),
        ("/pipeline/text-to-speech", []),
    ]
    for name in ("..%2F..%2Fetc%2Fpasswd", "..%2Fcatalog.json", "%2e%2e", "%2E%2E", ".hidden", "speech-hf.json%00"):
        r = c.get(f"/api/d/{DEP}/examples/{name}")
        assert r.status_code == 404 and r.content != catalog.load().example("speech-hf.json"), name
    for name in ("%2e%2e", ".hidden", "speech-hf.json%00", "SPEECH-HF.JSON"):  # these reach the route, which refuses
        assert c.get(f"/api/d/{DEP}/examples/{name}").json()["error"]["code"] == "no-example", name
    assert c.get(f"/api/d/{DEP}/examples/speech-hf.json").status_code == 200
    consent_csp, page_csp = (c.get(p).headers["content-security-policy"] for p in ("/approve", f"/d/{DEP}/playground"))
    assert "img-src 'self' data:;" in consent_csp and "blob:" not in consent_csp and "media-src" not in consent_csp
    assert "img-src 'self' data: blob:; media-src blob:;" in page_csp


def test_a_tei_page_takes_no_route(server, tmp_path):
    from gpubox.contracts import catalog
    from tests.harness.helpers import deployed

    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path), "account": "123456789012"}
    )
    deployed(DEP, contract=catalog.load().contract("embeddings", "tei", deployment=DEP).to_dict())
    d = client(server).get(f"/api/d/{DEP}/playground").json()
    assert d["takes_route"] is False and [r["path"] for r in d["routes"]] == ["/embed"]


def test_a_media_routes_example_comes_as_its_bytes_with_its_type(server, tmp_path):
    """The picker lists the routes the page can send, each once: a Ray alias (/predict) and a proxy-only route (TEI's
    /v1/embeddings above) are left out. A raw-media example is its catalog bytes with its type (the page sends it as a
    file), a form with its boundary; one the contract doesn't list is 404 no-example, and an unknown deployment is
    refused as the page's other calls are."""
    from gpubox.contracts import catalog
    from gpubox.contracts.catalog import MULTIPART_CONTENT_TYPE
    from tests.harness.helpers import deployed

    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path), "account": "123456789012"}
    )
    cat = catalog.load()
    deployed(DEP, contract=cat.contract("automatic-speech-recognition", "ray", deployment=DEP).to_dict())
    c = client(server)
    d = c.get(f"/api/d/{DEP}/playground").json()
    assert (d["engine"], d["takes_route"]) == ("ray", True)
    assert [(r["path"], r["media"][0], r["example"], r["stream"]) for r in d["routes"]] == [
        ("/pipeline/automatic-speech-recognition", "audio/wav", "audio.wav", False),
        ("/v1/audio/transcriptions", "multipart/form-data", "transcription.multipart", False),
    ]
    wav = c.get(f"/api/d/{DEP}/examples/audio.wav")
    assert (wav.status_code, wav.headers["content-type"], wav.content) == (200, "audio/wav", cat.example("audio.wav"))
    assert wav.headers["cache-control"] == "no-store"
    form = c.get(f"/api/d/{DEP}/examples/transcription.multipart")
    assert form.status_code == 200 and form.headers["content-type"] == MULTIPART_CONTENT_TYPE
    none = c.get(f"/api/d/{DEP}/examples/chat.json")
    assert (none.status_code, none.json()["error"]["code"]) == (404, "no-example")
    other = c.get("/api/d/nothing-here-000000/examples/audio.wav")
    assert (other.status_code, other.json()["error"]["code"]) == (404, "unknown-deployment")


def test_the_pages_stream_takes_a_slot_of_the_servers_limits_before_any_aws_call(server, tmp_path):
    """A "stream": true body on a vLLM streaming route goes out as a stream, in a stream slot of the server's one
    Limits, which /r/'s streams count in too: full, it is 429 proxy-busy with Retry-After, as the page's error, before
    any AWS call; past it the session is next (no credentials here), and the slot is released. A body that doesn't
    stream (stream false, or not a JSON object) is a buffered call, and takes none."""
    import contextlib

    from gpubox.contracts import catalog
    from gpubox.invoke import PROXY_STREAMS
    from gpubox.ui.playground import ATTRS_HEADER
    from tests.harness.helpers import deployed

    state.put_deployment(
        DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path), "account": "123456789012"}
    )
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    c, path, limits = client(server), f"/api/d/{DEP}/invoke", server.server.config.app.state.limits
    chat = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    route = {ATTRS_HEADER: "route=/v1/completions"}
    r = post(c, server, path, chat, **route)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "no-credentials")
    assert limits.held[DEP, "stream"] == 0  # released when the session failed
    with contextlib.ExitStack() as held:
        for _ in range(PROXY_STREAMS):
            held.enter_context(limits.enter(DEP, "stream"))
        busy = post(c, server, path, chat, **route)
        err = busy.json()["error"]
        assert (busy.status_code, err["code"], busy.headers["retry-after"]) == (429, "proxy-busy", "1")
        assert set(err) == {"class", "code", "cause", "fix", "logs_tail"} and "retry" in err["cause"]
        for body in ({**chat, "stream": False}, [chat]):
            r = post(c, server, path, body, **route)
            assert (r.status_code, r.json()["error"]["code"]) == (403, "no-credentials"), body
    assert limits.held[DEP, "stream"] == 0


def _events_there() -> Path:
    """DEP's events file, there to be made read-only."""
    path = state.events_path(DEP)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file anyway")
def test_an_approval_that_fails_before_its_claim_for_any_reason_frees_the_apply_lock(server):
    """B1's rule for any failure before the apply starts: an events file gpubox can't write (made read-only here)
    fails the approval as a bug does (500, under a traceback ID). The event comes before the claim, so the record is
    still pending, and the apply lock goes with the error, so the person approves again once the file can be written
    (before, only a GpuboxError released it)."""
    t = _registered(LocalTarget())
    t.release.set()
    try:
        doc = pending()
        h, events = doc["plan_hash"], _events_there()
        c, url = client(server), f"/api/consent/{DEP}/{h}"
        events.chmod(0o444)
        try:
            r = post(c, server, url, {"approve": True})
        finally:
            events.chmod(0o644)
        assert (r.status_code, r.json()["error"]["class"]) == (500, "internal"), r.json()
        assert consent.PendingPlan(DEP, h).load()["status"] == "pending" and not t.started.is_set()
        consent.ApplyLock(DEP).acquire().release()  # released
        assert post(c, server, url, {"approve": True}).status_code == 202
        assert _wait_gone(consent.PendingPlan(DEP, h).path)
    finally:
        targets.unregister("sagemaker")


# Task 12 re-review 5, N5: pytest's threadexception plugin takes threading.excepthook, so a worker thread that dies
# never reaches stderr, and only a warning says so: as an error, that warning fails the test.
THREADS_END_CLEANLY = pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")


def _approved_and_ended(server, h: str) -> None:
    assert post(client(server), server, f"/api/consent/{DEP}/{h}", {"approve": True}).status_code == 202
    for w in list(APPLIES):
        w.join(60)
    assert not APPLIES, "the apply thread is still running"


def _ends(e: dict) -> bool:
    return e["status"] == "failed" or (e["phase"], e["status"]) == ("ready", "succeeded")


class BadErrorTarget(LocalTarget):
    """A target with a bug: its error can't be an event (an empty code), so terminal.end_failed raises."""

    def apply(self, plan, approval, emit):
        emit.emit("create-endpoint", "started", {})
        raise GpuboxError("capacity", "", "no capacity", "try later")


@THREADS_END_CLEANLY
def test_a_ui_apply_whose_end_failed_raises_still_ends_its_thread_cleanly(server, capfd):
    """run_claimed catches what terminal.end_failed raises: it goes to gpubox ui's stderr redacted, under a traceback
    ID, through the internal-error path, never Python's thread hook; the run still ends with one terminal event (that
    bug's, with its traceback ID), and the plan is used up and the lock released."""
    _registered(BadErrorTarget())
    try:
        doc = pending()
        _approved_and_ended(server, doc["plan_hash"])
        assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
        consent.ApplyLock(DEP).acquire().release()
    finally:
        targets.unregister("sagemaker")
    err = capfd.readouterr().err
    assert "gpubox ui: internal error" in err, err  # never Python's thread hook: THREADS_END_CLEANLY
    evs = read_events(state.events_path(DEP))
    ended = [e for e in evs if _ends(e)]
    assert [(e["phase"], e["error"]["code"]) for e in ended] == [("ready", "internal-error")], evs
    assert ended[0]["detail"]["traceback_id"] in err


class SlowLocalTarget(SlowTarget, LocalTarget):
    """SlowTarget's render, LocalTarget's apply."""

    def __init__(self):
        LocalTarget.__init__(self)
        self.gate, self.entered = None, threading.Event()


def test_a_plan_refused_while_the_page_renders_it_is_never_claimed(server):
    """An approval renders the plan first (no poll came before it) and claims only after; a plan that ended meanwhile
    (refused in gpubox approve) is gone, so the claim is no-pending-plan: nothing applied, no consent event of the
    page's, the apply lock free (Task 17 re-review N3-5)."""
    t = _registered(SlowLocalTarget())
    doc = pending()
    rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    t.gate, c, got = threading.Event(), client(server), []
    url, body = f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True, "nonce": rec["nonce"]}
    approving = threading.Thread(target=lambda: got.append(post(c, server, url, body)))
    approving.start()
    assert t.entered.wait(20)
    consent.PendingPlan(DEP, doc["plan_hash"]).refuse(via="approve")
    t.gate.set()
    approving.join(30)
    (r,) = got
    assert (r.status_code, r.json()["error"]["code"]) == (404, "no-pending-plan") and not t.started.is_set()
    consent.ApplyLock(DEP).acquire().release()
    assert [(e["phase"], e["error"]["code"]) for e in read_events(state.events_path(DEP))] == [("consent", "refused")]


# Salvage T2 fix round 1 (t2-review.md): I1, M1, M3, M4, M5.


class TornTarget(LocalTarget):
    """LocalTarget that notes a teardown too: which entry point a claimed plan reached."""

    def __init__(self):
        super().__init__()
        self.torn: list[str] = []

    def teardown(self, plan, approval, emit):
        self.torn.append(plan["command"])
        return {}


def test_a_record_whose_command_changed_since_the_page_rendered_it_runs_nothing(server):
    """I1: the page shows a deploy; the agent then edits the record's command to `down` (not hashed, and what decides
    apply or teardown). The approval finds the record damaged (its command isn't its plan's): 409, nothing applied
    or torn down, nothing written, the lock free; the listing shows it as damaged."""
    t = _registered(TornTarget())
    t.release.set()
    doc = pending()
    c, path = client(server), consent.PendingPlan(DEP, doc["plan_hash"]).path
    (item,) = c.get("/api/consent").json()["pending"]
    assert item["approvable"]
    rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    state.atomic_write_json(path, {**rec, "command": "down"})
    r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True, "nonce": rec["nonce"]})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "damaged-record"), r.text
    assert "its command isn't its plan's" in r.json()["error"]["cause"]
    assert not t.started.is_set() and t.torn == [] and read_events(state.events_path(DEP)) == []
    consent.ApplyLock(DEP).acquire().release()
    body = c.get("/api/consent").json()
    assert body["pending"] == [] and [d["plan_hash"] for d in body["damaged"]] == [doc["plan_hash"]]


def test_a_renders_refusal_quoting_the_record_reaches_the_page_escaped_and_capped(server, tmp_path):
    """M1: a forged deploy record (its hash recomputed, as an agent can) whose instance type is a bidi override and
    5000 characters. The real SageMaker target's render refuses it offline, quoting it; the page's problem line gets
    it as printable ASCII, cut to its start, its end and its length (and the page sets it as text)."""
    from gpubox.config import APP_FILE, AppConfig, write_app
    from gpubox.templates.render import render_app

    hero = tmp_path / "hero"
    render_app(hero)
    write_app(hero / APP_FILE, AppConfig(DEP, "hero", "", "", "", TargetName.SAGEMAKER, "us-east-1"))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(hero)})
    doc = sample_doc(instance_type="ml.c7i.xlarge" + chr(0x202E) + "exe.txt" + "A" * 5000)
    consent.write_pending(doc)
    (item,) = client(server).get("/api/consent").json()["pending"]
    problem = item["problem"]
    assert (problem["code"], item["approvable"], item["card"]) == ("instance-not-allowed", False, None)
    for text in (problem["cause"], problem["fix"]):
        assert all(" " <= ch <= "~" for ch in text) and len(text) <= consent.PROBLEM_SHOWN, text
    assert "\\u{202E}" in problem["cause"] and "characters)" in problem["cause"]


def test_approve_turns_off_when_the_records_own_plan_is_edited(server):
    """M3: the page rendered the plan and shows it, armed; the agent then edits the record's own plan (its instance
    type: the plan no longer has its hash). The next poll turns Approve off with the plan-changed line, without a
    render, and writes the plan's one plan-changed event (I2), however often it polls."""
    t = _registered(PlannedTarget())
    doc = pending()
    c, path = client(server), consent.PendingPlan(DEP, doc["plan_hash"]).path
    assert c.get("/api/consent").json()["pending"][0]["approvable"]
    rec, before = consent.PendingPlan(DEP, doc["plan_hash"]).load(), t.renders
    state.atomic_write_json(path, {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}})
    for _ in range(3):
        (item,) = c.get("/api/consent").json()["pending"]
    assert (item["approvable"], item["card"], item["problem"]["code"]) == (False, None, "plan-changed")
    assert item["problem"]["cause"].endswith("no longer has the hash it was filed under") and t.renders == before
    (event,) = read_events(state.events_path(DEP))
    assert (event["error"]["code"], event["detail"]) == ("plan-changed", {"plan_hash": doc["plan_hash"], "via": "ui"})


def test_a_plan_filed_again_is_rendered_again(server):
    """M4: the render cache keys a render by the record it rendered (deployment, hash, created_at, nonce). A plan that
    ended without a sweep (expired in place) and is then filed again with the same hash, by a newer render that warns
    otherwise, shows the new filing's render, never the old one's."""
    t = _registered(PlannedTarget(warnings=[{"code": "old", "message": "the first filing's"}]))
    doc = pending()
    c, path = client(server), consent.PendingPlan(DEP, doc["plan_hash"]).path
    assert c.get("/api/consent").json()["pending"][0]["warnings"][0]["code"] == "old"
    rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    long_ago = datetime.now(timezone.utc) - timedelta(minutes=40)
    state.atomic_write_json(path, {**rec, "created_at": now_ts(long_ago), "expires_at": now_ts(long_ago + consent.TTL)})
    t.fields["warnings"] = [{"code": "new", "message": "the second filing's"}]
    again = pending()
    assert again["plan_hash"] == doc["plan_hash"]
    (item,) = c.get("/api/consent").json()["pending"]
    assert item["warnings"][0]["code"] == "new" and item["nonce"] != rec["nonce"]


def test_the_first_listing_renders_only_the_oldest_plan(server):
    """M5: a listing renders one plan at most (a deploy's render reads the Hub and AWS), the oldest first, so the
    first one answers once the plan the page shows is rendered; the others render on the polls after, one each, and
    only once. An unrendered plan is listed with no card and no problem (`rendered` false)."""
    t = _registered(PlannedTarget())
    pending()
    for dep in ("other-0a1b2c", "third-0a1b2c"):
        file_plan(dep=dep)
    before, c = t.renders, client(server)
    seen = [[i["rendered"] for i in c.get("/api/consent").json()["pending"]] for _ in range(4)]
    assert seen == [[True, False, False], [True, True, False], [True, True, True], [True, True, True]]
    assert t.renders - before == 3
    first = c.get("/api/consent").json()["pending"]
    assert [(i["approvable"], i["card"] is not None, i["problem"]) for i in first] == [(True, True, None)] * 3


# Salvage T2 fix round 2 (t2-rereview-1.md): R1, R2.

EVENT_LOGGED = "couldn't write the plan-changed event"


@pytest.mark.parametrize("events", ["corrupt", "unwritable"])
def test_a_corrupt_events_file_leaves_the_pages_plan_changed_as_it_is(server, capsys, events):
    """R1: the agent edited its record's own plan, and its deployment's events hold a line that isn't JSON
    (`corrupt`) or can't be written at all (`unwritable`: the file is a folder). The page still lists the plan as
    plan-changed with Approve off, on every poll (never as damaged, an internal error), and the approval is 409
    plan-changed. Corrupt, the one event is still appended (fix 3: nothing reads the events to decide it);
    unwritable, the failure is logged once: one plain line, and gpubox ui's own traceback under its ID (Nit b)."""
    _registered(PlannedTarget())
    doc = pending()
    c, path = client(server), consent.PendingPlan(DEP, doc["plan_hash"]).path
    rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
    state.atomic_write_json(path, {**rec, "plan": {**rec["plan"], "instance_type": "ml.g6.xlarge"}})
    if events == "corrupt":
        state.events_path(DEP).write_text("{not json\n", encoding="utf-8")
    else:
        state.events_path(DEP).mkdir()
    for _ in range(3):
        body = c.get("/api/consent").json()
        (item,) = body["pending"]
        assert (item["approvable"], item["problem"]["code"], body["damaged"]) == (False, "plan-changed", [])
    r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "plan-changed"), r.text
    err = capsys.readouterr().err
    if events == "corrupt":
        lines = state.events_path(DEP).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and json.loads(lines[1])["error"]["code"] == "plan-changed" and EVENT_LOGGED not in err
    else:
        assert err.count(EVENT_LOGGED) == 1 and "gpubox ui: internal error" in err and "Traceback" in err, err
    consent.ApplyLock(DEP).acquire().release()


def _hero(home: Path, tmp_path: Path, **app) -> tuple[Path, LocalCloud]:
    """A blank app's deployment, planned by the stand-in that writes a cloud of local files (tests/harness/stand_in.py
    RecordsTarget, registered here: the server fixture unregisters it): its project dir and the cloud."""
    from gpubox.config import APP_FILE, AppConfig, write_app
    from gpubox.templates.render import render_app

    hero = tmp_path / "proj" / "hero"
    render_app(hero)
    write_app(hero / APP_FILE, AppConfig(DEP, "hero", "", "", "", TargetName.SAGEMAKER, "us-east-1", **app))
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(hero)})
    cloud = LocalCloud(tmp_path / "cloud")
    targets.register(RecordsTarget(cloud))
    return hero, cloud


def _plan_deploy(hero: Path) -> dict:
    """The agent's `gpubox deploy`: its plan made from the project as it is now, filed as the gate files it."""
    from gpubox.config import APP_FILE, UserConfig, load_app

    doc = targets.make_plan("deploy", load_app(hero / APP_FILE), UserConfig.load(), region="us-east-1", app_dir=hero)
    return consent.write_pending(doc)


@pytest.mark.parametrize("edited", ["record", "project"])
def test_once_the_agent_plans_again_the_page_shows_the_fresh_card_and_approves_it(
    server, gpubox_home, tmp_path, edited
):
    """R2, on the page. `record`: the agent edited its pending record's own plan (it no longer has its hash).
    `project`: the agent edited the project's gpubox.toml after it filed the plan, so the page's render isn't that
    plan (its warm_s differs), then put it back. Either way the page shows plan-changed, Approve off and 409, with the
    one event; then the agent plans again, to the same hash, and the page shows the fresh card, armed, and its
    approval applies it. Fix 3, M-b: the edited record is replaced (a new filing, after `consent failed
    superseded`); the unchanged plan keeps its filing (its nonce), and the page renders it again because the
    filing's plan-changed mark went with the re-plan (the mark is a hint, so the next render re-checks)."""
    from tests.harness.helpers import set_warm

    hero, cloud = _hero(gpubox_home, tmp_path)
    rec = _plan_deploy(hero)
    h, c = rec["plan_hash"], client(server)
    path = consent.PendingPlan(DEP, h).path
    if edited == "record":
        state.atomic_write_json(path, {**rec, "plan": {**rec["plan"], "warm_s": 2 * 3600}})
    else:
        set_warm(hero, "2h")
    (item,) = c.get("/api/consent").json()["pending"]
    assert (item["approvable"], item["problem"]["code"]) == (False, "plan-changed"), item
    if edited == "project":
        assert item["problem"]["cause"].endswith(": its warm_s differs")
        set_warm(hero, "4h")  # as it was filed
    r = post(c, server, f"/api/consent/{DEP}/{h}", {"approve": True})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "plan-changed")
    again = _plan_deploy(hero)
    assert (again["plan_hash"], again["nonce"] == rec["nonce"]) == (h, edited == "project")
    (item,) = c.get("/api/consent").json()["pending"]
    assert (item["approvable"], item["problem"], item["nonce"]) == (True, None, again["nonce"]), item
    r = post(c, server, f"/api/consent/{DEP}/{h}", {"approve": True})
    assert (r.status_code, r.json()["status"]) == (202, "applying"), r.text
    assert _wait_gone(path) and cloud.live()
    codes = [(x["status"], (x.get("error") or {}).get("code")) for x in read_events(state.events_path(DEP))]
    ended = [("failed", "superseded")] if edited == "record" else []
    assert codes[: 2 + len(ended)] == [("failed", "plan-changed"), *ended, ("succeeded", None)], codes


def test_a_cached_reuse_render_whose_blobs_went_is_refused_before_any_write(server, gpubox_home, tmp_path):
    """Round 1, consent-1 on the page, the widest window: the page renders a plan whose shared weights and bundle are
    staged (`none`) and keeps that render for the filing's whole TTL; another deployment's down then removes them, and
    the person approves the cached card. The apply's own re-render (aws.fresh_check, aws.approve_operator's)
    finds them `create` where the approved plan reuses them, so the apply ends plan-changed (still_there's cause)
    before plan.json, deployed.json, the ledger or a lease is written, and nothing is uploaded."""
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import render
    from tests.harness.stand_in import SharedBlobsTarget, shared_inputs

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    cloud = LocalCloud(tmp_path / "cloud")
    names = {
        r["kind"]: r["name"] for r in render.deploy_requests(shared_inputs(DEP)) if r["kind"] in {"weights", "bundle"}
    }
    for kind, name in names.items():
        cloud.create(kind, name)
    targets.register(SharedBlobsTarget(cloud))  # the server fixture unregisters it
    rec = file_plan(dep=DEP)
    h, c = rec["plan_hash"], client(server)
    (item,) = c.get("/api/consent").json()["pending"]  # rendered now, and kept: the blobs are `none` on its card
    assert item["approvable"] is True, item
    assert {r["action"] for r in item["resources"] if r["kind"] in names} == {"none"}, item["resources"]
    for kind, name in names.items():
        cloud.delete(kind, name)
    r = post(c, server, f"/api/consent/{DEP}/{h}", {"approve": True})
    assert (r.status_code, r.json()["status"]) == (202, "applying"), r.text
    assert _wait_gone(consent.PendingPlan(DEP, h).path) and _lock_released(DEP)
    failed = [x for x in read_events(state.events_path(DEP)) if x["status"] == "failed"]
    assert [x["error"]["code"] for x in failed][:1] == ["plan-changed"], failed
    assert "removed after the plan was approved" in failed[0]["error"]["cause"], failed
    assert cloud.blobs() == set() and "lease" not in {k for k, _ in cloud.live()}, cloud.live()
    assert not state.plan_path(DEP).exists() and not state.deployed_path(DEP).exists()
    assert not state.ledger_path(DEP).exists() or Ledger(state.ledger_path(DEP)).records() == []


def test_the_page_shows_a_benchmarks_card_and_approve_runs_it_on_the_one_apply_path(server, gpubox_home):
    """The benchmark plan's R1, the page's half: the card gpubox approve prints (one formatter, ConsentView.card), and
    Approve runs it in an apply thread through run_claimed, whose apply stops at the operator role here (no
    credentials) with its one consent failed event, and uses the plan up."""
    from gpubox.config import UserConfig
    from gpubox.targets.sagemaker.target import SageMakerTarget
    from tests.harness.helpers import deployed

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    deployed(DEP)
    doc = targets.make_plan(
        "benchmark", SageMakerTarget().config_for("benchmark", DEP), UserConfig.load(), region="us-east-1"
    )
    consent.write_pending(doc)
    c = client(server)
    (item,) = c.get("/api/consent").json()["pending"]
    page = [x for s in item["card"]["sections"] for x in (s["line"], *s["items"])]
    assert card_view.card_lines(doc, state.last_plan(DEP), state.last_deploy(DEP))[0] == [card_view.HEADER_LINE, *page]
    assert any("it creates, changes and deletes no AWS resource" in x for x in page), page
    r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert r.status_code == 202, r.text
    for worker in list(APPLIES):
        worker.join(60)
    last = [e for e in read_events(state.events_path(DEP)) if e["phase"] == "consent"][-1]
    assert (last["status"], last["error"]["code"]) == ("failed", "no-credentials"), last
    assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()


def test_a_failed_gate_plan_is_refused_on_the_page(server):
    """R9: only the words typed in gpubox approve apply a plan whose eval gate failed. The page shows its card, the
    gate first, and refuses its approval gate-needs-terminal: nothing claimed, the lock never taken, it still waits."""
    doc = pending(gate={"verdict": "failed", "why": "the 95% lower bound -0.0100 <= +0.00"})
    c = client(server)
    (item,) = c.get("/api/consent").json()["pending"]
    assert any(s["first"] and s["line"].startswith("  eval gate: failed:") for s in item["card"]["sections"]), item
    r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert r.json()["error"]["code"] == "gate-needs-terminal", r.json()
    assert "deploy anyway" in r.json()["error"]["fix"]
    assert consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()
    assert ("consent", "succeeded") not in [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))]
    consent.ApplyLock(DEP).acquire().release()  # the lock was never taken
