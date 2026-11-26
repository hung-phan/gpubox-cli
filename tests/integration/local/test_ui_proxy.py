"""The invoke proxy, the deployment page and its script snippets on real uvicorn: everything here is refused or
answered before any AWS call. The proxy's AWS path runs in T2 (tests/integration/aws/test_t2_e2e_cli.py)."""

import errno
import json
import os
import re
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from gpubox import consent, state, targets
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from gpubox.invoke import MAX_BODY
from gpubox.ui.consent_routes import CONSENT_ITEM_KEYS
from gpubox.ui.context import Sessions
from gpubox.ui.playground import ACCEPT_HEADER, ATTRS_HEADER
from gpubox.ui.server import CSRF_HEADER, UiServer
from tests.harness.helpers import DEP, GLINER2_FIXTURE, NO_AWS, SLOW_VIEW, UNCHECKED_SCHEMAS, deployed, gliner2_view
from tests.harness.stand_in import PlannedTarget
from tests.integration.local.test_proxy_surface import _no_credentials, auth, base, code
from tests.integration.local.test_ui import BEDROCK_DEP, BEDROCK_MODEL, CHAT_BODY, client, pending, post, record_bedrock

M0 = Path(__file__).resolve().parents[3] / "docs/spikes/m0"
BODY = {"text": "Ada", "labels": ["person"]}


@pytest.fixture
def app_dir(tmp_path):
    """The GLiNER2 fixture's view beside an app: its route, input_schema and example (a test fixture's own view)."""
    d = tmp_path / "app"
    d.mkdir()
    (d / "playground.json").write_text((GLINER2_FIXTURE / "playground.json").read_text())
    return d


@pytest.fixture
def server(gpubox_home, tmp_path, app_dir, monkeypatch):
    for k in NO_AWS:  # no credential source at all: an AWS call can't even start
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    deployed(DEP)  # the ledger, plan.json and the index's account, region and state, as a finished deploy leaves them
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()
    targets.unregister("sagemaker")  # the stand-in a test planned with (test_ui.pending), if any


def _headers(srv, **more) -> dict:
    """The page's own POST: its origin, the CSRF header, and Sec-Fetch-Site as a current browser sends it."""
    return {
        "origin": f"http://127.0.0.1:{srv.launch.port}",
        CSRF_HEADER: srv.launch.csrf,
        "sec-fetch-site": "same-origin",
        **more,
    }


def _error(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


def test_the_deployment_page_has_a_nonce_and_no_remote_assets(server):
    r = client(server).get(f"/d/{DEP}/playground")
    assert r.status_code == 200
    nonce = r.headers["content-security-policy"].split("'nonce-")[1].split("'")[0]
    assert f'nonce="{nonce}"' in r.text and "{{nonce}}" not in r.text
    assert "http://" not in r.text and "https://" not in r.text and "innerHTML" not in r.text
    assert f"gpubox-{DEP}" not in r.text and "123456789012" not in r.text  # the page itself names nothing


def test_the_page_is_one_generic_request_editor_with_a_response_view_and_a_script_panel(server):
    """Any deployment, any model: no per-task widgets, just the request, the response and copy-paste code. What the
    page posts is checked here; a browser run of it comes with M2's Playwright."""
    page = client(server).get(f"/d/{DEP}/playground").text
    for element in ('id="content-type"', 'id="accept"', 'id="custom-attributes"', 'id="body"', 'id="send"'):
        assert element in page, element
    assert 'id="response"' in page and 'id="script"' in page and 'role="tablist"' in page and "/snippets" in page
    assert ATTRS_HEADER in page and ACCEPT_HEADER in page and "retry-after" in page and "zero-copies" in page
    assert "highlight" not in page and "entities" not in page  # nothing NER-specific


VIEW_DEFAULTS = {
    "v": 1,
    "task": None,
    "content_type": "application/json",
    "accept": None,
    "custom_attributes": "route=/predict",
    "example": '{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}',
    "input_schema": gliner2_view()["input_schema"],
    "output": "json",
    "warning": None,
}
# Task 17: the deployed contract's and the request cap, beside the defaults
PAGE_KEYS = ("engine", "routes", "takes_route", "max_body")


def _defaults(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in PAGE_KEYS}


def test_the_page_defaults_and_unknown_deployments(server, app_dir):
    """The request editor's defaults: the app's [invoke] (none here), its own playground.json filling the gaps. The
    route picker's routes are the deployed contract's: a deploy from before plans carried one is a custom Ray app."""
    c = client(server)
    doc = c.get(f"/api/d/{DEP}/playground").json()
    assert _defaults(doc) == VIEW_DEFAULTS
    predict = {
        "path": "/predict",
        "family": "raw",
        "media": ["*"],
        "accept": "*/*",
        "stream": False,
        "example": "predict.json",
        "aliases": [],
    }
    assert {k: doc[k] for k in PAGE_KEYS} == {
        "engine": "ray",
        "routes": [predict],
        "takes_route": True,
        "max_body": MAX_BODY,
    }
    assert _error(c.get("/api/d/other-app-000000/playground")) == (404, "unknown-deployment")
    assert c.get("/d/other-app-000000/playground").status_code == 404
    assert c.get("/d/Not-An-Id/playground").status_code == 404


def test_the_proxy_sits_behind_the_guard(server):
    path = f"/api/d/{DEP}/invoke"
    assert client(server, login=False).post(path, json={}).status_code == 401
    c = client(server)
    assert post(c, server, path, {}, origin="http://evil.example").json()["error"]["code"] == "bad-origin"
    same = {"origin": f"http://127.0.0.1:{server.launch.port}", "sec-fetch-site": "same-origin"}
    no_csrf = c.post(path, json={}, headers=same)
    assert no_csrf.status_code == 403 and no_csrf.json()["error"]["code"] == "csrf"
    no_site = c.post(path, json={}, headers={"origin": same["origin"], CSRF_HEADER: server.launch.csrf})
    assert no_site.status_code == 403 and no_site.json()["error"]["code"] == "sec-fetch-site-required"
    assert client(server, login=False).post(f"/api/d/{DEP}/snippets", json={"body": "{}"}).status_code == 401


def test_proxy_refuses_oversized_and_invalid_bodies_before_any_aws_call(server):
    c, path = client(server), f"/api/d/{DEP}/invoke"
    h = _headers(server, **{"content-type": "application/json"})
    big = c.post(path, content=b" " * (MAX_BODY + 1), headers=h)
    assert big.status_code == 413 and big.json()["error"]["code"] == "body-too-large"

    def chunks():  # no Content-Length: the proxy stops reading at the cap
        for _ in range(7):
            yield b" " * 1_048_576

    assert _error(c.post(path, content=chunks(), headers=h)) == (413, "body-too-large")
    no_labels = c.post(path, content=b'{"text": "Ada"}', headers=h)  # input_schema would refuse it: the app's to say
    assert _error(no_labels) == (403, "no-credentials")
    assert _error(c.post(path, content=b"{nope", headers=h)) == (422, "bad-body")
    assert post(c, server, "/api/d/other-app-000000/invoke", {"text": "x", "labels": []}).status_code == 404


def test_a_project_written_pattern_never_stalls_the_page_or_the_proxy(server, app_dir):
    """I1: the project writes playground.json. Its backtracking pattern (in input_schema's properties and
    patternProperties) is never run in gpubox, where Python's re would hold the GIL on a longer input and freeze
    gpubox ui. The project's example fails that pattern, yet the page's defaults answer (the example isn't checked at
    plan time), and the proxy sends it as a body, unchecked against the schema (re-review N1), on to the session (no
    credentials here)."""
    (app_dir / "playground.json").write_text(json.dumps(SLOW_VIEW))
    c = client(server)
    got = c.get(f"/api/d/{DEP}/playground")
    assert got.status_code == 200 and got.json()["input_schema"] == SLOW_VIEW["input_schema"]
    r = post(c, server, f"/api/d/{DEP}/invoke", SLOW_VIEW["examples"][0])
    assert _error(r) == (403, "no-credentials")


@pytest.mark.parametrize("name", UNCHECKED_SCHEMAS)
def test_the_proxy_never_checks_a_body_against_the_apps_input_schema(server, app_dir, name):
    """Merge re-review N1, N2: the page may build its form from input_schema, but gpubox ui never evaluates it, so a
    nested $schema or a $ref to the metaschema can't run a regex holding the GIL in gpubox ui, and allOf x N can't
    grow one refusal with N copies of the body. The short body each would refuse goes on to the session."""
    schema, body = UNCHECKED_SCHEMAS[name]
    (app_dir / "playground.json").write_text(json.dumps({"v": 1, "input_schema": schema}))
    c = client(server)
    assert c.get(f"/api/d/{DEP}/playground").json()["input_schema"] == schema  # the page's form still gets it
    assert _error(post(c, server, f"/api/d/{DEP}/invoke", body)) == (403, "no-credentials")


def _release(fifo: Path) -> None:
    """End a read blocked on `fifo`: open it for writing (a reader waits, so this opens at once) and close it."""
    for _ in range(50):
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            return
        except OSError as e:
            if e.errno != errno.ENXIO:  # pragma: no cover  only ENXIO (no reader yet) is expected
                raise
            time.sleep(0.1)


@pytest.mark.parametrize("name", ["playground.json", "gpubox.toml"])
@pytest.mark.parametrize("kind", ["fifo", "link-to-fifo"])
def test_a_project_s_fifo_never_stalls_the_page_or_the_consent_list(server, app_dir, tmp_path, name, kind):
    """Main-sec review I1: the deployment page's defaults read the project's playground.json and gpubox.toml. A FIFO
    there, or a link to one (or to /dev/tty), is refused at once (safe_read: no-follow, non-blocking, a regular file
    only; its codes, not-regular-file and bundle-symlink, where main's capped read says bad-config), and the read
    runs off the event loop besides, so the page answers within 1 s and the consent list keeps answering. A read that
    blocks is released, so the test fails instead of hanging."""
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    (app_dir / name).unlink(missing_ok=True)
    if kind == "fifo":
        fifo = app_dir / name
        os.mkfifo(fifo)
    else:
        (app_dir / name).symlink_to(fifo)
    page, approvals, got = client(server), client(server), {}
    t = threading.Thread(target=lambda: got.update(r=page.get(f"/api/d/{DEP}/playground")), daemon=True)
    t0 = time.monotonic()
    t.start()
    t.join(1)
    try:
        listed = approvals.get("/api/consent", timeout=1).status_code
    except httpx.TimeoutException:
        listed = None
    blocked = t.is_alive()
    if blocked:
        _release(fifo)
        t.join(15)
    assert not blocked and time.monotonic() - t0 < 2, "the page's read blocked on the FIFO"
    assert listed == 200, "the consent list stopped answering"
    r = got["r"]
    if name == "playground.json":
        refused = (403, "not-regular-file" if kind == "fifo" else "bundle-symlink")  # P6's codes (main: bad-config)
        assert _error(r) == refused and name in r.json()["error"]["cause"], r.text
    else:  # gpubox.toml is read leniently for the page: it goes on without it and says why
        assert r.status_code == 200 and name in (r.json()["warning"] or ""), r.text


def test_a_valid_body_needs_aws_and_reports_it_cleanly(server):
    r = post(client(server), server, f"/api/d/{DEP}/invoke", BODY)
    assert r.status_code == 403 and r.json()["error"]["code"] == "no-credentials"  # it got as far as the session
    assert "aws_secret_access_key" not in r.text.lower()


def test_any_content_type_and_custom_attributes_go_through_with_only_the_cap(server):
    """A raw body for a model that isn't JSON: the schema is the JSON contract, so it isn't checked; the headers
    InvokeEndpoint takes are (at most 1024 printable ASCII characters)."""
    c, path = client(server), f"/api/d/{DEP}/invoke"
    text = c.post(path, content=b"Ada", headers=_headers(server, **{"content-type": "text/plain"}))
    assert _error(text) == (403, "no-credentials")  # past every local check
    own = c.post(path, content=json.dumps(BODY), headers=_headers(server, **{ATTRS_HEADER: "route=/predict"}))
    assert _error(own) == (403, "no-credentials")
    for headers in ({ATTRS_HEADER: "x" * 1025}, {ATTRS_HEADER: b"route=\xe9"}, {"content-type": "a/" + "b" * 1023}):
        r = c.post(path, content=json.dumps(BODY), headers=_headers(server, **headers))
        assert _error(r) == (400, "bad-request"), headers


def test_the_proxy_reads_the_deployed_state_and_refuses_what_cannot_succeed(server, app_dir):
    """As gpubox invoke does: the app's own view as it is now ([invoke] and playground.json have no cloud effect, so
    an edit counts at once); no account to pin, a deployment that was taken down or never deployed: refused, with
    no AWS call."""
    c, path = client(server), f"/api/d/{DEP}/invoke"
    assert _error(post(c, server, path, {})) == (403, "no-credentials")  # never the app's input_schema (N1, N2)
    (app_dir / "playground.json").write_text(json.dumps({"v": 1}))  # a view with no schema
    assert _error(post(c, server, path, {})) == (403, "no-credentials")
    assert c.get(f"/api/d/{DEP}/playground").json()["input_schema"] is None
    (app_dir / "playground.json").write_text(json.dumps(gliner2_view()))
    entry = state.get_deployment(DEP) or {}
    entry.pop("account")
    state.put_deployment(DEP, entry)
    unpinned = post(c, server, path, BODY)
    assert _error(unpinned) == (409, "unpinned") and "gpubox deploy" in unpinned.json()["error"]["fix"]
    state.update_deployment(DEP, account="123456789012", state="deleted")
    gone = post(c, server, path, BODY)
    assert _error(gone) == (404, "not-deployed") and "gpubox deploy" in gone.json()["error"]["fix"]
    assert _error(c.get(f"/api/d/{DEP}/playground")) == (404, "not-deployed")
    assert c.get(f"/d/{DEP}/playground").status_code == 200  # the page still opens, and says why it can't call
    state.put_deployment("other-app-000000", {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    assert _error(post(c, server, "/api/d/other-app-000000/invoke", BODY)) == (404, "not-deployed")


def test_proxy_errors_hide_names_arns_and_account_ids():
    """Spec 6: the browser sees deployment IDs only. SageMaker's messages carry the endpoint's log group, a console
    link and the account; an AccessDenied carries the assumed-role ARN."""
    from gpubox.invoke.errors import classify
    from gpubox.ui.web import invoke_error

    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    message = (
        d["body"].replace('"error":"loading"', '"error":"boom"').replace("in account 1368", "in account 123456789012")
    )
    denied = GpuboxError(
        "invoke",
        "AccessDeniedException",
        "User: arn:aws:sts::123456789012:assumed-role/gpubox/gpubox-gliner2-base-v1-3fa9c2 is not "
        "authorized to perform: sagemaker:InvokeEndpoint on resource: arn:aws:sagemaker:us-east-1:"
        "123456789012:endpoint/gpubox-gliner2-base-v1-3fa9c2",
        "check the gpubox role's rights",
        logs_tail="a log line from gpubox-gliner2-base-v1-3fa9c2",
    )
    for err in (classify(d["status"], d["error"], message), denied):
        body = bytes(invoke_error(err).body).decode()
        assert "arn:" not in body and "gpubox-" not in body and not re.search(r"\b\d{12}\b", body), body
        assert "https://" not in body and json.loads(body)["error"]["code"] == err.code
        assert json.loads(body)["error"]["logs_tail"] == ""


def test_zero_copies_waking_and_loading_answer_with_their_status():
    from gpubox.invoke.errors import no_capacity_error
    from gpubox.ui.web import invoke_error

    stopped, waking = no_capacity_error(0), no_capacity_error(1)
    loading = GpuboxError("invoke", "model-loading", "the model is still loading", "retry in a minute")
    assert invoke_error(stopped).status_code == 409 and "retry-after" not in invoke_error(stopped).headers
    for err, after in ((waking, "30"), (loading, "20")):
        r = invoke_error(err)
        assert (r.status_code, r.headers["retry-after"]) == (503, after)


def test_the_script_panel_gets_code_for_this_deployment_and_body(server):
    """The page's snippets come from gpubox.snippets with the deployed state: the user's own endpoint and IC names
    and region, a profile placeholder, never credentials or account IDs."""
    c, path = client(server), f"/api/d/{DEP}/snippets"
    r = post(c, server, path, {"body": json.dumps(BODY), "content_type": "application/json"})
    assert r.status_code == 200
    got = r.json()["snippets"]
    assert [(s["id"], s["label"]) for s in got] == [
        ("python", "Python (boto3)"),
        ("cli", "AWS CLI"),
        ("sdk", "SageMaker Python SDK"),
        ("http", "HTTP (through gpubox ui)"),  # Task 11: the deployed contract's route, through /r/
    ]
    for s in got[:3]:
        assert f"gpubox-{DEP}" in s["code"] and "us-east-1" in s["code"] and "gpubox" in s["code"]
        assert "route=/predict" in s["code"]  # no custom_attributes: the deployment's route=, as the proxy sends
        assert "123456789012" not in s["code"] and "arn:" not in s["code"]
    proxied = got[3]["code"]  # at the base this launch serves /r/ on (R30): its loopback and port
    assert f'url = "http://127.0.0.1:{server.launch.port}/r/{DEP}/predict"' in proxied and "proxy-key" in proxied
    assert "123456789012" not in proxied and "arn:" not in proxied
    none = post(c, server, path, {"body": "Ada", "content_type": "text/plain", "custom_attributes": ""}).json()
    assert all("route=" not in s["code"] for s in none["snippets"])
    for bad in ({"body": 1}, {"body": "{}", "custom_attributes": 5}, {"body": "{}", "custom_attributes": "é"}, []):
        assert _error(post(c, server, path, bad)) == (400, "bad-request"), bad
    assert _error(c.post(path, content=b'{"body": "{}"', headers=_headers(server))) == (400, "bad-request")  # not JSON
    state.update_deployment(DEP, state="deleted")
    assert _error(post(c, server, path, {"body": "{}"})) == (404, "not-deployed")


def test_the_proxy_base_is_this_launchs_loopback_or_none():
    """R30, R31: /r/ answers loopback peers only, so the snippets' base is the loopback this launch listens on, and
    there is none under an opt-in bind to one address of this machine (no URL that wouldn't connect)."""
    from gpubox.ui.context import Launch
    from gpubox.ui.listen import Listen

    assert Launch(port=8123).proxy_base() == "http://127.0.0.1:8123"
    assert Launch(port=8123, listen=Listen(local="192.0.2.10")).proxy_base() is None


def test_the_consent_page_takes_the_nonce_and_nothing_more(server):
    """R9: one role and no second factor, so the page asks for no code and the listing offers none: the decision is
    the plan's nonce alone, and a body without it is a bad request (the plan still waits)."""
    doc = pending()
    c = client(server)
    page = c.get("/approve").text  # what the page posts; a browser run of it is test_ui_browser
    assert 'inputMode = "numeric"' not in page
    item = c.get("/api/consent").json()["pending"][0]
    assert set(item) >= CONSENT_ITEM_KEYS and not [k for k in item if "mfa" in k or "code" in k], sorted(item)
    for body in ({"approve": True, "nonce": None}, {"approve": True, "nonce": 123456}):  # post() fills a missing one
        r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", body)
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad-request", body
    assert json.loads(consent.PendingPlan(DEP, doc["plan_hash"]).path.read_text())["status"] == "pending"


class PhaseFailTarget(PlannedTarget):
    """A real Target that touches no cloud: it plans offline (PlannedTarget: gpubox ui renders each plan again) and
    its apply fails inside a phase, the way SageMakerTarget's phases fail."""

    def apply(self, plan, approval, emit):
        from gpubox.phases import Phases

        with Phases(emit).run("create-endpoint"):
            raise GpuboxError("capacity", "InsufficientCapacity", "no ml.c6i.xlarge capacity", "retry later")

    def teardown(self, plan, approval, emit):
        return {}


class DownTarget(PhaseFailTarget):
    """`down` runs Target.teardown, never apply; here teardown has a bug, which ends as one internal `failed`."""

    def __init__(self):
        super().__init__()
        self.called: list[str] = []

    def apply(self, plan, approval, emit):
        self.called.append("apply")
        return {}

    def teardown(self, plan, approval, emit):
        self.called.append("teardown")
        raise RuntimeError("a bug in teardown")


def _applied(server, doc) -> list[dict]:
    """Approve in the UI, wait for _run_apply to consume the plan (after its last event), then the failed events."""
    assert post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True}).status_code == 202
    deadline = time.time() + 10
    while consent.PendingPlan(DEP, doc["plan_hash"]).path.exists() and time.time() < deadline:
        time.sleep(0.1)
    return [e for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]


def test_a_phase_failure_is_written_once_on_the_ui_path(server):
    targets.register(PhaseFailTarget())
    try:
        failed = _applied(server, pending())
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("create-endpoint", "InsufficientCapacity")]
    finally:
        targets.unregister("sagemaker")


def test_a_ui_down_runs_teardown_and_ends_with_one_terminal_event(server):
    t = DownTarget()
    targets.register(t)
    try:
        failed = _applied(server, pending(command="down"))
        assert t.called == ["teardown"]
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("receipt", "internal-error")]
        assert failed[0]["detail"]["traceback_id"] in failed[0]["error"]["fix"]
        assert "a bug in teardown" not in json.dumps(failed)  # a bug's message never reaches events
    finally:
        targets.unregister("sagemaker")


def test_a_bug_answers_500_with_a_traceback_id_and_no_message(server, app_dir, capfd):
    (app_dir / "playground.json").unlink()
    (app_dir / "playground.json").mkdir()  # P6 safe reads (Task 3) refuse it as not a file: a classified error
    c = client(server)
    assert _error(c.get(f"/api/d/{DEP}/playground")) == (403, "not-regular-file")
    (state.ensure_root() / "index.json").write_text("{not json")  # reading it raises JSONDecodeError: unexpected
    for call in (lambda: c.get(f"/api/d/{DEP}/playground"), lambda: post(c, server, f"/api/d/{DEP}/invoke", BODY)):
        r = call()
        err = r.json()["error"]
        assert (r.status_code, err["class"], err["code"]) == (500, "internal", "internal-error")
        assert "Expecting" not in r.text and "JSONDecodeError" in err["cause"]  # the type, never the message
        assert f"internal error {err['fix'].split()[-1]}:" in capfd.readouterr().err  # the traceback: the terminal's


def _raw(srv, path: str, headers: dict, body: bytes, *, close: bool = False, timeout: float = 5.0) -> bytes:
    """A POST from a real socket that can declare more than it sends, or go away mid-upload."""
    port = srv.launch.port
    head = [
        f"POST {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Origin: http://127.0.0.1:{port}",
        f"{CSRF_HEADER}: {srv.launch.csrf}",
        "Sec-Fetch-Site: same-origin",
        f"Cookie: {srv.launch.token_cookie}={srv.launch.token}; {srv.launch.csrf_cookie}={srv.launch.csrf}",
        "Connection: close",
        *[f"{k}: {v}" for k, v in headers.items()],
        "",
        "",
    ]
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall("\r\n".join(head).encode() + body)
        if close:
            return b""
        chunks = []
        while True:
            try:
                data = s.recv(65536)
            except TimeoutError:
                break
            if not data:
                break
            chunks.append(data)
    return b"".join(chunks)


def test_an_over_cap_content_length_is_refused_before_the_body_is_read(server):
    """Fix 3: the declared size is enough; the proxy doesn't wait for (or read) 6 MiB it will refuse."""
    t0 = time.monotonic()
    reply = _raw(
        server,
        f"/api/d/{DEP}/invoke",
        {"Content-Type": "application/json", "Content-Length": str(MAX_BODY + 1)},
        b"{",  # one byte of the 6,291,457 it declared
    )
    assert reply.startswith(b"HTTP/1.1 413") and b"body-too-large" in reply, reply[:200]
    assert time.monotonic() - t0 < 4


@pytest.mark.parametrize("route", ["invoke", "snippets"])
def test_a_client_that_goes_away_mid_upload_is_not_a_bug(server, capfd, route):
    """Fix 5: a disconnect while the body streams in ends quietly, with no internal error on the terminal."""
    headers = {"Content-Type": "application/json", "Content-Length": "1000"}
    _raw(server, f"/api/d/{DEP}/{route}", headers, b'{"text": ', close=True)
    time.sleep(1)  # the server reads on and meets the disconnect
    assert client(server).get(f"/api/d/{DEP}/playground").status_code == 200  # still serving
    assert "internal error" not in capfd.readouterr().err


class StopTarget(PhaseFailTarget):
    """An apply that ends with something that isn't an Exception (Ctrl-C, or a library calling sys.exit)."""

    def __init__(self, exc: BaseException):
        super().__init__()
        self.exc = exc

    def apply(self, plan, approval, emit):
        raise self.exc


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(3)], ids=["ctrl-c", "sys-exit"])
def test_an_apply_stopped_by_a_non_exception_ends_interrupted_not_as_a_bug(server, capfd, exc):
    """Fix 4: one terminal `interrupted` event, no traceback ID, and no internal error on the terminal."""
    targets.register(StopTarget(exc))
    try:
        failed = _applied(server, pending())
        assert [(e["phase"], e["error"]["code"]) for e in failed] == [("ready", "interrupted")]
        assert "traceback_id" not in failed[0]["detail"]
        assert "internal error" not in capfd.readouterr().err
    finally:
        targets.unregister("sagemaker")


def test_the_consent_listing_reads_no_config(server, gpubox_home):
    """P6 read config.toml for its MFA flag, so a broken one stopped the listing (409). With no MFA the listing
    needs no config: the plans still list. Its other errors still reach the page (listingProblem, test_ui_pages_js)."""
    doc = pending()
    (state.ensure_root() / "config.toml").write_text("[aws\n")
    r = client(server).get("/api/consent")
    assert r.status_code == 200 and [p["plan_hash"] for p in r.json()["pending"]] == [doc["plan_hash"]]
    assert "listingProblem(data)" in client(server).get("/approve").text


def test_a_playground_route_gpubox_cannot_send_is_refused_as_bad_config(server, app_dir):
    """A playground route that could read as another path (here too long) is bad-config at playground.json, whether or
    not the page sends its own CustomAttributes: the app's defaults are read first."""
    pg = gliner2_view()
    pg["route"] = "/" + "x" * 1100
    (app_dir / "playground.json").write_text(json.dumps(pg))
    c, path = client(server), f"/api/d/{DEP}/invoke"
    fallback = post(c, server, path, BODY)
    assert _error(fallback) == (409, "bad-config") and "route" in fallback.json()["error"]["cause"]
    own = c.post(path, content=json.dumps(BODY), headers=_headers(server, **{ATTRS_HEADER: ""}))
    assert _error(own) == (409, "bad-config")


def test_a_held_session_is_reused_and_another_account_gets_its_own(gpubox_home):
    """The proxy holds one operator session per deployment, region and account: a second call reuses it with no
    new assume (offline none could be made), and another account's call makes its own, here refused for want of
    credentials, holding nothing for it."""
    import boto3

    from gpubox.targets.sagemaker.aws import Aws, Stack

    held = Aws(
        boto3.Session(region_name="us-east-1"),
        "111111111111",
        "us-east-1",
        Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.9.1-draft"),
        as_operator=True,
    )
    sessions = Sessions()
    sessions._by_dep[DEP, "us-east-1", "111111111111"] = held
    assert sessions.get(DEP, "us-east-1", "111111111111") is held
    with pytest.raises(GpuboxError) as e:
        sessions.get(DEP, "us-east-1", "222222222222")
    assert e.value.code == "no-credentials" and list(sessions._by_dep) == [(DEP, "us-east-1", "111111111111")]


def test_the_apps_invoke_defaults_drive_the_page_the_proxy_and_the_script(server, app_dir):
    """[invoke] in the app's gpubox.toml wins over its playground.json: content type, Accept, CustomAttributes and
    the example. The proxy sends them when the page sends no header of its own, and checks them first."""
    from gpubox.config import AppConfig, InvokeConfig, write_app

    (app_dir / "req.bin").write_bytes(b"\x89PNG")
    write_app(
        app_dir / "gpubox.toml",
        AppConfig(
            deployment=DEP,
            app="x",
            model="org/name",
            revision="main",
            template="",
            target=TargetName.SAGEMAKER,
            task="image-classification",
            invoke=InvokeConfig("image/png", "application/json", "route=/classify", "req.bin"),
        ),
    )
    c = client(server)
    page = c.get(f"/api/d/{DEP}/playground").json()
    assert (page["task"], page["content_type"], page["accept"], page["custom_attributes"]) == (
        "image-classification",
        "image/png",
        "application/json",
        "route=/classify",
    )
    assert page["example"] is None  # not UTF-8: the editor can't hold it
    path = f"/api/d/{DEP}/invoke"
    png = c.post(path, content=b"\x89PNG", headers=_headers(server, **{"content-type": "image/png"}))
    assert _error(png) == (404, "unknown-route")  # /classify isn't deployed yet: the deployed contract decides
    from gpubox.contracts import catalog

    custom = catalog.load().contract("custom", "ray", deployment=DEP, extra_routes=("/classify",)).to_dict()
    plan = json.loads(state.plan_path(DEP).read_text())
    state.atomic_write_json(state.plan_path(DEP), {**plan, "contract": custom})  # the edited app, deployed
    png = c.post(path, content=b"\x89PNG", headers=_headers(server, **{"content-type": "image/png"}))
    assert _error(png) == (403, "no-credentials")  # not JSON: no schema check
    bad = c.post(path, content=b"x", headers=_headers(server, **{ACCEPT_HEADER: "a" * 1025}))
    assert _error(bad) == (400, "bad-request") and "Accept" in bad.json()["error"]["cause"]
    code = post(c, server, f"/api/d/{DEP}/snippets", {"body": "x", "content_type": "image/png"}).json()
    python = next(s["code"] for s in code["snippets"] if s["id"] == "python")
    assert 'Accept="application/json"' in python and 'CustomAttributes="route=/classify"' in python
    mine = post(c, server, f"/api/d/{DEP}/snippets", {"body": "x", "accept": "", "custom_attributes": ""}).json()
    assert all("Accept" not in s["code"] and "route=" not in s["code"] for s in mine["snippets"])
    assert _error(post(c, server, f"/api/d/{DEP}/snippets", {"body": "x", "accept": 1})) == (400, "bad-request")
    # M5: gpubox.toml mid-edit for the next version doesn't block the deployed app's page or a call to it: the page
    # falls back to the app's playground.json (here the GLiNER2 view) and says why.
    (app_dir / "gpubox.toml").write_text("v = [broken\n")
    broken = c.get(f"/api/d/{DEP}/playground").json()
    assert {**_defaults(broken), "warning": None} == VIEW_DEFAULTS
    assert [(r["path"], r["example"]) for r in broken["routes"]] == [("/predict", "predict.json"), ("/classify", "")]
    assert str(app_dir / "gpubox.toml") in broken["warning"] and "[invoke] defaults aren't used" in broken["warning"]
    sent = c.post(
        path, content=json.dumps(BODY).encode(), headers=_headers(server, **{"content-type": "application/json"})
    )
    assert _error(sent) == (403, "no-credentials")  # past the defaults, to the AWS call


def test_sessions_drop_forgets_only_that_deployments_sessions():
    sessions = Sessions()
    sessions._by_dep.update(
        {
            (DEP, "us-east-1", "111111111111"): "a",
            (DEP, "us-east-1", "222222222222"): "b",
            ("other-app-000000", "us-east-1", "111111111111"): "c",
        }
    )
    sessions.drop(DEP)
    assert list(sessions._by_dep) == [("other-app-000000", "us-east-1", "111111111111")]


def test_r_serves_a_bedrock_deployment_through_converse_and_checks_before_any_aws_call(server):
    record_bedrock()

    def r_post(body, dep=BEDROCK_DEP):
        return httpx.post(
            base(server, dep) + "/v1/chat/completions",
            headers={**auth(), "content-type": "application/json"},
            content=json.dumps(body).encode(),
            timeout=30,
        )

    assert code(r_post({**CHAT_BODY, "model": BEDROCK_MODEL, "tools": []})) == (400, "bad-request")
    wrong = r_post({**CHAT_BODY, "model": "gpt-4o"})
    assert (wrong.status_code, wrong.json()["error"]["code"]) == (
        404,
        "model-not-found",
    ) and BEDROCK_MODEL in wrong.text
    # past every check: the session step, with no credentials (not a SageMaker InvokeEndpoint error)
    assert code(r_post({**CHAT_BODY, "model": BEDROCK_MODEL})) == (403, "no-credentials")
    models = httpx.get(base(server, BEDROCK_DEP) + "/v1/models", headers=auth()).json()
    assert [m["id"] for m in models["data"]] == [BEDROCK_MODEL]


def test_a_held_session_builds_the_bedrock_runtime_client_once_and_converse_meets_no_credentials(server):
    record_bedrock()
    key = (BEDROCK_DEP, "us-east-1", "123456789012")
    server.sessions._by_dep[key] = _no_credentials()  # a real session that can sign nothing
    body = json.dumps({**CHAT_BODY, "model": BEDROCK_MODEL}).encode()
    url = base(server, BEDROCK_DEP) + "/v1/chat/completions"
    r = httpx.post(url, headers={**auth(), "content-type": "application/json"}, content=body, timeout=30)
    assert code(r)[1] == "no-credentials"  # converse's own, from botocore: the profile ARN came from the ledger
    held = server.sessions._clients[(*key, "bedrock")]
    assert server.sessions.bedrock(*key) is held
    assert held.meta.config.retries == {"mode": "standard", "total_max_attempts": 1}  # never a billed retry (R66)
    streamed = json.dumps({**CHAT_BODY, "model": BEDROCK_MODEL, "stream": True}).encode()
    r = httpx.post(url, headers={**auth(), "content-type": "application/json"}, content=streamed, timeout=30)
    assert code(r)[1] == "no-credentials"  # converse_stream's own, before any event: an error answer, not a stream
    held = server.sessions._clients[(*key, "bedrock-stream")]  # its own client: each part waits at most STREAM_S
    assert (held.meta.config.read_timeout, held.meta.config.retries["total_max_attempts"]) == (480, 1)
    server.sessions.drop(BEDROCK_DEP)
    assert (*key, "bedrock") not in server.sessions._clients


def test_an_eks_deployments_logs_read_the_ledger(server):
    """The logs route reads the pods (M4b ruling 32) from the ledger, so with none it is not-deployed. gpubox ui's
    calls to EKS: test_ui_eks.py."""
    eks = "eks-app-a1b2c3"
    state.put_deployment(eks, {"target": "eks", "state": "serving", "app_dir": ""})
    logs = client(server).get(f"/api/d/{eks}/logs")  # M4b: the pods' logs, of a deployment with no ledger here
    assert _error(logs)[1] == "not-deployed"


def test_the_pages_invoke_calls_through_the_held_sessions_clients(server):
    """Final review PU-1: the page's buffered invoke never builds a client from the shared Session on a request thread:
    it takes the deployment's clients from Sessions.clients, built once under its lock, as /r/ does."""
    key = (DEP, "us-east-1", "123456789012")
    server.sessions._by_dep[key] = _no_credentials()  # a real session that can sign nothing
    c = client(server)
    first = post(c, server, f"/api/d/{DEP}/invoke", BODY)
    assert _error(first)[1] == "no-credentials", first.text  # InvokeEndpoint's own, from botocore
    held = server.sessions._clients[key]
    assert server.sessions.clients(*key) is held
    assert _error(post(c, server, f"/api/d/{DEP}/invoke", BODY))[1] == "no-credentials"
    assert server.sessions._clients[key] is held  # the second call took the same clients
