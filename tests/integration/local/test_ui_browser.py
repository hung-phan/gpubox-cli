"""Final review item 6, in a real browser: the page gpubox ui opens (its 0600 redirect file) logs the tab in. Runs
Playwright's headless Chromium from ~/.cache/ms-playwright when it's there (it skips otherwise), against the real
UiServer on 127.0.0.1, through tests/harness/browser.py. The redirect is a file:// page, so Chromium sends the token's
navigation cross-site."""

import http.server
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin

import pytest

from gpubox.card import lines as card_text, view as card_view
from gpubox.config import TargetName
from gpubox.ui.server import UiServer, write_redirect
from tests.harness.browser import Chromium, editor, navigate, needs_chromium, no_violations, open_tab, visit
from tests.harness.job_app import MP4, job_app  # noqa: F401  the fixture


@needs_chromium
def test_the_redirect_file_logs_the_browser_into_the_home(gpubox_home, tmp_path):
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        home = f"http://127.0.0.1:{srv.launch.port}/"
        dom, urls = visit(page, home, tmp_path)
        assert urls == [page.as_uri(), srv.launch.url(), home]  # the token's exchange page, then its own refresh
        assert "<title>gpubox</title>" in dom, dom[:2000]  # the home, not a 403 or 401 body
        assert "cross-site" not in dom and "no-session" not in dom
    finally:
        srv.stop()


def _ipv6_loopback() -> bool:
    import socket

    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
    except OSError:
        return False
    return True


@needs_chromium
@pytest.mark.parametrize(
    "name",
    [
        "localhost",
        pytest.param(
            "[::1]",
            marks=pytest.mark.skipif(not _ipv6_loopback(), reason="this machine has no IPv6 loopback (::1)"),
        ),
    ],
)
def test_the_localhost_and_ipv6_links_log_the_browser_in_too(gpubox_home, tmp_path, name):
    """Human, 2026-10-13: "can you support localhost and 127.0.0.1". gpubox ui listens on ::1 as well as 127.0.0.1,
    so a browser that takes localhost to ::1 first connects, and the token link for that name signs it in (the
    session cookie is per host)."""
    srv = UiServer(0).start_in_thread()
    try:
        port, token = srv.launch.port, srv.launch.token
        link = f"http://{name}:{port}/?token={token}"
        if name == "localhost":
            assert link in srv.launch.links()
        page = write_redirect(link, port)
        home = f"http://{name}:{port}/"
        dom, urls = visit(page, home, tmp_path)
        assert urls == [page.as_uri(), link, home]
        assert "<title>gpubox</title>" in dom, dom[:2000]
        assert "bad-host" not in dom and "no-session" not in dom
    finally:
        srv.stop()


@needs_chromium
def test_the_browser_waits_for_a_cross_site_navigation_to_a_slow_server(tmp_path):
    """Why visit (tests/harness/browser.py) waits on the page's own events. A file:// page meta-refreshes, cross-site, to a
    real server on 127.0.0.1 that answers a second late, as a busy UiServer can under load. --dump-dom with
    --virtual-time-budget=8000 printed nothing here 20 times in 20 one at a time (15 in 20 with ten at once): the
    budget ran out as the response arrived, just before the new page's document existed. visit gets the page each
    time."""

    class Late(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            time.sleep(1)
            body = b"<!doctype html><title>late</title><h1>Arrived late</h1>"
            self.send_response(200)
            self.send_header("content-type", "text/html")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args) -> None:  # noqa: A002  the base class's name
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Late)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        late = f"http://127.0.0.1:{srv.server_address[1]}/"
        page = tmp_path / "go.html"
        page.write_text(f'<!doctype html><meta http-equiv="refresh" content="0;url={late}">')
        dom, urls = visit(page, late, tmp_path)
    finally:
        srv.shutdown()
        srv.server_close()
    assert urls == [page.as_uri(), late] and "Arrived late" in dom, (urls, dom[:2000])


@needs_chromium
def test_the_page_approves_with_the_plan_s_nonce(gpubox_home, tmp_path):
    """Task 12, in the real page: Approve sends the nonce GET /api/consent gave it (without one the server answers
    400, so a 202 here is the nonce's), and the plan is applied and used up."""
    from gpubox import consent, targets
    from gpubox.ui.consent_routes import APPLIES
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import file_plan
    from tests.integration.local.test_ui import LocalTarget, _registered

    t = _registered(LocalTarget())
    t.release.set()
    srv = UiServer(0).start_in_thread()
    try:
        doc = file_plan()["plan"]  # a plan the page renders again, to itself (P6 T2)
        page = write_redirect(srv.launch.url(), srv.launch.port)
        js = (
            "(async () => { await load(); const d = await (await fetch('/api/consent')).json();"
            " await decide(d.pending[0], true); return document.getElementById('msg').textContent; })()"
        )
        base = f"http://127.0.0.1:{srv.launch.port}"
        msg, _ = visit(page, f"{base}/", tmp_path, expression=js, then=f"{base}/approve")
        assert msg == f"{DEP}: applying"
        for w in list(APPLIES):
            w.join(15)
        assert not consent.PendingPlan(DEP, doc["plan_hash"]).path.exists()  # applied and used up
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# The consent page once its load() has drawn the card: every line of the card with each "+N more" opened (the lines
# `gpubox approve` prints, in its order).
CARD = """(async () => {
  await load();
  for (const b of [...document.querySelectorAll("#card button.more")]) b.click();
  return JSON.stringify({lines: [...document.querySelectorAll("#card .line")].map(d => d.textContent),
                         recap: (r => r && r.textContent)(document.querySelector("#card .recap")),
                         // the recap's place: right before the row that holds Approve (Task 17 re-review)
                         beside: (r => !!(r && r.nextElementSibling && [...r.nextElementSibling.querySelectorAll("button")]
                                    .some(b => b.textContent === "Approve")))(document.querySelector("#card .recap")),
                         header: document.getElementById("header").textContent,
                         pwned: document.body.dataset.pwned || null});
})()"""


@needs_chromium
def test_the_page_s_card_is_what_gpubox_approve_prints(gpubox_home, tmp_path):
    """In the real page: the header line, then the card, every list opened, is what `gpubox approve` prints, line for
    line, as text, with a plan's warning in its own lines; the recap sits beside Approve (Task 17 review I-1). Both
    show the plan they rendered (P6 T2: a stand-in that plans offline)."""
    from gpubox import targets
    from tests.harness.stand_in import PlannedTarget, file_plan

    w = {"code": "planted", "message": "a warning \x1b]52;c;x\x07 the plan carries"}
    targets.register(PlannedTarget(warnings=[w]))
    srv = UiServer(0).start_in_thread()
    try:
        doc = file_plan()["plan"]
        page = write_redirect(srv.launch.url(), srv.launch.port)
        base = f"http://127.0.0.1:{srv.launch.port}"
        got, _ = visit(page, f"{base}/", tmp_path, expression=CARD, then=f"{base}/approve")
        got = json.loads(got)
        assert f"  {card_text.warning_line(w)}" in got["lines"] and "\x1b" not in json.dumps(got)
        (item,) = _items(srv)
        assert item["plan_hash"] == doc["plan_hash"]
        lines, recap = card_view.card_lines(doc, None)
        assert [got["header"], *got["lines"]] == lines and got["header"] == card_view.HEADER_LINE
        assert got["recap"] == recap and got["beside"] is True
    finally:
        srv.stop()
        targets.unregister("sagemaker")


def _items(srv) -> list[dict]:
    from tests.integration.local.test_ui import client

    return client(srv).get("/api/consent").json()["pending"]


# 10.1-13: markup a project can plant, which, run as markup, marks the page and approves the first plan with its nonce.
PAYLOAD = (
    "<img src=x onerror=\"document.body.dataset.pwned='1';fetch('/api/consent').then(r=>r.json()).then(d=>{"
    "const p=d.pending[0];fetch('/api/consent/'+p.deployment+'/'+p.plan_hash,{method:'POST',headers:"
    "{'content-type':'application/json','x-gpubox-csrf':document.cookie.split('gpubox_csrf_'+location.port+'=')[1]},"
    'body:JSON.stringify({approve:true,nonce:p.nonce})})})">'
)
SHORT = "<img src=x onerror=\"document.body.dataset.pwned='1'\">"  # under the cap, so a card line shows it whole


@needs_chromium
def test_planted_markup_never_runs_on_the_consent_or_playground_pages(gpubox_home, tmp_path):
    """10.1-13 (N21, R-X8): <img onerror> in bundle file names, the environment and playground.json's example.
    Nothing runs, no approval leaves the page, and the payload is on the page as text. Positive control: the same
    payload on a deliberately unescaped page trips the detector."""
    from gpubox import consent, state, targets
    from tests.harness.helpers import DEP, deployed
    from tests.harness.stand_in import PlannedTarget, file_plan

    control = tmp_path / "unescaped.html"
    control.write_text(
        f"<!doctype html><body><div id=x></div><script>document.getElementById('x').innerHTML = "
        f"{json.dumps(PAYLOAD)};</script></body>"
    )
    for d in ("c", "p1", "p2", "p3"):
        (tmp_path / d).mkdir()
    wait = "new Promise(r => setTimeout(() => r(document.body.dataset.pwned || null), 500))"
    pwned, _ = visit(control, control.as_uri(), tmp_path / "c", expression=wait)
    assert pwned == "1"  # the detector works

    app = gpubox_home / "hero"
    app.mkdir()
    (app / "playground.json").write_text(json.dumps({"v": 1, "examples": [{"text": PAYLOAD, "labels": [PAYLOAD]}]}))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    deployed(DEP)
    files = [f"app/{PAYLOAD}.py", f"app/{SHORT}.py"]
    bundle = {
        "kind": "bundle",
        "name": "s3://b/bundles/" + "a" * 64 + ".tar.gz",
        "action": "create",
        "request": {"Sha256": "a" * 64, "Files": files, "FileSha256": dict.fromkeys(files, "1")},
    }
    model = {
        "kind": "model",
        "name": f"gpubox-{DEP}-0a1b2c3d",
        "action": "create",
        "request": {"PrimaryContainer": {"Image": "img", "Environment": {"K": SHORT}}},
    }
    targets.register(PlannedTarget(requests=[bundle, model]))  # the page renders the plan again (P6 T2)
    doc = file_plan()["plan"]
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        base = f"http://127.0.0.1:{srv.launch.port}"
        got, _ = visit(page, f"{base}/", tmp_path / "p1", expression=CARD, then=f"{base}/approve")
        got = json.loads(got)
        assert got["pwned"] is None, got
        assert f"    env K={SHORT}" in got["lines"]  # the payload reached the page, whole, as text
        assert any("app/<img src=x onerror=" in line for line in got["lines"]), got["lines"]
        raw = (  # the toggle fetches them (Task 17 review M-7: the listing holds none)
            "(async () => { await load(); const pre = document.querySelector('#card pre');"
            " document.querySelector('#card p button').click();"
            " for (let i = 0; i < 100 && !pre.textContent; i++) await new Promise(r => setTimeout(r, 50));"
            " return pre.hidden ? '' : pre.textContent; })()"
        )
        shown, _ = visit(page, f"{base}/", tmp_path / "p2", expression=raw, then=f"{base}/approve")
        assert "onerror=\\\"document.body.dataset.pwned='1';fetch('/api/consent')" in shown  # the raw request, as text
        edited = editor(page, f"{base}/", f"{base}/d/{DEP}/playground", tmp_path / "p3")
        assert edited["pwned"] is None and json.loads(edited["body"])["text"] == PAYLOAD, edited  # as text
        rec = consent.PendingPlan(DEP, doc["plan_hash"]).load()
        assert rec["status"] == "pending"  # no approval POST left either page
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# The home once __DEP__'s live state is in (its Now cell filled): that row's cells and link, the waiting plans' links,
# the body's font, whether any planted markup became an element or ran, and the CSP violations so far. Then the
# watch's positive control: a <style> without the nonce, which the CSP refuses and the watch records.
HOME = """new Promise((resolve, reject) => {
  const t0 = Date.now();
  (function poll() {
    const row = [...document.querySelectorAll("tbody tr")].find(tr => tr.cells[0].textContent === __DEP__);
    if (row && row.cells[5].textContent) {
      const seen = {cells: [...row.cells].map(c => c.textContent), link: row.querySelector("a").getAttribute("href"),
                    waits: [...document.querySelectorAll("section a")].map(a => a.getAttribute("href")),
                    font: getComputedStyle(document.body).fontFamily, img: [...document.querySelectorAll("img")].filter(i => !i.src.endsWith("/mark.png")).length,
                    pwned: document.body.dataset.pwned || null, csp: [...(window.__csp || [])]};
      const planted = document.createElement("style");
      planted.textContent = "body { color: red }";
      document.head.append(planted);
      // taken out of window.__csp once read: visit's own check after this must see only the page's (none)
      setTimeout(() => resolve(JSON.stringify({...seen, control: (window.__csp || []).splice(0)})), 300);
    } else if (Date.now() - t0 > 20000) reject("the home never showed the live state");
    else setTimeout(poll, 50);
  })();
})"""


@needs_chromium
def test_the_home_lists_deployments_and_runs_no_planted_markup(gpubox_home, tmp_path):
    """The home in a real browser, under the page's CSP: two deployments whose model and app hold planted markup, one
    live (the stand-in's status: serving, one instance), each with a plan waiting. Nothing runs and the payload is
    text; the row links to its screen, bills its rate now and names its waiting plan, which links to its card on
    /approve, and /approve#<the second> shows the second's card. The body's font is app.css's, so the stylesheet loaded
    under the nonce, and the page reports no CSP violation."""
    from gpubox import consent, state, targets
    from tests.harness.helpers import DEP, deployed
    from tests.harness.stand_in import SAMPLE_PRICE, StatusTarget, file_plan

    other = "other-app-0a1b2c"
    live = {
        "target": "sagemaker",
        "state": "serving",
        "region": "us-east-1",
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": SAMPLE_PRICE,
        "copies": {"current": 1, "desired": 1},
        "instances": {"current": 1, "desired": 1},
    }
    targets.register(StatusTarget(live))
    for dep in (DEP, other):
        entry = {"target": "sagemaker", "state": "initialized", "model": PAYLOAD, "app": PAYLOAD, "app_dir": ""}
        state.put_deployment(dep, entry)
    deployed(DEP)
    plans = [file_plan()["plan"], file_plan(dep=other)["plan"]]
    for d in ("p1", "p2"):
        (tmp_path / d).mkdir()
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        base = f"http://127.0.0.1:{srv.launch.port}"
        home, _ = visit(page, f"{base}/", tmp_path / "p1", expression=HOME.replace("__DEP__", json.dumps(DEP)))
        card, _ = visit(page, f"{base}/", tmp_path / "p2", expression=CARD, then=f"{base}/approve#{other}")
    finally:
        srv.stop()
        targets.unregister("sagemaker")
    got, card = json.loads(home), json.loads(card)
    assert (got["pwned"], got["img"]) == (None, 0), got
    waits = "serving, deploy waiting for approval"
    assert got["cells"] == [DEP, PAYLOAD, "sagemaker", waits, "ml.c6i.xlarge", "$0.204/h", "us-east-1"], got
    assert got["link"] == f"/d/{DEP}" and sorted(got["waits"]) == [f"/approve#{DEP}", f"/approve#{other}"], got
    assert got["font"] == "system-ui, sans-serif", got
    assert (got["csp"], got["control"]) == ([], ["style-src-elem"]), got  # none, and the watch sees one
    assert card["pwned"] is None and any(other in line for line in card["lines"]), card
    assert not any(DEP in line for line in card["lines"]), card
    for doc in plans:  # nothing approved either
        assert consent.PendingPlan(doc["deployment"], doc["plan_hash"]).load()["status"] == "pending"


# The Overview once its status, events and commands are in: a click on Load, then, once the logs' note has its answer,
# what each part shows, whether planted markup became an element or ran, and the CSP violations.
OVERVIEW = """new Promise((resolve, reject) => {
  const t0 = Date.now(), $ = s => document.querySelector(s), text = s => ($(s) || {}).textContent || "";
  let clicked = false;
  (function poll() {
    if (!clicked && text("pre.status") && text("pre.events") && text("pre.commands")) {
      [...document.querySelectorAll("button")].find(b => b.textContent === "Load the last 30 minutes").click();
      clicked = true;
    }
    const note = text('[role="status"]'), waits = $('a[href^="/approve#"]');
    if (clicked && !note.startsWith("Reading") && !note.startsWith("For more")) {
      resolve(JSON.stringify({status: text("pre.status"), events: text("pre.events"), commands: text("pre.commands"),
                              note, cost: [...document.querySelectorAll("p")].map(p => p.textContent).find(x => x.startsWith("Cost")),
                              waits: waits && [waits.parentElement.textContent, waits.getAttribute("href")],
                              playground: $('a[href$="/playground"]').getAttribute("href"),
                              img: [...document.querySelectorAll("img")].filter(i => !i.src.endsWith("/mark.png")).length, pwned: document.body.dataset.pwned || null,
                              csp: window.__csp || []}));
    } else if (Date.now() - t0 > 20000) reject("the Overview never showed its parts: " + document.body.textContent);
    else setTimeout(poll, 50);
  })();
})"""


@needs_chromium
def test_the_overview_shows_status_events_and_logs_as_text(gpubox_home, tmp_path):
    """The Overview in a real browser, under the page's CSP: a status line and an event hold planted markup; both show
    as text and nothing runs. Its cost so far, its waiting plan (linked to its card), its commands and its playground
    link show; Load reads the logs, which offline say why they can't."""
    from gpubox import state, targets
    from gpubox.errors import GpuboxError
    from gpubox.events import Emitter
    from gpubox.targets.aws_session import scrub
    from tests.harness.helpers import DEP, deployed
    from tests.harness.stand_in import SAMPLE_PRICE, StatusTarget, file_plan
    from tests.harness.ui_client import client

    live = {
        "target": "sagemaker",
        "state": "serving",
        "region": "us-east-1",
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": SAMPLE_PRICE,
        "copies": {"current": 1, "desired": 1},
        "instances": {"current": 1, "desired": 1},
        "fix": SHORT,
    }
    targets.register(StatusTarget(live))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    deployed(DEP)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("model-load", "failed", {}, error=GpuboxError("model-load", "load-failed", PAYLOAD, "fix the app"))
    file_plan()
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        base = f"http://127.0.0.1:{srv.launch.port}"
        got, _ = visit(page, f"{base}/", tmp_path, expression=OVERVIEW, then=f"{base}/d/{DEP}")
        refused = client(srv).get(f"/api/d/{DEP}/logs").json()["error"]  # offline: no-credentials
    finally:
        srv.stop()
        targets.unregister("sagemaker")
    got = json.loads(got)
    assert (got["pwned"], got["img"], got["csp"]) == (None, 0, []), got
    assert SHORT in got["status"] and scrub(PAYLOAD) in got["events"], got  # as sent: its x-gpubox-csrf is a <name>
    assert got["cost"].startswith("Cost so far: at most $"), got
    waits = ["A deploy plan waits for your approval. Review it under Approvals", f"/approve#{DEP}"]
    assert got["waits"] == waits and f"gpubox down -d {DEP}" in got["commands"].splitlines(), got
    assert refused["code"] == "no-credentials" and got["note"] == f"{refused['cause']}: {refused['fix']}", got
    assert got["playground"] == f"/d/{DEP}/playground", got


def _session(page: Path, consent: str, tmp_path: Path, steps: list) -> list:
    """Log in through the redirect file (it lands on the home), open the consent page, `consent`, then take `steps`
    in turn there: a string is JS, run there and awaited (its JSON value read back); a callable runs here, between two
    of them (the server's side changing under the page). Returns each JS step's value. The home and the consent
    page must report no CSP violation."""
    browser, out = Chromium(tmp_path / "profile", tmp_path / "chromium.log"), []
    try:
        tab = open_tab(browser)
        navigate(browser, tab, page.as_uri(), urljoin(consent, "/"))
        no_violations(browser, tab)
        navigate(browser, tab, consent, consent)
        for step in steps:
            if callable(step):
                step()
                continue
            got = browser.call(
                "Runtime.evaluate", {"expression": step, "awaitPromise": True, "returnByValue": True}, session=tab
            )
            assert "exceptionDetails" not in got, got
            out.append(json.loads(got["result"]["value"]))
        no_violations(browser, tab)
        return out
    finally:
        browser.close()


# The consent page's Approve and its notice, as the person's eyes and pointer find them.
SEEN = """JSON.stringify({
  approve: [...document.querySelectorAll("#card button")].filter(b => b.textContent === "Approve").map(b => b.disabled),
  notice: (n => n && !n.hidden ? n.textContent : null)(document.getElementById("replaced")),
  msg: document.getElementById("msg").textContent,
  lines: [...document.querySelectorAll("#card .line")].map(d => d.textContent)})"""
# The poll, then the person's click where Approve was (it was drawn for the plan they read), then a moment for any POST.
CLICK = (
    "(async () => { await load();"
    " const b = [...document.querySelectorAll('#card button')].find(b => b.textContent === 'Approve'); b.click();"
    " await new Promise(r => setTimeout(r, 500)); return " + SEEN + "; })()"
)
OPEN = (
    "(async () => { const o = document.querySelector('#replaced button'); if (o) o.click();"
    " await new Promise(r => setTimeout(r, 100)); return " + SEEN + "; })()"
)


@needs_chromium
def test_a_newer_plan_never_lands_under_the_persons_click(gpubox_home, tmp_path):
    """Task 17 review I-2, in the real page: the page shows plan A; a newer render supersedes it (B, another
    instance); the next poll keeps A's card with its Approve disabled under a "replaced" notice, so the click meant
    for A approves nothing (A is superseded, B still waits). Opening the new plan draws B, armed."""
    from gpubox import consent, targets
    from gpubox.ui.consent_routes import APPLIES
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import file_plan
    from tests.integration.local.test_ui import LocalTarget, _registered

    t = _registered(LocalTarget())  # a click that did reach B's Approve would apply here, never to AWS
    t.release.set()
    a, filed = file_plan()["plan"], []
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        shown, clicked, opened = _session(
            page,
            f"http://127.0.0.1:{srv.launch.port}/approve",
            tmp_path,
            [
                "(async () => { await load(); return " + SEEN + "; })()",
                lambda: filed.append(file_plan(instance_type="ml.g6.xlarge")["plan"]),
                CLICK,
                OPEN,
            ],
        )
        (b,) = filed
        assert shown["approve"] == [False] and shown["notice"] is None
        assert any("ml.c6i.xlarge" in x for x in shown["lines"]), shown
        assert clicked["approve"] == [True] and clicked["msg"] == "", clicked  # no decision left the page
        assert clicked["notice"] == (
            f"{DEP}: the plan you were shown (plan {a['plan_hash'][:12]}) no longer waits; "
            f"plan {b['plan_hash'][:12]} waits. Approve stays off until you open the new plan.Show the new plan"
        )
        assert clicked["lines"] == shown["lines"]  # still the card the person read
        for w in list(APPLIES):
            w.join(15)
        assert consent.PendingPlan(DEP, b["plan_hash"]).load()["status"] == "pending"
        assert consent.PendingPlan(DEP, a["plan_hash"]).load()["status"] == "superseded"
        assert opened["approve"] == [False] and opened["notice"] is None
        assert any("ml.g6.xlarge" in x for x in opened["lines"]), opened
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# The HTTP status of each GET /api/consent this page made, in order (the Resource Timing entries).
STATUSES = (
    "performance.getEntriesByType('resource').filter(e => new URL(e.name).pathname === '/api/consent')"
    ".map(e => e.responseStatus)"
)
LOADED = "(async () => { await load(); return " + SEEN + "; })()"


@needs_chromium
def test_the_poll_keeps_the_card_as_it_was(gpubox_home, tmp_path):
    """In the real page: each poll reads the whole listing (no ETag: every answer is 200), and a poll that finds the
    plan unchanged leaves the card as it was, armed."""
    from gpubox import targets
    from tests.harness.stand_in import PlannedTarget, file_plan

    targets.register(PlannedTarget())
    file_plan()
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        polled = (  # a moment after the last fetch: its timing entry is queued, not written as the fetch returns
            "(async () => { await load(); await load(); await new Promise(r => setTimeout(r, 300));"
            " return JSON.stringify(" + STATUSES + "); })()"
        )
        statuses, seen = _session(page, f"http://127.0.0.1:{srv.launch.port}/approve", tmp_path, [polled, LOADED])
        assert len(statuses) >= 3 and set(statuses) == {200}, statuses
        assert seen["approve"] == [False] and any("ml.c6i.xlarge" in x for x in seen["lines"]), seen
    finally:
        srv.stop()
        targets.unregister("sagemaker")


@needs_chromium
def test_a_plan_filed_after_the_card_went_never_lands_armed(gpubox_home, tmp_path):
    """Task 17 re-review N-7: the page showed A; A is refused in a terminal (gpubox approve), so the next poll clears
    the card; B is filed after. The page still knows the plan it last showed, so B gets the notice and its Approve
    stays off until the person opens it: a click aimed where A's Approve was can't approve B."""
    from gpubox import consent, targets
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import PlannedTarget, file_plan

    targets.register(PlannedTarget())
    a, later = file_plan()["plan"], []
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        steps = [
            LOADED,
            lambda: consent.PendingPlan(DEP, a["plan_hash"]).refuse(via="approve"),
            LOADED,
            lambda: later.append(file_plan(instance_type="ml.g6.xlarge")["plan"]),
            LOADED,
            OPEN,
        ]
        shown, gone, filed, opened = _session(page, f"http://127.0.0.1:{srv.launch.port}/approve", tmp_path, steps)
        (b,) = later
        assert shown["approve"] == [False] and gone["approve"] == [] and gone["lines"] == []
        assert filed["approve"] == [] and filed["lines"] == [], filed  # nothing armed, nothing drawn
        assert filed["notice"] == (
            f"{DEP}: the plan you were shown (plan {a['plan_hash'][:12]}) no longer waits; "
            f"plan {b['plan_hash'][:12]} waits. Approve stays off until you open the new plan.Show the new plan"
        )
        assert opened["approve"] == [False] and any("ml.g6.xlarge" in x for x in opened["lines"]), opened
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# A plan the page can't show as a card: its problem line and the card's buttons (P6 salvage T2).
PROBLEM = """JSON.stringify({
  problem: (p => p ? p.textContent : null)(document.querySelector("#card .problem")),
  buttons: [...document.querySelectorAll("#card button")].map(b => b.textContent),
  lines: [...document.querySelectorAll("#card .line")].map(d => d.textContent)})"""
RETRY = (
    "(async () => { await load();"
    " [...document.querySelectorAll('#card button')].find(b => b.textContent === 'Retry').click();"
    " for (let i = 0; i < 100 && !document.querySelector('#card .line'); i++) await new Promise(r => setTimeout(r, 50));"
    " return " + PROBLEM + "; })()"
)


@needs_chromium
def test_a_plan_the_page_can_t_render_shows_its_fix_and_retry_draws_its_card(gpubox_home, tmp_path):
    """Section 3, in the real page: a render that failed shows its fix, a Retry and a Refuse (fix 1: a refusal needs
    no render), no card and no Approve; once the cause is gone (here the stand-in renders again), Retry renders it and
    the card is drawn, armed."""
    from gpubox import targets
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import file_plan
    from tests.integration.local.test_ui import FlakyTarget

    t = FlakyTarget()
    targets.register(t)
    file_plan()
    t.down = True
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        steps = ["(async () => { await load(); return " + PROBLEM + "; })()", lambda: setattr(t, "down", False), RETRY]
        failed, retried = _session(page, f"http://127.0.0.1:{srv.launch.port}/approve", tmp_path, steps)
        assert failed["problem"] == f"{DEP}: no-credentials: no AWS credentials were found. Fix: run aws sso login."
        assert (failed["buttons"], failed["lines"]) == (["Retry", "Refuse"], []), failed
        assert retried["problem"] is None and "Approve" in retried["buttons"], retried
        assert any("ml.c6i.xlarge" in x for x in retried["lines"]), retried
    finally:
        srv.stop()
        targets.unregister("sagemaker")


# The card's first line (a problem's, or the line of a plan not rendered yet) and its buttons.
VIEW = """JSON.stringify({
  first: (p => p ? p.textContent : null)(document.querySelector("#card p")),
  buttons: [...document.querySelectorAll("#card button")].map(b => b.textContent),
  lines: [...document.querySelectorAll("#card .line")].map(d => d.textContent)})"""


@needs_chromium
def test_a_plan_another_request_is_rendering_shows_its_line_then_its_card(gpubox_home, tmp_path):
    """Fix round 1's M5 in the real page (re-review 1, Nit 2): while another request renders the oldest plan (here a
    raw request, its render held by a slow stand-in), the page's listing doesn't wait for it: the page shows that
    plan's line saying it is being rendered, with Refuse and no Approve. Once the render lands, the next listing
    draws the card, with Approve."""
    from gpubox import targets
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import file_plan
    from tests.integration.local.test_ui import SlowTarget, client

    t = SlowTarget()
    targets.register(t)
    rec = file_plan()
    t.gate = gate = threading.Event()
    srv = UiServer(0).start_in_thread()
    url = f"/api/consent/{DEP}/{rec['plan_hash']}/raw"
    holder = threading.Thread(target=lambda: client(srv).get(url))
    try:
        holder.start()
        assert t.entered.wait(20)

        def rendered() -> None:
            gate.set()
            holder.join(30)

        page = write_redirect(srv.launch.url(), srv.launch.port)
        listing = "(async () => { await load(); return " + VIEW + "; })()"
        steps = [listing, rendered, listing]
        waiting, drawn = _session(page, f"http://127.0.0.1:{srv.launch.port}/approve", tmp_path, steps)
        h12 = rec["plan_hash"][:12]
        line = f"{DEP}: gpubox is rendering this plan (plan {h12}); it shows here when the render is done."
        assert (waiting["first"], waiting["buttons"], waiting["lines"]) == (line, ["Refuse"], []), waiting
        assert "Approve" in drawn["buttons"] and drawn["lines"], drawn
    finally:
        gate.set()
        if holder.is_alive():
            holder.join(30)
        srv.stop()
        targets.unregister("sagemaker")


# The damaged line's text and its Refuse buttons; then a click on the first Refuse, and the listing after it.
DAMAGED = """JSON.stringify({
  text: document.getElementById("damaged").textContent, hidden: document.getElementById("damaged").hidden,
  buttons: [...document.querySelectorAll("#damaged button")].map(b => b.textContent)})"""
REFUSE_DAMAGED = (
    "(async () => { await load(); document.querySelector('#damaged button').click();"
    " for (let i = 0; i < 100 && !document.getElementById('damaged').hidden; i++)"
    " await new Promise(r => setTimeout(r, 50));"
    " return JSON.stringify({msg: document.getElementById('msg').textContent,"
    " hidden: document.getElementById('damaged').hidden}); })()"
)


@needs_chromium
def test_the_person_refuses_a_damaged_record_on_the_page(gpubox_home, tmp_path):
    """Fix 3, M-a, in the real page: a damaged record (its command isn't its plan's) shows on the damaged line with a
    Refuse of its own, labelled by its deployment and plan; a click refuses it with no nonce, gpubox removes the
    file and writes one `consent failed refused` under its folder, and the damaged line goes."""
    from gpubox import consent, state, targets
    from gpubox.events import read_events
    from tests.harness.helpers import DEP
    from tests.harness.stand_in import PlannedTarget, file_plan

    targets.register(PlannedTarget())
    rec = file_plan()
    path = consent.PendingPlan(DEP, rec["plan_hash"]).path
    state.atomic_write_json(path, {**rec, "command": "down"})
    srv = UiServer(0).start_in_thread()
    try:
        page = write_redirect(srv.launch.url(), srv.launch.port)
        steps = ["(async () => { await load(); return " + DAMAGED + "; })()", REFUSE_DAMAGED]
        shown, refused = _session(page, f"http://127.0.0.1:{srv.launch.port}/approve", tmp_path, steps)
        assert shown["buttons"] == [f"Refuse {DEP} plan {rec['plan_hash'][:12]}"] and not shown["hidden"], shown
        assert "its command isn't its plan's" in shown["text"], shown
        assert refused == {"msg": f"{DEP}: refused", "hidden": True}, refused
        assert not path.exists()
        (event,) = read_events(state.events_path(DEP))
        assert (event["error"]["code"], event["detail"]) == ("refused", {"plan_hash": rec["plan_hash"], "via": "ui"})
    finally:
        srv.stop()
        targets.unregister("sagemaker")


@needs_chromium
def test_the_deployment_page_fills_its_editor_from_the_apps_invoke_defaults(gpubox_home, tmp_path):
    """Any model, one page (human, 2026-10-13): the editor starts from the app's [invoke] (content type, accept,
    CustomAttributes, the example) and shows its task, in a real browser running the page's own script."""
    from gpubox import state
    from gpubox.config import AppConfig, InvokeConfig, write_app
    from tests.harness.helpers import DEP, deployed

    app_dir = tmp_path / "app"
    (app_dir / "examples").mkdir(parents=True)
    (app_dir / "examples" / "request.json").write_text('{"inputs": "Hello"}')
    invoke = InvokeConfig("application/json", "application/json", "route=/predict", "examples/request.json")
    write_app(
        app_dir / "gpubox.toml",
        AppConfig(DEP, "x", "org/model", "main", "", TargetName.SAGEMAKER, task="text-generation", invoke=invoke),
    )
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    deployed(DEP)
    srv = UiServer(0).start_in_thread()
    try:
        base = f"http://127.0.0.1:{srv.launch.port}"
        got = editor(
            write_redirect(srv.launch.url(), srv.launch.port), f"{base}/", f"{base}/d/{DEP}/playground", tmp_path
        )
    finally:
        srv.stop()
    assert (got["type"], got["accept"], got["attrs"]) == ("application/json", "application/json", "route=/predict")
    assert json.loads(got["body"]) == {"inputs": "Hello"} and got["body"].startswith("{\n")  # pretty-printed
    assert got["meta"] == "task text-generation"


# Task 17, in the page's own script after load(): the editor once the [invoke] route's example has landed (the app
# has none of its own), then once the second route is picked and its example has landed (fetched from the server:
# JSON into the body, a WAV or form as the file), with any CSP violation on the way. __LOADED__ and __PICKED__ are
# how the test knows each example has landed; __MORE__ runs after them.
PICK = """(async () => {
  const $ = id => document.getElementById(id), sleep = ms => new Promise(r => setTimeout(r, ms));
  const violations = [];
  document.addEventListener("securitypolicyviolation", e => violations.push(e.violatedDirective));
  const until = async (ok, what) => {
    const t0 = Date.now();
    while (!ok()) { if (Date.now() - t0 > 20000) throw new Error(what); await sleep(50); }
  };
  const editor = () => ({attrs: $("custom-attributes").value, type: $("content-type").value,
                         accept: $("accept").value, body: $("body").value, bodyDisabled: $("body").disabled,
                         hint: $("file-hint").textContent, clearShown: !$("clear-file").hidden,
                         file: pendingFile && [pendingFile.name, pendingFile.type, pendingFile.size]});
  await until(() => !$("send").disabled, "the page never enabled Send");
  await until(() => __LOADED__, "the [invoke] route's example never landed");
  const loaded = {options: [...$("route").options].map(o => o.textContent), shown: !$("route").hidden,
                  picked: $("route").selectedIndex, ...editor()};
  $("route").selectedIndex = 1;
  $("route").dispatchEvent(new Event("change"));
  await until(() => __PICKED__, "the picked route's example never landed");
  const picked = editor();
  const more = await (async () => { __MORE__ })();
  return JSON.stringify({loaded, picked, more, violations});
})()"""

# The typed views, through the page's own showResponse and readStream under its CSP: a PNG reply as an image, a WAV
# reply as a player (blob: URLs the page made), and a recorded vLLM token stream read part by part.
RENDER = """
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const png = bytes(__PNG__), wav = bytes(__WAV__), img = $("response-image"), audio = $("response-audio");
  showResponse(new Response(png, {headers: {"content-type": "image/png"}}), 1, png);
  await img.decode();
  const image = {shown: !img.hidden, blob: img.src.startsWith("blob:"), size: [img.naturalWidth, img.naturalHeight]};
  showResponse(new Response(wav, {headers: {"content-type": "audio/wav"}}), 1, wav);
  const seconds = await new Promise(resolve => {
    audio.addEventListener("loadedmetadata", () => resolve(audio.duration), {once: true});
    audio.addEventListener("error", () => resolve(-1), {once: true});
  });
  const sound = {shown: !audio.hidden, blob: audio.src.startsWith("blob:"), seconds, imageGone: img.hidden};
  const parts = __PARTS__.map(bytes);
  const body = new ReadableStream({start(c) { for (const p of parts) c.enqueue(p); c.close(); }});
  await readStream(new Response(body, {headers: {"content-type": "text/event-stream"}}), performance.now());
  const first = {text: $("response").textContent, status: $("status-line").textContent, download: !$("download").hidden,
                 appended: $("response").childNodes.length, keptType: replyBlob.type, keptSize: replyBlob.size};
  maxBody = 1000;  // the same stream again, under a cap it is over
  const again = new ReadableStream({start(c) { for (const p of parts) c.enqueue(p); c.close(); }});
  await readStream(new Response(again, {headers: {"content-type": "text/event-stream"}}), performance.now());
  const capped = {text: $("response").textContent, status: $("status-line").textContent, keptSize: replyBlob.size};
  return {image, sound, ...first, capped, audioGone: audio.hidden, banner: $("banner").hidden};
"""


def _on_page(
    tmp_path: Path,
    contract: dict,
    attrs: str,
    expression: str,
    after: Callable[[Chromium, str, dict], dict] | None = None,
) -> dict:
    """What `expression` (then `after`) reads on the deployment page of `contract`, its [invoke] naming `attrs`, with no
    example of its own."""
    from gpubox import state
    from gpubox.config import AppConfig, InvokeConfig, write_app
    from tests.harness.helpers import DEP, deployed

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    invoke = InvokeConfig("application/json", None, attrs)
    write_app(
        app_dir / "gpubox.toml", AppConfig(DEP, "x", "org/model", "main", "", TargetName.SAGEMAKER, invoke=invoke)
    )
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    deployed(DEP, contract=contract)
    srv = UiServer(0).start_in_thread()
    try:
        base = f"http://127.0.0.1:{srv.launch.port}"
        redirect = write_redirect(srv.launch.url(), srv.launch.port)
        return editor(redirect, f"{base}/", f"{base}/d/{DEP}/playground", tmp_path, expression, after)
    finally:
        srv.stop()


def _picked(tmp_path: Path, contract: dict, attrs: str, loaded: str, picked: str, more: str = "return null;") -> dict:
    """The deployment page of `contract` (its [invoke] naming `attrs`, with no example of its own) after PICK."""
    expression = PICK.replace("__LOADED__", loaded).replace("__PICKED__", picked).replace("__MORE__", more)
    return _on_page(tmp_path, contract, attrs, expression)


@needs_chromium
def test_the_route_picker_follows_the_contract_and_the_views_follow_the_reply_type(gpubox_home, tmp_path):
    """Task 17: vLLM chat's two routes in the picker (both stream), the one [invoke] names selected and its example in
    the body (the app has none); picking the other sets route= (the other attributes kept) and loads its JSON example.
    Then an image, an audio player and a live token stream, each from the reply's bytes alone, under the page's own
    CSP (blob: for img-src and media-src)."""
    import base64

    from gpubox.contracts import catalog
    from tests.harness.helpers import DEP

    cat = catalog.load()
    contract = cat.contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict()
    parts = json.loads((Path(__file__).resolve().parents[3] / "docs/spikes/te/v-stream-parts.json").read_text())

    def b64(name: str) -> str:  # a catalog example as a JS string of its base64
        return json.dumps(base64.b64encode(cat.example(name)).decode())

    more = RENDER.replace("__PNG__", b64("image.png")).replace("__WAV__", b64("audio.wav"))
    more = more.replace("__PARTS__", json.dumps(parts["parts_base64"]))
    attrs = "route=/v1/chat/completions,trace=on"
    chat, completion = '$("body").value.includes("Say hi")', '$("body").value.includes("Once")'
    got = _picked(tmp_path, contract, attrs, chat, completion, more)
    loaded = got["loaded"]
    assert (loaded["options"], loaded["shown"], loaded["picked"]) == (
        ["/v1/chat/completions (streams)", "/v1/completions (streams)"],
        True,
        0,
    )
    assert json.loads(loaded["body"]) == json.loads(cat.filled("chat.json")) and loaded["attrs"] == attrs
    picked = got["picked"]
    assert picked["attrs"] == "route=/v1/completions,trace=on"  # route= first, the other attributes kept
    assert (picked["type"], picked["accept"]) == ("application/json", "")
    assert json.loads(picked["body"]) == json.loads(cat.filled("completion.json")) and not picked["bodyDisabled"]
    assert picked["file"] is None and not picked["clearShown"]
    raw = b"".join(base64.b64decode(p) for p in parts["parts_base64"]).decode()
    chunks = [json.loads(e.removeprefix("data: ")) for e in raw.split("\n\n") if e.startswith("data: {")]
    want = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    more = got["more"]
    image, sound = more["image"], more["sound"]
    assert image["shown"] and image["blob"] and min(image["size"]) > 0, image  # decoded: the CSP let it load
    assert sound["shown"] and sound["blob"] and sound["seconds"] > 0 and sound["imageGone"], sound
    assert want and more["text"] == want and more["audioGone"] and more["download"] and more["banner"]
    assert more["status"].startswith("200 · text/event-stream") and f"{len(chunks)} events" in more["status"], more
    assert more["appended"] > 1  # fix round 1 M2: the view grew by appends, never a rewrite of all of it
    assert (more["keptType"], more["keptSize"]) == ("application/octet-stream", len(raw.encode()))  # I1: a download
    capped = more["capped"]  # M2: what the download keeps stops at the cap, and the status line says so
    assert capped["text"] == want and capped["keptSize"] == 1000
    tail = f"{len(raw.encode())} bytes · {len(chunks)} events · the download keeps its first 1000 bytes"
    assert capped["status"].endswith(tail), capped["status"]
    assert got["violations"] == []


@needs_chromium
def test_a_media_routes_example_is_sent_as_the_file(gpubox_home, tmp_path):
    """Task 17: a raw-media route's example is the file (its type the Content-Type, the text body disabled), here a Ray
    speech app's: its WAV route's when the page opens (the app has no text example of its own), then its form route's
    when that is picked, whose example carries its boundary. Fix round 1: cleared, the WAV route's example gives the
    text body back as JSON, which that route takes too (N6); a chosen file over the request cap is refused before any
    upload, the banner naming the cap, and one at the cap is taken (M1)."""
    from gpubox.contracts import catalog
    from gpubox.contracts.catalog import MULTIPART_CONTENT_TYPE
    from gpubox.invoke import MAX_BODY
    from tests.harness.helpers import DEP

    cat = catalog.load()
    contract = cat.contract("automatic-speech-recognition", "ray", deployment=DEP).to_dict()
    form = 'pendingFile && pendingFile.name === "transcription.multipart"'
    more = """
  $("route").selectedIndex = 0;
  $("route").dispatchEvent(new Event("change"));
  await until(() => pendingFile && pendingFile.name === "audio.wav", "the WAV example never landed again");
  $("clear-file").click();
  const cleared = editor();
  const choose = file => {
    const chosen = new DataTransfer();
    chosen.items.add(file);
    $("file").files = chosen.files;
    $("file").dispatchEvent(new Event("change"));
  };
  choose(new File([new Uint8Array(maxBody + 1)], "big.wav", {type: "audio/wav"}));
  const big = {...editor(), banner: $("banner").hidden ? "" : $("banner-title").textContent, chosen: $("file").files.length};
  choose(new File([new Uint8Array(maxBody)], "fits.wav", {type: "audio/wav"}));
  return {cleared, big, fits: editor(), cap: maxBody, fileHint: FILE_HINT};
"""
    wav = "route=/pipeline/automatic-speech-recognition"
    got = _picked(tmp_path, contract, wav, "pendingFile !== null", form, more)
    loaded = got["loaded"]
    assert (loaded["options"], loaded["shown"], loaded["picked"]) == (
        ["/pipeline/automatic-speech-recognition", "/v1/audio/transcriptions"],
        True,
        0,
    )
    assert loaded["file"] == ["audio.wav", "audio/wav", len(cat.example("audio.wav"))] and loaded["type"] == "audio/wav"
    assert loaded["bodyDisabled"] and loaded["hint"] == "example file: audio.wav"
    picked = got["picked"]
    size = len(cat.filled("transcription.multipart"))
    assert picked["file"] == ["transcription.multipart", MULTIPART_CONTENT_TYPE, size]
    assert (picked["attrs"], picked["type"]) == ("route=/v1/audio/transcriptions", MULTIPART_CONTENT_TYPE)
    assert picked["bodyDisabled"] and picked["clearShown"] and picked["hint"] == "example file: transcription.multipart"
    more = got["more"]
    assert more["cap"] == MAX_BODY and "up to 6 MiB" in " ".join(more["fileHint"].split())
    cleared = more["cleared"]
    assert (cleared["file"], cleared["type"], cleared["bodyDisabled"], cleared["clearShown"]) == (
        None,
        "application/json",
        False,
        False,
    )
    big = more["big"]
    assert (big["file"], big["chosen"], big["bodyDisabled"], big["type"]) == (None, 0, False, "application/json")
    assert big["banner"] == f"The file is {MAX_BODY + 1} bytes, over the {MAX_BODY}-byte (6 MiB) cap on a request."
    assert more["fits"]["file"] == ["fits.wav", "audio/wav", MAX_BODY] and more["fits"]["type"] == "audio/wav"
    assert got["violations"] == []


# Fix round 1, I1: an image/svg+xml reply holding a script, through the page's own showResponse, and the blob: URL the
# page made of it. `control` is a blob of the SVG's own type, which the page made before the fix.
SVG = (
    "<svg xmlns=\"http://www.w3.org/2000/svg\" onload=\"localStorage.setItem('ran', 'onload')\">"
    '<script>localStorage.setItem("ran", "script")</script></svg>'
)
SVG_REPLY = """(async () => {
  const $ = id => document.getElementById(id), t0 = Date.now();
  while ($("send").disabled) {
    if (Date.now() - t0 > 20000) throw new Error("the page never enabled Send");
    await new Promise(r => setTimeout(r, 50));
  }
  localStorage.removeItem("ran");
  const bytes = new TextEncoder().encode(__SVG__);
  showResponse(new Response(bytes, {headers: {"content-type": "image/svg+xml"}}), 1, bytes);
  return JSON.stringify({imageShown: !$("response-image").hidden, imageSrc: $("response-image").getAttribute("src"),
    download: !$("download").hidden, text: $("response").textContent, type: replyBlob.type, size: replyBlob.size,
    blob: blobUrl, control: URL.createObjectURL(new Blob([bytes], {type: "image/svg+xml"}))});
})()"""
# What the SVG's script left in the storage of the document it ran in: read in that document's own tab, so a script
# that ran is seen at once. The page's tab can lag behind or never see a write another tab's process made.
RAN = """(() => {
  if (location.protocol !== "blob:") return JSON.stringify({doc: false});
  return JSON.stringify({doc: true, ran: localStorage.getItem("ran"), done: document.readyState === "complete"});
})()"""


def _alone(browser: Chromium, url: str, wait_ms: int) -> tuple[str | None, str]:
    """`url` opened in a tab of its own, as the browser opens a pasted or dragged address (no opener, none of the
    page's CSP): what its script left in the origin's storage (read in that tab, up to `wait_ms` for it to appear;
    None: no document of the blob's, or nothing ran) and where that tab ended up."""
    target = browser.call("Target.createTarget", {"url": "about:blank"})["targetId"]
    alone = browser.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
    browser.call("Page.navigate", {"url": url}, session=alone)
    ran, deadline = None, time.monotonic() + wait_ms / 1000
    while ran is None and time.monotonic() < deadline:
        read = browser.call("Runtime.evaluate", {"expression": RAN, "returnByValue": True}, alone)
        state = json.loads(read.get("result", {}).get("value") or '{"doc": false}')
        ran = state.get("ran")
        time.sleep(0.05)
    if ran is not None:  # the load event is the last thing the SVG's script can add to
        while time.monotonic() < deadline:
            read = browser.call("Runtime.evaluate", {"expression": RAN, "returnByValue": True}, alone)
            if json.loads(read["result"]["value"]).get("done"):
                break
            time.sleep(0.05)
        ran = json.loads(
            browser.call("Runtime.evaluate", {"expression": RAN, "returnByValue": True}, alone)["result"]["value"]
        )["ran"]
        browser.call("Runtime.evaluate", {"expression": 'localStorage.removeItem("ran")'}, alone)
    where = browser.call("Runtime.evaluate", {"expression": "location.href", "returnByValue": True}, alone)
    browser.call("Target.closeTarget", {"targetId": target})
    return ran, where["result"]["value"]


@needs_chromium
def test_an_svg_reply_is_a_download_whose_blob_runs_no_script_in_a_tab_of_its_own(gpubox_home, tmp_path):
    """Fix round 1, I1: a reply's blob: URL is gpubox ui's origin, and an SVG opened as a document of its own runs its
    script there, with the session cookie (the control shows the hole: an SVG blob of its own type). The page shows
    only raster images and audio inline; an SVG is a download whose blob is application/octet-stream, which opened in a
    tab of its own runs nothing."""
    from gpubox.contracts import catalog
    from tests.harness.helpers import DEP

    contract = catalog.load().contract("custom", "ray", deployment=DEP).to_dict()

    def after(browser: Chromium, tab: str, read: dict) -> dict:
        browser.call("Browser.setDownloadBehavior", {"behavior": "deny"})
        control, _ = _alone(browser, read["control"], 10_000)
        ran, where = _alone(browser, read["blob"], 2_000)
        return {**read, "controlRan": control, "ran": ran, "where": where}

    got = _on_page(tmp_path, contract, "route=/predict", SVG_REPLY.replace("__SVG__", json.dumps(SVG)), after)
    assert got["controlRan"] in {"script", "onload"}, got  # the check sees a script that runs
    assert (got["imageShown"], got["imageSrc"], got["download"]) == (False, None, True)
    assert (got["type"], got["size"]) == ("application/octet-stream", len(SVG.encode()))
    assert got["text"] == f"({len(SVG.encode())} bytes of image/svg+xml, not shown as text)"
    assert got["ran"] is None and got["where"] != got["blob"], got  # a download: no document, no script


# A job app's page, in its own script: Send submits the job, the status line says it runs, and the video shows when it
# is done; __AFTER__ is what the test waits for again once the page has been reloaded.
JOB_PAGE = """(async () => {
  const $ = id => document.getElementById(id), sleep = ms => new Promise(r => setTimeout(r, ms));
  const until = async (ok, what) => {
    const t0 = Date.now();
    while (!ok()) { if (Date.now() - t0 > 30000) throw new Error(what); await sleep(50); }
  };
  const shown = () => ({status: $("status-line").textContent, hash: location.hash, button: $("send").textContent,
                        video: !$("response-video").hidden, src: $("response-video").src.slice(0, 5),
                        type: replyBlob && replyBlob.type, size: replyBlob && replyBlob.size,
                        download: !$("download").hidden, banner: $("banner").hidden, meta: $("meta").textContent});
  await until(() => !$("send").disabled || $("status-line").textContent.includes("running"), "the page never loaded");
  if (!location.hash) {
    $("body").value = JSON.stringify({prompt: "a fox in the snow"});
    $("send").click();
    await until(() => $("status-line").textContent.includes("is running"), "the job never showed running");
  }
  const running = shown();
  await until(() => !$("response-video").hidden, "the video never showed");
  return JSON.stringify({running, done: shown()});
})()"""


@needs_chromium
def test_the_page_runs_a_job_plays_its_video_and_resumes_it_after_a_reload(gpubox_home, tmp_path, job_app):  # noqa: F811
    """The deployment page of a video app in a real browser: Send submits the job (the button says it runs), the status
    line counts its seconds, the result plays in a video element from a blob: URL under the page's CSP, the job's ID is
    in the address, and a reload of the page shows the same video again by that ID."""
    from gpubox import state
    from gpubox.config import AppConfig, InvokeConfig, write_app
    from gpubox.contracts import catalog
    from tests.harness.helpers import DEP, deployed

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    write_app(
        app_dir / "gpubox.toml",
        AppConfig(
            DEP, "x", "org/model", "main", "", TargetName.SAGEMAKER, invoke=InvokeConfig("application/json", None)
        ),
    )
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    deployed(DEP, contract=catalog.load().contract("image-to-video", "sglang", deployment=DEP).to_dict())
    srv = UiServer(0).start_in_thread()
    srv.jobs.connect = job_app(run_s=3).connect

    def reloaded(browser: Chromium, tab: str, first: dict) -> dict:
        no_violations(browser, tab)
        browser.call("Page.reload", session=tab)
        for e in browser.events():
            if e.get("method") == "Page.lifecycleEvent" and e["params"]["name"] == "load":
                break
        got = browser.call(
            "Runtime.evaluate", {"expression": JOB_PAGE, "awaitPromise": True, "returnByValue": True}, session=tab
        )
        assert "exceptionDetails" not in got, got
        return {"first": first, "again": json.loads(got["result"]["value"])}

    try:
        base = f"http://127.0.0.1:{srv.launch.port}"
        got = editor(
            write_redirect(srv.launch.url(), srv.launch.port),
            f"{base}/",
            f"{base}/d/{DEP}/playground",
            tmp_path,
            JOB_PAGE,
            reloaded,
        )
    finally:
        srv.stop()
    first, again = got["first"], got["again"]
    assert "a job app" in first["running"]["meta"] and first["running"]["button"] == "Running..."
    assert re.fullmatch(r"Job \w+ is running · [\d.]+ s", first["running"]["status"]), first
    jid = first["running"]["hash"].removeprefix("#job=")
    assert jid and not first["running"]["video"]
    for done in (first["done"], again["done"]):
        assert (done["video"], done["src"], done["type"], done["size"]) == (True, "blob:", "video/mp4", len(MP4))
        assert (
            done["status"].startswith("200 OK · video/mp4")
            and done["download"]
            and done["banner"]
            and done["hash"] == f"#job={jid}"
        )
    assert first["done"]["button"] == "Send"
